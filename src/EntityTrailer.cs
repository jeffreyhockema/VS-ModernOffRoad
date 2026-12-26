using System;
using System.Collections.Generic;
using System.Linq;
using DirtBike.Sim;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// A trailer (0.600): cargo space on wheels that a vehicle with a tow ball pulls. What it can do comes from
    /// <c>attributes.vehicle.trailer</c> (<see cref="TrailerSpec"/>), the motion from <see cref="TrailerSim"/>.
    ///
    /// The only thing that is stored and sent is which vehicle it hangs on (a watched attribute with the entity id, so it
    /// survives a restart). From there every side moves its own copy behind its own copy of the vehicle: the server in its game
    /// tick (that position is the one that counts for saving, reaching into it and picking it up), every client once per frame
    /// from the pose the vehicle is drawn with. So the coupler is on the ball in every frame and for everybody, however late
    /// the packets are.
    ///
    /// Not hitched, the server lets it stand on the ground and clients see it like any other entity.
    /// </summary>
    public class EntityTrailer : Entity, IGroundVehicle
    {
        const string TowKey = "dirtbikeTow";
        const string SleeperKey = "morvehiclesSleeper";
        const int StorageBox = 1, BunkBox = 2, BodyBox = 3, DrawbarBox = 4;

        ICoreClientAPI capi;
        EntityBehaviorVehicleStorage storage;
        VoxelTerrain terrain;
        TrailerSim sim;
        bool following, placed;
        double pubX, pubY, pubZ, idle, rolling;
        long lastToggle;
        /// <summary>Just taken off: it does not couple by itself again before the vehicle has driven away from it.</summary>
        bool letGo;
        readonly Dictionary<long, long> holds = new Dictionary<long, long>();

        public VehicleProfile Profile { get; private set; } = VehicleProfile.Default;
        public TrailerSpec Spec { get; private set; } = new TrailerSpec();
        /// <summary>The bed; null on trailers without one.</summary>
        public SleeperBunk Bunk { get; private set; }
        /// <summary>A farm implement's work on the server; null = an ordinary trailer, or the client.</summary>
        public FieldWorker Work { get; private set; }
        /// <summary>A farm implement that is down in the ground.</summary>
        public bool LoweredNow => Profile.Implement != null && WatchedAttributes.GetBool(FieldWorker.LoweredKey);
        /// <summary>Why a vehicle that cannot pull it cannot.</summary>
        internal string TooHeavy => Profile.Implement != null ? "modernvehicles:hitch-tractor" : "modernvehicles:hitch-class";

        /// <summary>The tools on it; null on trailers without places for them.</summary>
        public ToolRack Rack { get; private set; }

        public override bool IsCreature => true;
        public override bool ApplyGravity => false;
        public override bool IsInteractable => true;
        public override bool CanStepPitch => false;
        public override bool CanSwivel => false;
        /// <summary>
        /// The engine asks with entity.Pos whether it is in view and does not draw it when this sphere is not. Hitched, that
        /// position is moved by the engine's interpolation as well and trails some way behind the drawn trailer, which stands right
        /// under the riding camera: with a tight sphere the trailer flickered while driving.
        /// </summary>
        public override double FrustumSphereRadius => TowId != 0 ? 20 : Math.Max(3.5, Spec.Length + 1);
        public override bool AllowOutsideLoadedRange => capi != null && TowId != 0;

        public override void Initialize(EntityProperties properties, ICoreAPI api, long InChunkIndex3d)
        {
            base.Initialize(properties, api, InChunkIndex3d);
            capi = api as ICoreClientAPI;
            Profile = VehicleProfile.For(properties, api.Logger);
            Spec = Profile.Trailer ?? Spec;
            storage = GetBehavior<EntityBehaviorVehicleStorage>();
            if (storage != null && storage.Spec == null) storage = null;
            if (Profile.Rack != null) Rack = new ToolRack(this, Profile.Rack);
            if (Profile.Implement != null && api is Vintagestory.API.Server.ICoreServerAPI server) Work = new FieldWorker(server, this, Profile.Implement, storage);
            if (Profile.Bunk != null)
            {
                Bunk = new SleeperBunk(this, Profile.Bunk);
                if (storage != null) storage.BedTaken = () => Bunk.Occupied;
                ShowSleeper(0);   // nobody is asleep in it after a restart
            }
        }

        /// <summary>Server: tells the clients who lies in it (see <see cref="SleeperBunk.ClientTick"/>).</summary>
        internal void ShowSleeper(long entityId)
        {
            if (World.Side == EnumAppSide.Server && WatchedAttributes.GetLong(SleeperKey, 0) != entityId) WatchedAttributes.SetLong(SleeperKey, entityId);
        }

        /// <summary>Server: it is being towed somewhere (a nudge while the vehicle is parked does not count).</summary>
        public bool Rolling => rolling > 0.25;

        public override void OnEntityDespawn(EntityDespawnData despawn)
        {
            if (World.Side == EnumAppSide.Server) Bunk?.Sleeper?.TryUnmount();
            base.OnEntityDespawn(despawn);
        }

        // ================================================================== the vehicle in front

        /// <summary>Entity id of the vehicle it is hitched to, 0 = none.</summary>
        public long TowId => WatchedAttributes.GetLong(TowKey, 0);

        /// <summary>The vehicle it is hitched to; null also while that one is not loaded (yet).</summary>
        public EntityDirtBike Tow
        {
            get
            {
                long id = TowId;
                if (id == 0) return null;
                var tow = World?.GetEntityById(id) as EntityDirtBike;
                return tow != null && tow.Alive && tow.State != EnumEntityState.Despawned && tow.Profile.Tow != null ? tow : null;
            }
        }

        /// <summary>Server: hangs it on this vehicle.</summary>
        public void Hitch(EntityDirtBike tow)
        {
            WatchedAttributes.SetLong(TowKey, tow.EntityId);
            tow.Attach(this);
            idle = 0;
            MarkModified();
        }

        /// <summary>Server: takes it off.</summary>
        public void Unhitch()
        {
            if (TowId == 0) return;
            WatchedAttributes.SetLong(TowKey, 0);
            Work?.SetLowered(false);
            letGo = true;
            MarkModified();
        }

        /// <summary>The link is in the attributes, which alone do not make the game save the chunk.</summary>
        internal void MarkModified() => World.BlockAccessor.GetChunkAtBlockPos(Pos.AsBlockPos)?.MarkModified();

        TrailerSim Sim
        {
            get
            {
                if (sim != null) return sim;
                terrain = new VoxelTerrain(World.BlockAccessor) { AllowWater = true, PassThroughLeaves = true };
                return sim = new TrailerSim(terrain)
                {
                    Length = Spec.Length, CouplerHeight = Spec.CouplerHeight, WheelRadius = Profile.WheelRadius,
                    // from the json on both sides: the server has no model to read it from
                    HalfTrack = !float.IsNaN(Profile.TrackRear) && Profile.TrackRear > 0 ? Profile.TrackRear / 16f : Spec.HalfWidth - 0.1,
                    StandArm = 0.75 * Spec.Length, Side = Profile.Implement?.Side ?? 0,
                };
            }
        }

        // ================================================================== server

        public override void OnGameTick(float dt)
        {
            base.OnGameTick(dt);
            EntityDirtBike tow = Tow;
            if (capi != null)
            {
                tow?.Attach(this);
                Bunk?.ClientTick(dt, WatchedAttributes.GetLong(SleeperKey, 0));
                if (Profile.Implement != null) TrailerRenderer?.UpdateSound(dt);
                return;
            }
            if (World.Side != EnumAppSide.Server || !Alive) return;
            Bunk?.ServerTick(dt);
            TrailerSim s = Sim;
            terrain.Dimension = Pos.Dimension;
            if (!placed || Math.Abs(Pos.X - pubX) + Math.Abs(Pos.Y - pubY) + Math.Abs(Pos.Z - pubZ) > 1e-6)
            {
                // first tick, or somebody teleported it
                placed = true;
                s.Place(Pos.X, Pos.Y, Pos.Z, Pos.Yaw, WrapPi(Pos.Pitch), WrapPi(Pos.Roll));
            }
            if (tow != null)
            {
                EntityTrailer other = tow.Towed;
                if (other != null && other != this) { Unhitch(); return; }
                // a link from an old save whose vehicle has moved on without it
                if (!following && Pos.Dimension == tow.Pos.Dimension && Pos.SquareDistanceTo(tow.Pos) > 32 * 32) { Unhitch(); return; }
                tow.Attach(this);
                if (Pos.Dimension != tow.Pos.Dimension)
                {
                    Pos.Dimension = tow.Pos.Dimension;
                    terrain.Dimension = Pos.Dimension;
                    s.Release();
                }
                BikePose pose = tow.Pose;
                tow.BallPosition(pose, out double bx, out double by, out double bz);
                s.Follow(bx, by, bz, pose.Yaw, dt, tow.Physics?.SentFold ?? double.NaN);
                following = true;
                rolling = Math.Abs(s.Speed) > 1.2 ? rolling + dt : 0;
            }
            else
            {
                rolling = 0;
                if (following) { following = false; s.Release(); }
                if (CoupleWhenBackedUp(dt)) return;
                // asleep: look once a second whether the ground is still there
                if (s.Settled && (idle += dt) < 1) return;
                idle = 0;
                terrain.KeepTicks = s.Settled ? 1 : 8;   // the once-a-second look must see the blocks of now
                s.Stand(dt);
            }
            Publish(s);
            Work?.Tick(dt, tow, tow == null ? 0 : s.Speed);
            pubX = Pos.X; pubY = Pos.Y; pubZ = Pos.Z;
            Pos.Motion.Set(0, 0, 0);
            OnGround = !s.Airborne;
            PositionBeforeFalling.Set(Pos.X, Pos.Y, Pos.Z);
        }

        void Publish(TrailerSim s)
        {
            Pos.X = s.X; Pos.Y = s.Y; Pos.Z = s.Z;
            Pos.Yaw = (float)s.Yaw; Pos.Pitch = (float)s.Pitch; Pos.Roll = (float)s.Lean;
        }

        static double WrapPi(double a) => Math.IEEERemainder(a, 2 * Math.PI);

        // ================================================================== client: the drawn pose

        readonly BikePose pose = new BikePose(), spare = new BikePose();
        long frame = -10;
        double blendX, blendY, blendZ, blendYaw, blendPitch, rolledBefore;
        VehicleRig rig;

        /// <summary>The pose of this frame (client, see <see cref="FrameUpdate"/>); from entity.Pos where nothing is drawn.</summary>
        public BikePose Pose
        {
            get
            {
                if (capi != null && pose.Valid && BikeRenderClock.Frame - frame <= 1) return pose;
                FromPos(spare);
                EntityDirtBike tow = capi == null ? null : Tow;
                if (tow != null)
                {
                    // not drawn (out of view), yet asked for: entity.Pos lags behind the vehicle, so hang it on the ball
                    tow.BallPosition(tow.Pose, out double bx, out double by, out double bz);
                    spare.BodyPoint(-Spec.Length, Spec.CouplerHeight, 0, out double cx, out double cy, out double cz);
                    spare.X += bx - cx; spare.BaseY += by - cy; spare.Z += bz - cz;
                }
                return spare;
            }
        }

        /// <summary>Server: the pose in an instance of its own (it is asked for from more than one thread).</summary>
        internal BikePose FreshPose()
        {
            var p = new BikePose();
            FromPos(p);
            return p;
        }

        void FromPos(BikePose p)
        {
            p.WheelRadius = Profile.WheelRadius;
            p.FromEntity(Pos.X, Pos.Y, Pos.Z, Pos.Yaw, (float)WrapPi(Pos.Pitch), (float)WrapPi(Pos.Roll), 0, 1, -1);
        }

        /// <summary>How far the wheels rolled in this frame (blocks, signed).</summary>
        public double RolledNow { get; private set; }

        /// <summary>The axle's contact line of this frame (the body moves against it on its springs).</summary>
        public double WheelLine { get; private set; }

        /// <summary>Speed of the hardest touchdown since the last call.</summary>
        public double TakeImpact()
        {
            if (sim == null) return 0;
            double i = sim.Impact;
            sim.Impact = 0;
            return i;
        }

        public VehicleRig Rig
        {
            get
            {
                Shape shape = capi == null ? null : Properties?.Client?.LoadedShapeForEntity;
                if (shape == null) return null;
                if (rig == null || rig.Shape != shape) rig = new VehicleRig(shape, Profile, Spec.Length, 0);
                return rig;
            }
        }

        /// <summary>The renderer of this trailer (client; set by it).</summary>
        internal TrailerRenderer TrailerRenderer;

        Entity IGroundVehicle.Body => this;
        bool IGroundVehicle.Simulated => Tow?.Physics?.LocallySimulated ?? false;
        bool IGroundVehicle.Driven => false;
        bool IGroundVehicle.EngineRuns => false;

        public void WheelContact(int wheel, out double x, out double y, out double z, out bool grounded)
        {
            x = Pos.X; y = Pos.Y; z = Pos.Z; grounded = false;
            TrailerRenderer?.WheelContact(wheel, out x, out y, out z, out grounded);
        }

        /// <summary>The game is paused: the pose of the last frame stays good.</summary>
        public void HoldFrame()
        {
            if (BikeRenderClock.Frame - frame <= 1) frame = BikeRenderClock.Frame;
            RolledNow = 0;
        }

        /// <summary>
        /// Once per frame from the renderer's BeforeRender (0.4). Hitched, the trailer is placed behind the very pose the
        /// vehicle is drawn with in this frame (so it asks the vehicle to work that out first, whichever of the two is rendered
        /// first), and entity.Pos is taken along for everything that looks at it.
        /// </summary>
        public void FrameUpdate(float dt)
        {
            EntityDirtBike tow = Tow;
            TrailerSim s = Sim;
            terrain.Dimension = Pos.Dimension;
            bool gap = !pose.Valid || BikeRenderClock.Frame - frame > 1;
            double ox = pose.X, oy = pose.BaseY, oz = pose.Z, oYaw = pose.Yaw, oPitch = pose.BodyPitch;
            bool change = (tow != null) != following;
            following = tow != null;
            pose.WheelRadius = Profile.WheelRadius;

            if (tow != null)
            {
                tow.Attach(this);
                tow.FrameUpdate(dt);
                BikePose t = tow.Pose;
                // not drawn for a while, or just hitched: take up the server's copy, then everything follows from the ball's path
                if (gap || change)
                {
                    s.Place(Pos.X, Pos.Y, Pos.Z, Pos.Yaw, WrapPi(Pos.Pitch), WrapPi(Pos.Roll));
                    rolledBefore = s.Rolled;
                }
                tow.BallPosition(t, out double bx, out double by, out double bz);
                s.Follow(bx, by, bz, t.Yaw, dt, t.Fold);
                Publish(s);
                pose.FromEntity(s.X, s.Y + s.Bounce, s.Z, (float)s.Yaw, (float)s.Pitch, (float)s.Lean, 0, 1, -1, s.Airborne);
                // the lean turns about the ground line and would take the coupler a little to the side
                pose.BodyPoint(-Spec.Length, Spec.CouplerHeight, 0, out double cx, out double cy, out double cz);
                pose.X += bx - cx; pose.BaseY += by - cy; pose.Z += bz - cz;
                WheelLine = s.Y;
                pose.Speed = (float)s.Speed;
                pose.OnWater = t.OnWater; pose.Skimming = t.Skimming; pose.InDeepWater = t.InDeepWater;
                RolledNow = s.Rolled - rolledBefore;
                rolledBefore = s.Rolled;
            }
            else
            {
                if (change) s.Release();
                FromPos(pose);
                WheelLine = Pos.Y;
                pose.Speed = 0;
                pose.OnWater = pose.Skimming = pose.InDeepWater = false;
                RolledNow = 0;
            }

            // hitching and unhitching move it over instead of making it jump
            if (gap) blendX = blendY = blendZ = blendYaw = blendPitch = 0;
            else if (change)
            {
                blendX = ox - pose.X; blendY = oy - pose.BaseY; blendZ = oz - pose.Z;
                blendYaw = WrapPi(oYaw - pose.Yaw); blendPitch = oPitch - pose.BodyPitch;
                if (blendX * blendX + blendY * blendY + blendZ * blendZ > 36) blendX = blendY = blendZ = blendYaw = blendPitch = 0;
            }
            if (Math.Abs(blendX) + Math.Abs(blendY) + Math.Abs(blendZ) + Math.Abs(blendYaw) + Math.Abs(blendPitch) > 1e-3)
            {
                double k = Math.Exp(-dt * 9);
                blendX *= k; blendY *= k; blendZ *= k; blendYaw *= k; blendPitch *= k;
                double x = pose.X, y = pose.BaseY, z = pose.Z;
                float speed = pose.Speed;
                pose.FromEntity(x + blendX, y + blendY, z + blendZ, (float)(pose.Yaw + blendYaw), (float)(pose.BodyPitch + blendPitch), pose.Lean, 0, 1, -1, pose.Airborne);
                pose.Speed = speed;
                WheelLine += blendY;
            }
            frame = BikeRenderClock.Frame;
        }

        // ================================================================== interaction

        /// <summary>The cargo space (box 1) opens, the cabin of a sleeper (box 2) is for sleeping, the drawbar and the chassis (box 0) hitch and unhitch.</summary>
        public override bool IntersectsRay(Ray ray, AABBIntersectionTest interesectionTester, out double intersectionDistance, ref int selectionBoxIndex)
        {
            intersectionDistance = 0;
            var r = new BodyRay(Pose, Pos.InternalY - Pos.Y, ray);
            double front = 0.5 * Spec.Length, floor = 0.4;
            StorageSpec s = storage?.Spec;
            if (s != null)
            {
                r.Test(s.Fwd0, s.Fwd1, s.Up0, s.Up1, s.Left0, s.Left1, StorageBox);
                front = s.Fwd1; floor = s.Up0;
            }
            if (Profile.Bunk is BunkSpec b)
            {
                r.Test(b.Fwd0, b.Fwd1, b.Up0, b.Up1, b.Left0, b.Left1, BunkBox);
                front = Math.Max(front, b.Fwd1); floor = Math.Min(floor, b.Up0);
            }
            if (Rack != null)
                for (int i = 0; i < Rack.Spec.Places.Length; i++)
                {
                    RackSpec.Place p = Rack.Spec.Places[i];
                    r.Test(p.Fwd0, p.Fwd1, p.Up0, p.Up1, p.Left0, p.Left1, ToolRack.FirstBox + i);
                }
            if (Spec.Parks)
            {
                front = Spec.Length - 1.65;
                r.Test(-Spec.Tail, front, 0.4, Spec.Height, -Spec.HalfWidth, Spec.HalfWidth, BodyBox);
            }
            if (Profile.Implement is ImplementSpec im)
            {
                // all of it but the hopper; a harvester stands beside the line behind its coupler
                double wide = 0.5 * im.Width + 0.1;
                r.Test(-Spec.Tail, 0.45 * Spec.Length, 0.1, s != null ? Math.Max(s.Up0, 0.6) : Spec.Height, im.Side - wide, im.Side + wide, 0);
                if (im.Side != 0) r.Test(0, 0.9 * Spec.Length, 0.2, 1, 0, im.Side - wide, 0);
            }
            else r.Test(-Spec.Tail, front, 0.1, floor, -Spec.HalfWidth, Spec.HalfWidth, 0);
            r.Test(front, Spec.Length + 0.4, 0, 1.1, -0.6, 0.6, DrawbarBox);
            // with one of its tools in the hand all of it is a rack, the air between the brackets too
            if (Rack != null && !r.Any && Rack.Takes(capi?.World.Player?.InventoryManager?.ActiveHotbarSlot?.Itemstack))
                r.Test(-Spec.Tail, front, 0.1, Spec.Height, -Spec.HalfWidth, Spec.HalfWidth, 0);
            return r.Finish(this, ray, interesectionTester, ref intersectionDistance, ref selectionBoxIndex);
        }

        public override void OnInteract(EntityAgent byEntity, ItemSlot itemslot, Vec3d hitPosition, EnumInteractMode mode)
        {
            if (mode != EnumInteractMode.Interact)
            {
                base.OnInteract(byEntity, itemslot, hitPosition, mode);
                return;
            }
            if (Bunk != null && byEntity.MountedOn == Bunk) return;   // from the bed: sneak gets up, everything else can wait
            if (byEntity.Controls.ShiftKey && byEntity.MountedOn == null)
            {
                if (Bunk != null && Bunk.Occupied) { VehiclePickup.Error(byEntity, "bunk", "modernvehicles:bunk-occupied"); return; }
                if (TowId != 0 && World.Side == EnumAppSide.Server) { VehiclePickup.Error(byEntity, "hitch", "modernvehicles:pickup-hitched"); return; }
                if (Spec.Parks && World.Side == EnumAppSide.Server && TravelPark.HasCargo(this)) { VehiclePickup.Error(byEntity, "travel", "modernvehicles:pickup-travelfull"); return; }
                if (Rack != null && World.Side == EnumAppSide.Server && !Rack.Empty) { VehiclePickup.Error(byEntity, "rack", "modernvehicles:pickup-rackfull"); return; }
                VehiclePickup.Try(this, byEntity, storage);
                return;
            }
            EntitySelection es = (byEntity as EntityPlayer)?.EntitySelection;
            if (Rack != null && Holding(byEntity)) return;
            if (Bunk != null && es != null && es.Entity == this && es.SelectionBoxIndex == BunkBox)
            {
                if (World.Side == EnumAppSide.Server) Bunk.TrySleep(byEntity, storage != null && storage.BedFull);
                return;
            }
            int place = Rack?.PlaceOf(es) ?? -1;
            bool drawbar = es != null && es.Entity == this && es.SelectionBoxIndex == DrawbarBox, cargo = storage != null && es != null && es.Entity == this && es.SelectionBoxIndex == StorageBox;
            // a tool in the hand: it goes on the rack wherever one clicks (the drawers open when there is no place left for it)
            if (place >= 0 || Rack != null && !drawbar && Rack.Takes(itemslot?.Itemstack) && (!cargo || Rack.PlaceFor(itemslot.Itemstack, -1) >= 0))
            {
                long now = World.ElapsedMilliseconds;
                // players who went away leave their entry behind: clear the old ones now and then
                if (holds.Count > 8) foreach (long id in holds.Where(h => h.Value < now).Select(h => h.Key).ToList()) holds.Remove(id);
                holds[byEntity.EntityId] = now + 400;
                if (World.Side == EnumAppSide.Server && (byEntity as EntityPlayer)?.Player is Vintagestory.API.Server.IServerPlayer user) Rack.Use(user, itemslot, place);
                return;
            }
            if (cargo) storage.Use(byEntity);
            else if (World.Side != EnumAppSide.Server) return;
            else if (Spec.Parks && TowId == 0 && es != null && es.Entity == this && es.SelectionBoxIndex == BodyBox) SetUp(byEntity);
            else ToggleHitch(byEntity);
        }

        /// <summary>
        /// A held mouse button repeats four times a second. After a tool went on the rack or came off it, nothing else happens until the
        /// button was let go: the empty hand would otherwise take the tool back or hitch the trailer.
        /// </summary>
        bool Holding(EntityAgent byEntity)
        {
            long now = World.ElapsedMilliseconds;
            if (!holds.TryGetValue(byEntity.EntityId, out long until) || now > until) return false;
            holds[byEntity.EntityId] = now + 400;
            return true;
        }

        /// <summary>The travel trailer becomes a place to live in; the player hears why when there is no room for it here.</summary>
        void SetUp(EntityAgent byEntity)
        {
            long now = World.ElapsedMilliseconds;
            if (now - lastToggle < 600) return;
            lastToggle = now;
            if (!TravelPark.TryPark(this, byEntity, out string why)) VehiclePickup.Error(byEntity, "travel", why);
        }

        /// <summary>Server: hangs it on the nearest vehicle that is ready for it.</summary>
        internal bool HitchNearest()
        {
            EntityDirtBike v = FindVehicle(out _);
            if (v != null) Hitch(v);
            return v != null;
        }

        /// <summary>World position of its coupler.</summary>
        public void Coupler(out double x, out double y, out double z) => Pose.BodyPoint(-Spec.Length, Spec.CouplerHeight, 0, out x, out y, out z);

        /// <summary>Seconds to the next look for a vehicle (while none that could take it is within reach), and whether one is.</summary>
        float coupleWait;
        bool coupleWatch;

        /// <summary>Server: a driven vehicle that backs up to the coupler takes it on.</summary>
        bool CoupleWhenBackedUp(float dt)
        {
            // a parked trailer with no driven tow vehicle around looks twice a second, not every tick: backing up at
            // most 5 blocks/s, nothing gets from 12 blocks away to the coupler in between
            if (!coupleWatch && (coupleWait -= dt) > 0) return false;
            coupleWait = 0.5f;
            coupleWatch = false;
            bool near = false;
            foreach (Entity e in World.GetEntitiesAround(Pos.XYZ, 12, 6, e => e is EntityDirtBike v && v.Rider != null))
            {
                var v = (EntityDirtBike)e;
                if (!v.Alive || v.Profile.Tow == null || v.Pos.Dimension != Pos.Dimension || v.Profile.Tow.Class < Spec.Class || v.Towed != null) continue;
                coupleWatch = true;
                Coupler(out double cx, out double cy, out double cz);
                v.BallPosition(v.Pose, out double bx, out double by, out double bz);
                double d = TowHitch.Across(bx, bz, cx, cz);
                near |= d < TowHitch.CoupleReach + 1;
                if (letGo || d > TowHitch.CoupleReach || Math.Abs(by - cy) > TowHitch.ReachUp) continue;
                Vec3d m = v.Pos.Motion;
                double forward = (m.X * Math.Sin(v.Pos.Yaw) + m.Z * Math.Cos(v.Pos.Yaw)) * 60;
                if (forward > -0.2 || forward < -7) continue;
                if (v.Rider is EntityPlayer ep && World.PlayerByUid(ep.PlayerUID) is IPlayer plr && !VehicleAccess.Allowed(this, plr, EnumBlockAccessFlags.Use)) { letGo = true; return false; }
                Hitch(v);
                World.PlaySoundAt(new AssetLocation("game:sounds/effect/latch"), this, null, true, 16, 0.9f);
                return true;
            }
            if (!near) letGo = false;
            return false;
        }

        /// <param name="to">The vehicle to hang it on; null = the nearest.</param>
        internal void ToggleHitch(EntityAgent byEntity, EntityDirtBike to = null)
        {
            // a held mouse button repeats the interaction
            long now = World.ElapsedMilliseconds;
            if (now - lastToggle < 600) return;
            lastToggle = now;
            if (byEntity is EntityPlayer ep)
            {
                IPlayer plr = World.PlayerByUid(ep.PlayerUID);
                if (plr == null || !VehicleAccess.Allowed(this, plr, EnumBlockAccessFlags.Use)) return;
            }
            EntityDirtBike tow = Tow;
            if (tow == null) Unhitch();   // a link to a vehicle that is gone
            else
            {
                if (TooFast(tow)) { VehiclePickup.Error(byEntity, "hitch", "modernvehicles:hitch-moving"); return; }
                Unhitch();
                World.PlaySoundAt(new AssetLocation("game:sounds/effect/latch"), this, null, true, 16, 0.8f);
                if (Spec.Parks && !TravelPark.TryPark(this, byEntity, out string no)) VehiclePickup.Error(byEntity, "travel", no);
                return;
            }

            string why = to != null && TooFast(to) ? "modernvehicles:hitch-moving" : null;
            EntityDirtBike best = why != null ? null : to ?? FindVehicle(out why);
            if (best == null) { VehiclePickup.Error(byEntity, "hitch", why); return; }
            Hitch(best);
            World.PlaySoundAt(new AssetLocation("game:sounds/effect/latch"), this, null, true, 16, 0.9f);
        }

        /// <summary>Hitching and unhitching want the vehicle (nearly) standing: 3 blocks per second.</summary>
        internal static bool TooFast(Entity vehicle)
        {
            Vec3d m = vehicle.Pos.Motion;
            return m.X * m.X + m.Z * m.Z > 0.05 * 0.05;
        }

        /// <summary>The vehicle whose tow ball is nearest to the coupler; null and the reason when none will do.</summary>
        EntityDirtBike FindVehicle(out string why)
        {
            Coupler(out double cx, out double cy, out double cz);
            EntityDirtBike best = null;
            double bestD = double.PositiveInfinity;
            why = "modernvehicles:hitch-none";
            foreach (Entity e in World.GetEntitiesAround(Pos.XYZ, 12, 6, e => e is EntityDirtBike))
            {
                var v = (EntityDirtBike)e;
                if (!v.Alive || v.Profile.Tow == null || v.Pos.Dimension != Pos.Dimension) continue;
                v.BallPosition(v.Pose, out double bx, out double by, out double bz);
                double d = Math.Sqrt((bx - cx) * (bx - cx) + (bz - cz) * (bz - cz));
                if (d > TowHitch.Reach || Math.Abs(by - cy) > TowHitch.ReachUp || d >= bestD) continue;
                string no = v.Profile.Tow.Class < Spec.Class ? TooHeavy
                    : v.Towed != null ? "modernvehicles:hitch-taken"
                    : TooFast(v) ? "modernvehicles:hitch-moving" : null;
                if (no != null) { why = no; continue; }
                best = v;
                bestD = d;
            }
            return best;
        }

        public override void Die(EnumDespawnReason reason = EnumDespawnReason.Death, DamageSource damageSourceForDeath = null)
        {
            if (Alive && reason == EnumDespawnReason.Death && World.Side == EnumAppSide.Server)
            {
                Rack?.DropAll();
                // a travel trailer's household is in its saved attributes: it drops as the item that carries them
                if (Spec.Parks && TravelPark.HasCargo(this) && World.GetItem(new AssetLocation(Code.Domain, Code.Path)) is Item item)
                {
                    var stack = new ItemStack(item);
                    TravelPark.Save(this, stack);
                    World.SpawnItemEntity(stack, Pos.XYZ.Add(0, 0.5, 0));
                }
            }
            base.Die(reason, damageSourceForDeath);
        }

        public override bool ReceiveDamage(DamageSource damageSource, float damage) => false;

        public override bool CanCollect(Entity byEntity) => false;

        public override WorldInteraction[] GetInteractionHelp(IClientWorldAccessor world, EntitySelection es, IClientPlayer player)
        {
            if (Bunk != null && player?.Entity?.MountedOn == Bunk)
                return new WorldInteraction[] { new WorldInteraction { ActionLangCode = "modernvehicles:interact-getup", HotKeyCode = "sneak", MouseButton = EnumMouseButton.None } };
            int place = Rack?.PlaceOf(es) ?? -1;
            bool drawbar = es != null && es.SelectionBoxIndex == DrawbarBox;
            ItemStack held = player?.InventoryManager?.ActiveHotbarSlot?.Itemstack;
            if (Rack != null && !drawbar && Rack.Takes(held) && Rack.PlaceFor(held, place) is int free && (free >= 0 || place < 0 && es?.SelectionBoxIndex != StorageBox))
                return new WorldInteraction[] { new WorldInteraction { ActionLangCode = free >= 0 ? "modernvehicles:interact-rackaway" : "modernvehicles:interact-rackfull", MouseButton = EnumMouseButton.Right } };
            if (place >= 0) return new WorldInteraction[] { Rack.Help(place) };
            bool bed = Bunk != null && es != null && es.SelectionBoxIndex == BunkBox;
            bool body = Spec.Parks && TowId == 0 && es != null && es.SelectionBoxIndex == BodyBox;
            bool cargo = storage != null && es != null && es.SelectionBoxIndex == StorageBox;
            string action = body ? "modernvehicles:interact-setup" : bed ? (WatchedAttributes.GetBool(EntityBehaviorVehicleStorage.BedLoadedKey) ? "modernvehicles:interact-bedfull" : "modernvehicles:interact-sleep") : cargo ? "modernvehicles:interact-storage" : Tow != null ? "modernvehicles:interact-unhitch" : "modernvehicles:interact-hitch";
            return new WorldInteraction[]
            {
                new WorldInteraction { ActionLangCode = action, MouseButton = EnumMouseButton.Right },
                new WorldInteraction { ActionLangCode = "modernvehicles:interact-pickup", HotKeyCode = "shift", MouseButton = EnumMouseButton.Right },
            };
        }
    }
}
