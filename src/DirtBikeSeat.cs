using System;
using System.Collections.Generic;
using System.Linq;
using DirtBike.Sim;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// A seat that places its passenger by math from the bike's single <see cref="EntityDirtBike.Pose"/> (the same
    /// instance the renderer draws the bike from), so riders stay glued to the bike through every bump, lean and
    /// jump. The rider rides the pose's calm rider line (SeatY / SeatPitch): standing on the pegs while the bike
    /// works underneath.
    ///
    /// Seat config attributes (entity json, seats[].attributes):
    ///   riderPos: { x: forward, y: up, z: left }  where the passenger's origin (feet) sits relative to the rider
    ///             line under the bike centre, in blocks
    ///   animation: player animation to use while seated
    ///
    /// Pitch and lean of the rider are applied through RenderTransform as a rotation about the rider's feet;
    /// SeatPosition.Pitch/Roll stay 0 (the engine would otherwise add its own pitch about a point half a block
    /// below the feet, and copy the roll into remote passengers' Pos).
    /// </summary>
    public class DirtBikeSeat : EntityRideableSeat
    {
        public const string MountableClassName = "dirtbike";

        Vec3f riderPos = new Vec3f(-0.3f, 0.44f, 0);
        AnimationMetaData anim;
        readonly Matrixf riderMat = new Matrixf();
        /// <summary>Scratch position for the physics host (pushing the local rider after a tick).</summary>
        internal readonly EntityPos ScratchPos = new EntityPos();

        public DirtBikeSeat(IMountable mountable, string seatId, SeatConfig config) : base(mountable, seatId, config)
        {
            RideableClassName = MountableClassName;
            ReadConfig();
        }

        public override SeatConfig Config
        {
            get => base.Config;
            set { base.Config = value; ReadConfig(); }
        }

        void ReadConfig()
        {
            var attrs = config?.Attributes;
            if (attrs == null) return;
            var rp = attrs["riderPos"];
            if (rp.Exists)
            {
                riderPos = new Vec3f(rp["x"].AsFloat(-0.3f), rp["y"].AsFloat(0.44f), rp["z"].AsFloat(0f));
            }
            string animCode = attrs["animation"].AsString("rideelk-idle");
            anim = new AnimationMetaData
            {
                Code = "dirtbike-" + animCode,
                Animation = animCode,
                AnimationSpeed = 1f,
                Weight = 10f,
                BlendMode = EnumAnimationBlendMode.Average,
                EaseInSpeed = 8f,
                EaseOutSpeed = 8f,
                WithFpVariant = attrs["withFpVariant"].AsBool(true),
            }.Init();
        }

        EntityDirtBike Bike => Entity as EntityDirtBike;

        /// <summary>Largest vertical gap (blocks) drawn between the rider's feet and the bike's pegs.</summary>
        public const float MaxPegGap = 0.1f;

        public override EnumMountAngleMode AngleMode => EnumMountAngleMode.FixateYaw;

        public override AnimationMetaData SuggestedAnimation => anim;

        public override float FpHandPitchFollow => 0.4f;

        /// <summary>First-person eye height above the seat position (rider's feet), blocks.</summary>
        public float DefaultEyeHeight => config?.EyeHeight ?? 1.45f;

        readonly Vec3f eyeVec = new Vec3f();

        /// <summary>
        /// Offset of the camera's orbit centre / first-person eye from the seat position, world axes. The engine
        /// copies it into the player's LocalEyePos every frame (EntityPlayer.updateEyeHeight, called by the vanilla
        /// camera at Before order 0.0). While the chase camera drives the view (third person, local driver) it is
        /// the point on the bike the camera looks at, computed this frame at order -1.0 (BikeChaseCamera);
        /// otherwise the rider's eyes, as in 2.0.
        /// </summary>
        public override Vec3f LocalEyePos
        {
            get
            {
                if (BikeChaseCamera.TryGetEyeOffset(this, eyeVec)) return eyeVec;
                eyeVec.Set(0, DefaultEyeHeight, 0);
                return eyeVec;
            }
        }

        public override EntityPos SeatPosition
        {
            get
            {
                var bike = Bike;
                if (bike == null) return seatPos.SetFrom(mountedEntity.Position);
                // the server reads seats from more than one thread: a fresh position per call there
                EntityPos into = bike.Api.Side == EnumAppSide.Server ? new EntityPos() : seatPos;
                LoadSeatPosition(bike.Pose, into);
                return into;
            }
        }

        /// <summary>Seat (rider feet) position and heading for a given pose.</summary>
        public void LoadSeatPosition(BikePose pose, EntityPos into)
        {
            var bike = Bike;
            if (bike != null) into.SetFrom(bike.Pos); // dimension, motion
            pose.SeatPoint(riderPos.X, riderPos.Y, riderPos.Z, out double x, out double y, out double z);
            into.X = x; into.Y = y; into.Z = z;
            into.Yaw = pose.Yaw;
            into.Pitch = 0;
            into.Roll = 0;
        }

        /// <summary>Leans and pitches the rider's body with the rider line (rotation about the rider's feet).</summary>
        public override Matrixf RenderTransform
        {
            get
            {
                var bike = Bike;
                if (bike == null) { riderMat.Identity(); return riderMat; }
                Matrixf mat = bike.Api.Side == EnumAppSide.Server ? new Matrixf() : riderMat; // server: not shared across threads
                // Like the engine (which skips the seat pitch for a mounted first-person player): for our own
                // first-person body/hands only lean, no pitch and no shift (the hands would bob in view).
                // Otherwise the drawn rider is kept within 0.1 blocks of the pegs (the camera stays on the calm line).
                bool fpSelf = false;
                if (bike.Api is ICoreClientAPI capi)
                {
                    var me = capi.World.Player;
                    fpSelf = me != null && Passenger == me.Entity && me.CameraMode == EnumCameraMode.FirstPerson;
                }
                if (fpSelf) bike.Pose.RiderRotation(mat, false);
                else bike.Pose.RiderRotation(mat, true, riderPos.X, riderPos.Y, riderPos.Z, MaxPegGap);
                return mat;
            }
        }

        public override bool CanMount(EntityAgent entityAgent)
        {
            // a bike lying in deep water cannot be ridden (pick it up with shift + right click, or wade it ashore)
            if (entityAgent is not EntityPlayer ep || (Bike?.InDeepWater ?? false)) return false;
            return !CanControl || MayDrive(ep);
        }

        /// <summary>
        /// The driver's seat in a claim: the owner, or somebody with access to the claim (VehicleAccess). Only the server
        /// can tell; the client has already mounted by then, so the server sends it back out (MountRefusedMsg). Passenger
        /// seats are free: nobody can take a vehicle away from one.
        /// </summary>
        bool MayDrive(EntityPlayer ep)
        {
            EntityDirtBike bike = Bike;
            if (bike == null || bike.World.Side != EnumAppSide.Server || bike.World.PlayerByUid(ep.PlayerUID) is not IServerPlayer player) return true;
            if (VehicleAccess.Owner(bike) == null)
            {
                // from before owners were kept: whoever may drive it first in its place owns it from now on
                if (!VehicleAccess.Allowed(bike, player, EnumBlockAccessFlags.Use, tell: false)) return Refuse(bike, player);
                VehicleAccess.SetOwner(bike, player);
                return true;
            }
            return VehicleAccess.Allowed(bike, player, EnumBlockAccessFlags.Use, tell: false) || Refuse(bike, player);
        }

        static bool Refuse(EntityDirtBike bike, IServerPlayer player)
        {
            bike.Api.ModLoader.GetModSystem<DirtBikeModSystem>()?.SendMountRefused(player, bike.EntityId);
            return false;
        }

        public override void DidUnmount(EntityAgent entityAgent)
        {
            if (Passenger?.AnimManager != null && anim != null)
            {
                Passenger.AnimManager.StopAnimation(anim.Code);
            }
            base.DidUnmount(entityAgent);
        }

        protected override void tryTeleportToFreeLocation()
        {
            IWorldAccessor world = Passenger.World;
            IBlockAccessor ba = world.BlockAccessor;
            var bike = Bike;
            EntityPos bpos = bike?.Pos ?? Passenger.Pos;
            double hx = Math.Sin(bpos.Yaw), hz = Math.Cos(bpos.Yaw);
            // clear of the body: 1.1 beside and 1.6 behind a bike or a quad, further for the wide, long ones
            SimTuning body = bike?.Physics?.Tuning;
            double side = Math.Max(1.1, (body?.FootprintHalfWidth ?? 0) + 0.55);
            double behind = Math.Max(1.6, -(body?.TailOffset ?? 0) + 0.5), front = (body?.NoseOffset ?? 1) + 0.5;
            // out of one's own door: the driver sits left and steps out left, the passenger beside them to the right, each in
            // line with the seat. On a bike everybody sits in the middle: left first.
            bool sideBySide = Math.Abs(riderPos.Z) > 0.1f;
            double own = sideBySide && riderPos.Z < 0 ? -side : side, at0 = sideBySide ? riderPos.X : 0;
            Vec3d Spot(double forward, double left, double up) => bpos.XYZ.Add(hx * forward + hz * left, up, hz * forward - hx * left);
            // Try the near side, the far side, behind, then on top of where the bike is. The wheel line can sit up to half a
            // block inside a block top near step edges (smooth "dirt" ground), so each spot is also tried higher up.
            var candidates = new List<Vec3d> { Spot(at0, own, 0.05), Spot(at0, -own, 0.05), Spot(-behind, 0, 0.05) };
            if (sideBySide) candidates.Add(Spot(front, 0, 0.05));
            candidates.Add(Spot(0, 0, 0.05));
            candidates.Add(Spot(0, 0, 1.05));
            // a roofed one parked in a tight garage: better on the roof than in the wall
            if (sideBySide) candidates.Add(Spot(0, 0, 2.05));
            // pass 0 wants solid ground within 1.5 blocks below (no stepping off a ledge into a drop), pass 1 takes any free spot
            for (int pass = 0; pass < 2; pass++)
            {
                foreach (double up in new[] { 0.0, 0.55 })
                {
                    foreach (var c in candidates)
                    {
                        Vec3d at = c.AddCopy(0, up, 0);
                        if (world.CollisionTester.IsColliding(ba, Passenger.CollisionBox, at, false)) continue;
                        if (pass == 0 && !HasGroundBelow(ba, at, bpos.Dimension)) continue;
                        Passenger.TeleportTo(at);
                        return;
                    }
                }
            }
        }

        internal static bool HasGroundBelow(IBlockAccessor ba, Vec3d at, int dimension)
        {
            var bp = new BlockPos((int)Math.Floor(at.X), 0, (int)Math.Floor(at.Z), dimension);
            foreach (double drop in new[] { 0.15, 1.15 })
            {
                bp.Y = (int)Math.Floor(at.Y - drop);
                Block b = ba.GetBlock(bp, BlockLayersAccess.Solid);
                if (b != null && b.Id != 0 && b.SideSolid[BlockFacing.UP.Index]) return true;
            }
            return false;
        }

        public static IMountableSeat ResolveMountable(IWorldAccessor world, TreeAttribute tree)
        {
            var seatable = world.GetEntityById(tree.GetLong("entityIdMount"))?.GetBehavior<EntityBehaviorSeatable>();
            return seatable?.Seats?.FirstOrDefault(s => s.SeatId == tree.GetString("seatId"));
        }
    }
}
