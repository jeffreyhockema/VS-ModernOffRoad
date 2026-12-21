using System;
using System.Collections.Generic;
using DirtBike.Sim;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// The bed of a sleeper trailer: what <see cref="BlockEntityBed"/> is to a bed block. One player lies in it, the game's own
    /// tiredness and time-lapse do the rest (they go by "is sleeping" and "sits on something"). Two things the game ties to the
    /// bed block are added by <see cref="SleeperPatches"/>: the eyelids closing, and shelter from rain and cold.
    ///
    /// Like the bed block it reports no entity of its own, so that a teleport takes the player out of bed instead of moving the
    /// trailer.
    /// </summary>
    public sealed class SleeperBunk : IMountableSeat, IMountable
    {
        public const string MountableClassName = "morvehiclesbunk";
        /// <summary>The game's rule for beds: up to this many hours awake is not tired enough.</summary>
        const float MinTiredness = 8f;

        readonly BunkSpec spec;
        readonly EntityPos seat = new EntityPos();
        readonly Vec3f eye = new Vec3f();
        readonly Matrixf mat = new Matrixf();
        readonly EntityControls controls = new EntityControls();
        readonly AnimationMetaData anim = new AnimationMetaData { Code = "sleep", Animation = "lie" }.Init();
        EntityAgent sleeper;
        double hours;
        float restTimer;

        public readonly EntityTrailer Trailer;

        public SleeperBunk(EntityTrailer trailer, BunkSpec spec)
        {
            Trailer = trailer;
            this.spec = spec;
            SeatId = "bunk-" + trailer.EntityId;
            controls.OnAction = OnControls;
        }

        /// <summary>Who lies in it. A player who left the game while asleep does not keep it.</summary>
        public EntityAgent Sleeper => sleeper != null && sleeper.Alive && sleeper.State != EnumEntityState.Despawned && sleeper.MountedOn == this ? sleeper : null;

        public bool Occupied => Sleeper != null;

        // ================================================================== server

        /// <summary>Server: puts the player to bed, or tells them why not. The rules of the bed block, plus an empty and standing bed.</summary>
        public void TrySleep(EntityAgent byEntity, bool bedFull)
        {
            if (!(byEntity is EntityPlayer ep) || Occupied && Sleeper == byEntity) return;
            IPlayer player = Trailer.World.PlayerByUid(ep.PlayerUID);
            if (player == null || !Trailer.World.Claims.TryAccess(player, Trailer.Pos.AsBlockPos, EnumBlockAccessFlags.Use)) return;
            string no = Occupied ? "modernvehicles:bunk-occupied"
                : bedFull ? "modernvehicles:bunk-full"
                : Trailer.Rolling ? "modernvehicles:bunk-moving"
                : Storm ? "cantsleep-tempstorm"
                : ep.GetBehavior<EntityBehaviorTiredness>() is EntityBehaviorTiredness t && t.Tiredness <= MinTiredness ? "not-tired-enough"
                : null;
            if (no != null) { VehiclePickup.Error(byEntity, "bunk", no); return; }
            ep.TryMount(this);
        }

        bool Storm => (!int.TryParse(Trailer.World.Config.GetString("temporalStormSleeping", "0"), out int allowed) || allowed == 0)
            && (Trailer.Api.ModLoader.GetModSystem<SystemTemporalStability>()?.StormStrength ?? 0) > 0;

        /// <summary>Server, every tick of the trailer: rest, and out of bed when rested, in a storm or when it drives off.</summary>
        public void ServerTick(float dt)
        {
            if (sleeper == null) return;
            EntityAgent who = Sleeper;
            if (who == null) { sleeper = null; Trailer.ShowSleeper(0); return; }
            if (Trailer.Rolling) { who.TryUnmount(); return; }
            if ((restTimer += dt) < 0.2f) return;
            restTimer = 0;
            double now = Trailer.World.Calendar.TotalHours, slept = now - hours;
            hours = now;
            if (slept <= 0) return;
            if (Storm) { who.TryUnmount(); return; }
            if (!(who.GetBehavior<EntityBehaviorTiredness>() is EntityBehaviorTiredness t)) return;
            t.Tiredness = Math.Max(0, t.Tiredness - (float)slept / Math.Max(0.05f, spec.Efficiency - 1f / 12f));
            if (t.Tiredness <= 0) who.TryUnmount();
        }

        void OnControls(EnumEntityAction action, bool on, ref EnumHandling handled)
        {
            if (action != EnumEntityAction.Sneak || !on) return;
            Sleeper?.TryUnmount();
            controls.StopAllMovement();
            handled = EnumHandling.PassThrough;
        }

        float missingTimer;

        /// <summary>
        /// Client, every tick: somebody lies in it for the server but not here. That happens when their entity arrived before the
        /// trailer. (The wait: whoever just got up is still in bed for the server for a moment.)
        /// </summary>
        public void ClientTick(float dt, long sleeperId)
        {
            if (sleeperId == 0 || Occupied) { missingTimer = 0; return; }
            if ((missingTimer += dt) < 2) return;
            missingTimer = 0;
            if (Trailer.World.GetEntityById(sleeperId) is EntityPlayer ep && ep.Alive && ep.MountedOn == null) ep.TryMount(this);
        }

        // ================================================================== getting in and out (both sides)

        public bool CanMount(EntityAgent entityAgent) => entityAgent is EntityPlayer && (!Occupied || Sleeper == entityAgent);

        public bool CanUnmount(EntityAgent entityAgent) => true;

        public void DidMount(EntityAgent entityAgent)
        {
            if (sleeper == entityAgent) return;
            if (Occupied) { entityAgent.TryUnmount(); return; }
            sleeper = entityAgent;
            Trailer.ShowSleeper(entityAgent.EntityId);
            hours = entityAgent.World.Calendar.TotalHours;
            restTimer = 0;
            // as the bed block: a moment later, the attributes may still be on their way
            entityAgent.Api.Event.EnqueueMainThreadTask(() =>
            {
                if (sleeper?.GetBehavior<EntityBehaviorTiredness>() is EntityBehaviorTiredness t) t.IsSleeping = true;
            }, "issleeping");
            if (entityAgent.Api is ICoreClientAPI capi && capi.World.Player?.Entity == entityAgent) capi.Input.MouseYaw = SeatPosition.Yaw;
        }

        public void DidUnmount(EntityAgent entityAgent)
        {
            if (sleeper != entityAgent) return;
            if (entityAgent.GetBehavior<EntityBehaviorTiredness>() is EntityBehaviorTiredness t) t.IsSleeping = false;
            sleeper = null;
            Trailer.ShowSleeper(0);
            controls.StopAllMovement();
            if (entityAgent.World.Side == EnumAppSide.Server && DoTeleportOnUnmount) StepOut(entityAgent);
        }

        /// <summary>Out of the side doors, else behind or in front of the trailer, else up through the roof.</summary>
        void StepOut(EntityAgent who)
        {
            IBlockAccessor ba = who.World.BlockAccessor;
            EntityPos at = Trailer.Pos;
            double hx = Math.Sin(at.Yaw), hz = Math.Cos(at.Yaw), side = Trailer.Spec.HalfWidth + 0.45, door = 0.5 * (spec.Fwd0 + spec.Fwd1);
            var spots = new List<(double f, double l, double u)>
            {
                (door, side, 0), (door, -side, 0), (-Trailer.Spec.Tail - 0.5, 0, 0), (Trailer.Spec.Length + 0.8, 0, 0),
                (door, 0, 0), (door, 0, 1), (door, 0, 2),
            };
            for (int pass = 0; pass < 2; pass++)
                foreach (double up in new[] { 0.05, 0.55, 1.05 })
                    foreach (var (f, l, u) in spots)
                    {
                        var p = new Vec3d(at.X + hx * f + hz * l, at.Y + u + up, at.Z + hz * f - hx * l);
                        if (who.World.CollisionTester.IsColliding(ba, who.CollisionBox, p, false)) continue;
                        if (pass == 0 && !DirtBikeSeat.HasGroundBelow(ba, p, at.Dimension)) continue;
                        who.TeleportTo(p);
                        return;
                    }
        }

        // ================================================================== where the sleeper is

        /// <summary>On the mattress, near the feet. The head is at the front, so the sleeper "looks" (towards the feet) to the rear.</summary>
        public EntityPos SeatPosition
        {
            get
            {
                bool server = Trailer.World.Side == EnumAppSide.Server;   // read from more than one thread there
                BikePose pose = server ? Trailer.FreshPose() : Trailer.Pose;
                EntityPos into = server ? new EntityPos() : seat;
                into.SetFrom(Trailer.Pos);
                pose.BodyPoint(-spec.Forward, spec.Up, spec.Left, out double x, out double y, out double z);
                into.X = x; into.Y = y; into.Z = z;
                into.Yaw = GameMath.Mod(pose.Yaw + GameMath.PI, GameMath.TWOPI);
                into.Pitch = 0;
                into.Roll = 0;
                return into;
            }
        }

        public EntityPos Position => SeatPosition;

        /// <summary>The eyes: at the pillow, a little above the mattress (world axes).</summary>
        public Vec3f LocalEyePos
        {
            get
            {
                float yaw = Trailer.Pose.Yaw;
                float s = GameMath.Sin(yaw), c = GameMath.Cos(yaw);
                eye.Set(s * spec.EyeForward + c * spec.EyeLeft, spec.EyeUp, c * spec.EyeForward - s * spec.EyeLeft);
                return eye;
            }
        }

        /// <summary>Lies the way the trailer stands: on a slope, or nose down on its jockey wheel.</summary>
        public Matrixf RenderTransform
        {
            get
            {
                BikePose pose = Trailer.Pose;
                float rotY = pose.Yaw + GameMath.PIHALF;
                Matrixf m = Trailer.World.Side == EnumAppSide.Server ? new Matrixf() : mat;
                return m.Identity().RotateY(rotY).RotateX(pose.Lean).RotateZ(-pose.BodyPitch).RotateY(-rotY);
            }
        }

        public Entity Passenger => Sleeper;
        public Entity Entity => null;
        public Entity OnEntity => null;
        public Entity Controller => null;
        public IMountable MountSupplier => this;
        public IMountableSeat[] Seats => seats ??= new IMountableSeat[] { this };
        IMountableSeat[] seats;
        public SeatConfig Config { get => null; set { } }
        public string SeatId { get; set; }
        public long PassengerEntityIdForInit { get; set; }
        public bool DoTeleportOnUnmount { get; set; } = true;
        public bool CanControl => false;
        public EnumMountAngleMode AngleMode => EnumMountAngleMode.FixateYaw;
        public AnimationMetaData SuggestedAnimation => anim;
        public bool SkipIdleAnimation => false;
        public float FpHandPitchFollow => 1f;
        public EntityControls Controls => controls;
        public EntityControls ControllingControls => null;
        public double StepPitch => 0;
        public bool AnyMounted() => Occupied;

        // ================================================================== saving

        public void MountableToTreeAttributes(TreeAttribute tree)
        {
            tree.SetString("className", MountableClassName);
            tree.SetLong("trailerId", Trailer.EntityId);
        }

        public static IMountableSeat Resolve(IWorldAccessor world, TreeAttribute tree)
            => (world.GetEntityById(tree.GetLong("trailerId")) as EntityTrailer)?.Bunk;
    }
}
