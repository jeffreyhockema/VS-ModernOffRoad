using System;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// Draws a trailer from <see cref="EntityTrailer.Pose"/>: wheels, springs, stand, cargo, tail lamps (lit with the vehicle's),
    /// dust and tyre tracks. Frame order and reference point as in <see cref="DirtBikeRenderer"/>.
    /// </summary>
    public class TrailerRenderer : EntityShapeRenderer
    {
        readonly EntityTrailer trailer;
        readonly DirtBikeModSystem modSys;
        static readonly DirtBikeConfig defaultCfg = new DirtBikeConfig();
        DirtBikeConfig Cfg => modSys?.Config ?? defaultCfg;

        const int Spin = 0, SuspR = 1, SuspRL = 2, SuspRR = 3, LensOn = 4, BrakeOn = 5, Parked = 6, Loaded = 7, BedLoaded = 8, Hatch = 9, Ramp = 10, Lower = 11, Reel = 12;
        readonly ModelJoints joints = new ModelJoints("wheelspinrear", "susprear", "susprl", "susprr", "lights", "brake", "parked", "loaded", "bedloaded", "hatch", "ramp", "lower", "reel");
        readonly SuspensionMath susp = new SuspensionMath();
        readonly WheelGround wheelGround;
        readonly double[] ground = { double.NaN, double.NaN, double.NaN, double.NaN };
        VehicleEffects effects;
        ToolRackRenderer rack;
        double wheelAngle;
        float hatch, ramp, lower = float.NaN;
        double reelAngle;
        ImplementEffects work;
        float Side => trailer.Profile.Implement?.Side ?? 0;
        long frame = -10;

        public TrailerRenderer(Entity entity, ICoreClientAPI api) : base(entity, api)
        {
            trailer = entity as EntityTrailer;
            modSys = api.ModLoader.GetModSystem<DirtBikeModSystem>();
            DoRenderHeldItem = false;
            shouldSwivelFromMotion = false;
            glitchAffected = false;
            wheelGround = new WheelGround(api.World);
            if (trailer == null) return;
            effects = new VehicleEffects(api, trailer);
            if (trailer.Profile.Implement != null) work = new ImplementEffects(api, trailer);
            trailer.TrailerRenderer = this;
        }

        EntityPlayer Self => capi.World.Player?.Entity;

        protected override void determineSidewaysSwivel(float dt)
        {
            nowSwivelRad = 0;
        }

        public override void BeforeRender(float dt)
        {
            base.BeforeRender(dt);
            if (trailer == null || Self == null) return;
            if (capi.IsGamePaused || !(dt > 0)) { trailer.HoldFrame(); return; }
            trailer.FrameUpdate(dt);
            BikePose pose = trailer.Pose;
            wheelAngle = GameMath.Mod(wheelAngle + trailer.RolledNow / Math.Max(0.1, pose.WheelRadius), GameMath.TWOPI);
            UpdateSuspension(pose, dt);
            UpdateJoints(dt);

            double impact = trailer.TakeImpact();
            if (impact > 6)
            {
                float vol = GameMath.Clamp((float)(impact - 5) / 14f, 0.15f, 0.8f);
                capi.World.PlaySoundAt(new AssetLocation("game:sounds/thud"), pose.X, pose.BaseY, pose.Z, null, true, 24, vol);
                effects?.OnLanded(pose, (float)impact, Cfg);
            }
            effects?.Update(pose, Math.Min(dt, 0.25f), Cfg);
            work?.Particles(pose, Math.Min(dt, 0.25f), Cfg, entity.Pos.InternalY - entity.Pos.Y);
        }

        void UpdateSuspension(BikePose pose, float dt)
        {
            VehicleRig rig = trailer.Rig;
            if (rig == null) return;
            bool snap = BikeRenderClock.Frame - frame > 1;
            frame = BikeRenderClock.Frame;
            Vec3d cam = Self.CameraPos;
            double dx = pose.X - cam.X, dz = pose.Z - cam.Z, line = trailer.WheelLine;
            bool detail = dx * dx + dz * dz < 48 * 48;
            if (detail) wheelGround.Begin(entity.Pos.Dimension, Cfg.RideThroughLeaves);
            for (int i = 2; i < 4; i++)
            {
                pose.BodyPoint(0, 0, Side + (i == 2 ? rig.HalfTrackRear : -rig.HalfTrackRear), out double x, out _, out double z);
                double h = detail ? wheelGround.Height(x, line, z) : double.NaN;
                if (pose.Skimming || pose.OnWater && h < line - 0.4) h = line;
                ground[i] = h;
            }
            var axle = new SuspensionMath.Axle
            {
                Contact = line, Body = pose.BaseY, Unload = pose.Airborne ? 1 : 0,
                Travel = rig.TravelRear, Half = rig.HalfTrackRear, Independent = rig.IndependentRear,
            };
            susp.Update(default, axle, pose.BodyPitch, pose.Lean, ground, -Math.Tan(pose.Lean), 0.8, dt, snap);
        }

        void UpdateJoints(float dt)
        {
            if (!joints.Begin(entity.AnimManager)) return;
            VehicleLights.Lamps lamps = trailer.Tow?.VehicleRenderer?.Lamps;
            float travel = trailer.Rig?.TravelRear ?? 0;
            joints.Set(Spin, (float)(wheelAngle / GameMath.TWOPI * 35.0));
            joints.Set(SuspR, SuspensionMath.Frame(0.5 * (susp.Rise[2] + susp.Rise[3]), travel));
            joints.Set(SuspRL, SuspensionMath.Frame(susp.Rise[2], travel));
            joints.Set(SuspRR, SuspensionMath.Frame(susp.Rise[3], travel));
            joints.Set(LensOn, lamps != null && lamps.Headlights ? 1 : 0);
            joints.Set(BrakeOn, lamps != null && lamps.Brake ? 1 : 0);
            joints.Set(Parked, trailer.Tow == null ? 1 : 0);
            joints.Set(Loaded, entity.WatchedAttributes.GetBool(EntityBehaviorVehicleStorage.LoadedKey) ? 1 : 0);
            if (trailer.Profile.Implement != null)
            {
                float down = trailer.LoweredNow ? 1 : 0;
                lower = float.IsNaN(lower) ? down : GameMath.Clamp(lower + (down > lower ? dt : -dt) / 1.0f, 0f, 1f);
                joints.Set(Lower, lower * lower * (3 - 2 * lower) * joints.Last(Lower));
                // the shaft turns while the thing is down and the engine runs
                reelAngle = GameMath.Mod(reelAngle + ImplementEffects.ReelSpeed(trailer) * dt, GameMath.TWOPI);
                joints.Set(Reel, (float)(reelAngle / GameMath.TWOPI * 35.0));
            }
            // the ramp of the tool trailer lies on the ground while it stands on its own
            ramp = GameMath.Clamp(ramp + (trailer.Tow == null ? dt : -dt) / 1.1f, 0f, 1f);
            if (joints.Has(Ramp)) joints.Set(Ramp, ramp * ramp * (3 - 2 * ramp) * joints.Last(Ramp));
            if (!joints.Has(Hatch)) return;
            joints.Set(BedLoaded, entity.WatchedAttributes.GetBool(EntityBehaviorVehicleStorage.BedLoadedKey) ? 1 : 0);
            // up in a third of a second, gently at both ends
            hatch = GameMath.Clamp(hatch + (entity.WatchedAttributes.GetBool(EntityBehaviorVehicleStorage.OpenKey) ? dt : -dt) / 0.35f, 0f, 1f);
            joints.Set(Hatch, hatch * hatch * (3 - 2 * hatch) * joints.Last(Hatch));
        }

        /// <summary>Every client tick, drawn or not.</summary>
        public void UpdateSound(float dt) => work?.Sound(trailer.Pose, dt, Cfg.EngineVolume);

        /// <summary>World position of the bottom of a wheel as drawn (even = left, odd = right).</summary>
        public void WheelContact(int wheel, out double x, out double y, out double z, out bool grounded)
        {
            BikePose pose = trailer.Pose;
            float half = trailer.Rig?.HalfTrackRear ?? 0.6f, r = pose.WheelRadius;
            bool left = (wheel & 1) == 0;
            pose.BodyPoint(0, r + (float)susp.Rise[left ? 2 : 3], Side + (left ? half : -half), out x, out y, out z);
            double rotY = pose.Yaw + GameMath.PIHALF, sinL = Math.Sin(pose.Lean);
            x -= r * sinL * Math.Sin(rotY);
            y -= r * Math.Cos(pose.Lean);
            z -= r * sinL * Math.Cos(rotY);
            grounded = !pose.Airborne;
        }

        public override void DoRender3DOpaque(float dt, bool isShadowPass)
        {
            EntityPlayer self = Self;
            if (isSpectator || trailer == null || self == null)
            {
                base.DoRender3DOpaque(dt, isShadowPass);
                return;
            }
            // who sits on the vehicle in front sees it relative to the seat, like the vehicle itself: rigid at the hitch
            DirtBikeRenderer.PlaceModel(trailer.Pose, entity, trailer.Tow, self, ModelMat, OriginPos);
            if (isShadowPass) DoRender3DAfterOIT(dt, true);
            if (trailer.Rack != null) (rack ??= new ToolRackRenderer(capi, trailer.Rack)).Render(dt, isShadowPass, ModelMat, lightrgbs);
        }

        public override void Dispose()
        {
            effects?.Dispose();
            effects = null;
            work?.Dispose();
            work = null;
            if (trailer != null && trailer.TrailerRenderer == this) trailer.TrailerRenderer = null;
            base.Dispose();
        }
    }
}
