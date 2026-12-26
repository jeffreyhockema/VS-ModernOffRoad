using System;
using DirtBike.Sim;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// Draws the bike from <see cref="EntityDirtBike.Pose"/> (latched once per frame, see EntityDirtBike for the
    /// timing), drives the joints of the model (wheels, steering, suspension, lamp lenses; names and frames in
    /// tools/vkit/README.md), and owns the engine sound, landing thumps and camera shake. Particles are
    /// VehicleEffects, the light of the lamps VehicleLights, the riding camera BikeChaseCamera.
    ///
    /// Nothing here feeds back into the physics or the camera position, and every per-frame filter is an exact
    /// exponential step (stable and frame-rate independent for any frame time).
    /// </summary>
    public class DirtBikeRenderer : EntityShapeRenderer
    {
        readonly EntityDirtBike bike;
        DirtBikeModSystem modSys;
        DirtBikeConfig Cfg => modSys?.Config ?? defaultCfg;
        static readonly DirtBikeConfig defaultCfg = new DirtBikeConfig();

        // cosmetic animation state
        double wheelAngleF, wheelAngleR;
        /// <summary>Crawler track: how far it is between two lugs, 0..1.</summary>
        double crawled;
        /// <summary>The same for the two tracks of a bulldozer.</summary>
        double crawledL, crawledR;
        float yawBefore = float.NaN, turning;
        float rearWheelSpeed, steerVis;

        // suspension: presentation only, see SuspensionMath
        readonly SuspensionMath susp = new SuspensionMath();
        readonly WheelGround wheelGround;
        readonly double[] ground = { double.NaN, double.NaN, double.NaN, double.NaN };
        long suspFrame = -10;
        /// <summary>Beyond this distance (blocks) the ground under the single wheels is not looked up.</summary>
        const double GroundDetailRange = 48;

        readonly VehicleLights lights;
        VehicleLights.Lamps lamps;
        /// <summary>Headlights and brake lamps of this vehicle (a trailer lights its own with them).</summary>
        internal VehicleLights.Lamps Lamps => lamps;
        VehicleEffects effects;
        DozerEffects dozerEffects;

        // sound
        EngineSound engine;
        float wet, ford;
        bool wasOccupied;

        public DirtBikeRenderer(Entity entity, ICoreClientAPI api) : base(entity, api)
        {
            bike = entity as EntityDirtBike;
            modSys = api.ModLoader.GetModSystem<DirtBikeModSystem>();
            DoRenderHeldItem = false;
            shouldSwivelFromMotion = false;
            glitchAffected = false;

            wheelGround = new WheelGround(api.World, VehicleProfile.For(entity.Properties, api.Logger).CrawlerPitch > 0);
            effects = new VehicleEffects(api, bike);
            lights = modSys?.Lights;
            lamps = lights?.Register(bike);
            bike.VehicleRenderer = this;
        }

        EntityPlayer Self => capi.World.Player?.Entity;

        protected override void determineSidewaysSwivel(float dt)
        {
            nowSwivelRad = 0;
        }

        static readonly float[] ScaleVec = new float[3];

        static float Exp1(float dt, float rate) => 1f - (float)Math.Exp(-dt * rate);

        // ================================================================== per frame (Before stage, 0.4)

        public override void BeforeRender(float dt)
        {
            base.BeforeRender(dt);
            if (bike == null || Self == null) return;
            if (capi.IsGamePaused || !(dt > 0))
            {
                bike.LatchRenderPose();
                return;
            }

            // hand-over checks, remote estimate, and the latch of this frame's pose (before the physics ticks)
            bike.FrameUpdate(dt);
            BikePose pose = bike.Pose;
            culledX = double.NaN;   // UpdateSoundCulled starts its estimate afresh the next time
            if (culled != null) culled.Speed = pose.Speed;

            ConsumeEvents(pose);
            UpdateWheelsAndSteer(pose, dt);
            UpdateSuspension(pose, dt);
            UpdateAnimations(pose);
            UpdateSound(pose, dt);
            bike.Effects?.Update(pose, dt, Cfg);
            effects?.Update(pose, Math.Min(dt, 0.25f), Cfg);
            dozerEffects?.Particles(pose, Math.Min(dt, 0.25f), Cfg, entity.Pos.InternalY - entity.Pos.Y);
        }

        long eventFrame = -10;

        void ConsumeEvents(BikePose pose)
        {
            var phys = bike.Physics;
            bool mounted = bike.LocalPlayerMounted;
            if (phys != null && phys.LocallySimulated)
            {
                BikeEvents e = phys.TakeEvents();
                if (e.LandImpact > 0) OnLanded(pose, e.LandImpact, true);
                else if (e.BottomOut > 3) OnLanded(pose, e.BottomOut * 1.5f, true);
                if (e.WallImpact > 0) OnWallHit(pose, e.WallImpact, true);
                if (e.Splash)
                {
                    bike.Effects?.OnSplash(pose, e.SplashStrength, Cfg);
                    effects?.OnSplash(pose, e.SplashStrength, Cfg);
                }
            }
            else
            {
                float impact = bike.Estimator.LandImpact;
                bike.Estimator.LandImpact = 0;
                // out of view until now, while its trailer kept the estimate running: that landing is long over
                bool drawn = BikeRenderClock.Frame - eventFrame <= 1;
                if (impact > 0 && drawn) OnLanded(pose, impact, mounted);
            }
            eventFrame = BikeRenderClock.Frame;
        }

        void UpdateWheelsAndSteer(BikePose pose, float dt)
        {
            float speed = pose.Speed;
            // rear wheel: spins up with wheelspin and when revving in the air (cosmetic)
            float target = speed * (1f + 2.5f * pose.RearSlip);
            if (pose.Airborne && pose.Throttle > 0.5f) target = Math.Max(Math.Abs(speed), 22f) * (speed < 0 ? -1 : 1);
            rearWheelSpeed += (target - rearWheelSpeed) * Exp1(dt, 8f);
            float wr = Math.Max(0.1f, pose.WheelRadius);
            wheelAngleF = GameMath.Mod(wheelAngleF + speed * dt / Math.Max(0.1f, bike.Profile.WheelRadiusFront), GameMath.TWOPI);
            wheelAngleR = GameMath.Mod(wheelAngleR + rearWheelSpeed * dt / wr, GameMath.TWOPI);
            float pitch = bike.Profile.CrawlerPitch / 16f;
            if (pitch > 0) crawled = GameMath.Mod(crawled + rearWheelSpeed * dt / pitch, 1.0);
            steerVis += (pose.Steer - steerVis) * Exp1(dt, 12f);
            DozerSpec dozer = bike.Profile.Dozer;
            if (dozer != null)
            {
                // the inner track runs slower or backwards
                float yaw = float.IsNaN(yawBefore) ? 0 : GameMath.AngleRadDistance(yawBefore, pose.Yaw) / dt;
                yawBefore = pose.Yaw;
                turning += (GameMath.Clamp(yaw, -3f, 3f) - turning) * Exp1(dt, 15f);
                float apart = turning * (bike.Physics?.Tuning.TrackHalf ?? 0.95f);
                crawledL = GameMath.Mod(crawledL + (rearWheelSpeed - apart) * dt / dozer.TrackPitch, 1.0);
                crawledR = GameMath.Mod(crawledR + (rearWheelSpeed + apart) * dt / dozer.TrackPitch, 1.0);
            }
        }

        /// <summary>
        /// Wheel movement of this frame. The pose carries the body (at the real chassis line) and the contact height of each
        /// axle; on top come the ground under the single wheels and the droop of unloaded ones.
        /// </summary>
        void UpdateSuspension(BikePose pose, float dt)
        {
            VehicleRig rig = bike.Rig;
            if (rig == null || !(rig.TravelFront > 0 || rig.TravelRear > 0)) { Array.Clear(susp.Rise, 0, 4); return; }
            bool snap = BikeRenderClock.Frame - suspFrame > 1; // first frame, or culled meanwhile
            suspFrame = BikeRenderClock.Frame;

            bool four = rig.WheelCount == 4;
            Vec3d cam = Self.CameraPos;
            double dx = pose.X - cam.X, dz = pose.Z - cam.Z;
            bool detail = dx * dx + dz * dz < GroundDetailRange * GroundDetailRange;
            if (detail) wheelGround.Begin(entity.Pos.Dimension, Cfg.RideThroughLeaves);
            SimTuning t = bike.Physics?.Tuning;
            float armF = t?.WheelFront ?? 0.78f, armR = t?.WheelRear ?? -0.72f;
            for (int i = 0; i < 4; i++)
            {
                ground[i] = double.NaN;
                if (!detail || !four && (i & 1) == 1) continue;
                bool front = i < 2;
                float half = front ? rig.HalfTrackFront : rig.HalfTrackRear;
                double line = front ? pose.WheelFrontY : pose.WheelRearY;
                pose.BodyPoint(-(front ? armF : armR), 0, (i & 1) == 0 ? half : -half, out double x, out _, out double z);
                double h = wheelGround.Height(x, line, z);
                // planing: the wheels run on the water, not on the bed below it
                if (pose.Skimming || pose.OnWater && h < line - 0.4) h = line;
                ground[i] = h;
            }
            if (!four) { ground[1] = ground[0]; ground[3] = ground[2]; }

            bool simulated = bike.Physics?.LocallySimulated == true;
            // The sim knows the contact height of each axle, which is all a bike driven here needs. The two sides of a
            // four-wheeler and the small bumps of vehicles simulated elsewhere come from the ground itself.
            double follow = four ? 0.8 : simulated ? 0 : 0.6;
            double cosL = Math.Cos(pose.Lean), sinP = Math.Sin(pose.BodyPitch);
            var f = new SuspensionMath.Axle
            {
                Contact = pose.WheelFrontY, Body = pose.BaseY + armF * sinP * cosL, Unload = pose.UnloadFront,
                Travel = rig.TravelFront, Half = rig.HalfTrackFront, Independent = rig.IndependentFront,
            };
            var r = new SuspensionMath.Axle
            {
                Contact = pose.WheelRearY, Body = pose.BaseY + armR * sinP * cosL, Unload = pose.UnloadRear,
                Travel = rig.TravelRear, Half = rig.HalfTrackRear, Independent = rig.IndependentRear,
            };
            susp.Update(f, r, pose.BodyPitch, pose.Lean, ground, Math.Tan(GameMath.Clamp(pose.CrossSlope, -0.6f, 0.6f)), follow, dt, snap);
        }

        /// <summary>World position of the bottom of a wheel as drawn (see EntityDirtBike.WheelContact).</summary>
        public void WheelContact(int wheel, out double x, out double y, out double z, out bool grounded)
        {
            BikePose pose = bike.Pose;
            VehicleRig rig = bike.Rig;
            SimTuning t = bike.Physics?.Tuning;
            wheel &= 3;
            bool front = wheel < 2;
            float arm = front ? t?.WheelFront ?? 0.78f : t?.WheelRear ?? -0.72f;
            float half = rig == null ? 0 : front ? rig.HalfTrackFront : rig.HalfTrackRear;
            float r = front ? bike.Profile.WheelRadiusFront : pose.WheelRadius;
            // the axle moves with the body; the tyre touches one radius below it in the plane of the wheel (lean, no pitch)
            pose.BodyPoint(-arm, r + (float)susp.Rise[wheel], (wheel & 1) == 0 ? half : -half, out x, out y, out z);
            double rotY = pose.Yaw + GameMath.PIHALF, sinL = Math.Sin(pose.Lean);
            x -= r * sinL * Math.Sin(rotY);
            y -= r * Math.Cos(pose.Lean);
            z -= r * sinL * Math.Cos(rotY);
            grounded = (front ? pose.UnloadFront : pose.UnloadRear) < 0.5f;
        }

        // ================================================================== animations

        const int SpinF = 0, SpinR = 1, Steer = 2, SuspF = 3, SuspR = 4, SuspFL = 5, SuspFR = 6, SuspRL = 7, SuspRR = 8, LensOn = 9, BrakeOn = 10, Crawler = 11, Loaded = 12, TrackL = 13, TrackR = 14, Blade = 15, Ripper = 16;
        readonly ModelJoints joints = new ModelJoints("wheelspinfront", "wheelspinrear", "steer", "suspfront", "susprear",
            "suspfl", "suspfr", "susprl", "susprr", "lights", "brake", "track", "loaded", "trackl", "trackr", "blade", "ripper");

        void UpdateAnimations(BikePose pose)
        {
            if (!joints.Begin(entity.AnimManager)) return;
            joints.Set(SpinF, (float)(wheelAngleF / GameMath.TWOPI * 35.0));
            joints.Set(SpinR, (float)(wheelAngleR / GameMath.TWOPI * 35.0));
            joints.Set(Steer, 10f + steerVis * 10f);

            float tf = pose.TravelFront, tr = pose.TravelRear;
            double[] rise = susp.Rise;
            joints.Set(SuspF, SuspensionMath.Frame(0.5 * (rise[0] + rise[1]), tf));
            joints.Set(SuspR, SuspensionMath.Frame(0.5 * (rise[2] + rise[3]), tr));
            joints.Set(SuspFL, SuspensionMath.Frame(rise[0], tf));
            joints.Set(SuspFR, SuspensionMath.Frame(rise[1], tf));
            joints.Set(SuspRL, SuspensionMath.Frame(rise[2], tr));
            joints.Set(SuspRR, SuspensionMath.Frame(rise[3], tr));

            joints.Set(LensOn, lamps != null && lamps.Headlights ? 1 : 0);
            joints.Set(BrakeOn, lamps != null && lamps.Brake ? 1 : 0);
            // the track has moved on by one lug after frame 10, which looks like frame 0 again
            joints.Set(Crawler, (float)(10.0 * crawled));
            joints.Set(Loaded, entity.WatchedAttributes.GetBool(EntityBehaviorVehicleStorage.LoadedKey) ? 1 : 0);
            DozerClient work = bike.DozerWork;
            if (work != null)
            {
                DozerSpec s = work.Spec;
                joints.Set(TrackL, (float)(10.0 * crawledL));
                joints.Set(TrackR, (float)(10.0 * crawledR));
                joints.Set(Blade, (work.Arm - s.BladeLow) / (s.BladeHigh - s.BladeLow) * joints.Last(Blade));
                joints.Set(Ripper, work.Rip * joints.Last(Ripper));
            }
        }

        // ================================================================== events

        void OnLanded(BikePose pose, float impact, bool local)
        {
            if (impact < 6) return;
            float vol = GameMath.Clamp((impact - 6) / 14f, 0.15f, 1f);
            capi.World.PlaySoundAt(new AssetLocation("game:sounds/thud"), pose.X, pose.BaseY, pose.Z, null, true, 24, vol);
            if (local && Cfg.CameraShake) capi.World.AddCameraShake(Math.Min(0.3f, (impact - 6) * 0.025f));
            effects?.OnLanded(pose, impact, Cfg);
        }

        void OnWallHit(BikePose pose, float impact, bool local)
        {
            if (impact < 5) return;
            float vol = GameMath.Clamp((impact - 5) / 15f, 0.2f, 1f);
            capi.World.PlaySoundAt(new AssetLocation("game:sounds/thud"), pose.X, pose.BaseY + 0.5, pose.Z, null, true, 24, vol);
            if (local && Cfg.CameraShake) capi.World.AddCameraShake(Math.Min(0.35f, impact * 0.02f));
        }

        // ================================================================== model matrix

        public override void DoRender3DOpaque(float dt, bool isShadowPass)
        {
            EntityPlayer self = Self;
            if (isSpectator || bike == null || self == null)
            {
                base.DoRender3DOpaque(dt, isShadowPass);
                return;
            }

            // after the physics window: this frame's latch
            PlaceModel(bike.Pose, entity, entity, self, ModelMat, OriginPos);

            if (isShadowPass)
            {
                DoRender3DAfterOIT(dt, true);
            }
        }

        /// <summary>
        /// Model matrix of a pose. Reference point: when we sit on <paramref name="carrier"/> the camera and our own model are
        /// on our seat, so everything that belongs to it is drawn relative to the render-time seat: vehicle, trailer and rider
        /// are then rigid by construction. Otherwise the camera. Differences are taken in double before the cast (world
        /// coordinates can be ~500000).
        /// </summary>
        internal static void PlaceModel(BikePose pose, Entity entity, Entity carrier, EntityPlayer self, float[] modelMat, Vec3f originPos)
        {
            double dimY = entity.Pos.InternalY - entity.Pos.Y;
            Vec3d cam = self.CameraPos;
            double rx = cam.X, ry = cam.Y, rz = cam.Z;
            IMountableSeat mySeat = self.MountedOn;
            if (mySeat != null && (carrier != null && mySeat.Entity == carrier || mySeat is SleeperBunk bunk && bunk.Trailer == entity))
            {
                EntityPos sp = mySeat.SeatPosition;
                rx = sp.X; ry = sp.InternalY; rz = sp.Z;
            }
            Mat4f.Identity(modelMat);
            Mat4f.Translate(modelMat, modelMat, (float)(pose.X - rx), (float)(pose.BaseY + dimY - ry), (float)(pose.Z - rz));
            Mat4f.Mul(modelMat, modelMat, pose.Body.Values);
            ScaleVec[0] = ScaleVec[1] = ScaleVec[2] = entity.Properties.Client.Size;
            Mat4f.Scale(modelMat, modelMat, ScaleVec);
            Mat4f.Translate(modelMat, modelMat, -0.5f, 0f, -0.5f);
            originPos.Set((float)(pose.X - cam.X), (float)(pose.BaseY + dimY - cam.Y), (float)(pose.Z - cam.Z));
        }

        // ================================================================== sound

        void UpdateSound(BikePose pose, float dt)
        {
            bool occupied = bike.EngineRuns;
            DirtBikeConfig cfg = Cfg;
            if (bike.DozerWork != null)
            {
                dozerEffects ??= new DozerEffects(capi, bike.DozerWork);
                float apart = Math.Abs(turning) * (bike.Physics?.Tuning.TrackHalf ?? 0.95f);
                dozerEffects.Sound(pose, dt, Math.Abs(pose.Speed) + apart, cfg.EngineVolume);
            }

            if (occupied != wasOccupied)
            {
                if (occupied)
                {
                    engine?.Dispose();
                    engine = cfg.EngineVolume > 0 ? new EngineSound(capi, bike.Profile.Engine, (int)entity.EntityId) : null;
                    engine?.Start(pose.X, pose.BaseY, pose.Z, cfg.EngineVolume);
                }
                else StopEngineSound(pose.X, pose.BaseY, pose.Z);
                wasOccupied = occupied;
            }
            if (engine == null) return;

            // water: lower and muffled while fording, cut once the bike is under (2.1)
            float wetTarget = pose.InDeepWater ? 1f : 0f;
            float fordTarget = pose.OnWater && !pose.Skimming && !pose.InDeepWater ? 1f : 0f;
            wet += (wetTarget - wet) * Exp1(dt, 12f);
            ford += (fordTarget - ford) * Exp1(dt, 6f);

            EntityPlayer self = Self;
            var phys = bike.Physics;
            engine.Update(new EngineSound.Frame
            {
                Pose = pose,
                Dt = dt,
                Volume = cfg.EngineVolume * (1f - 0.5f * ford) * (1f - wet),
                PitchScale = 1f - 0.12f * ford,
                TopSpeed = (float)(phys?.Tuning.BoostMaxSpeed ?? cfg.BoostMaxSpeed),
                EstimateThrottle = phys == null || !phys.LocallySimulated,
                WorkLoad = bike.WorkLoad,
                Sputter = phys?.EasingOff == true && !bike.Profile.Fuel.Battery,
                ListenerOnBoard = self?.MountedOn?.Entity == entity,
                Listener = self?.CameraPos,
            });
        }

        BikePose culled;
        double culledX = double.NaN, culledZ;

        /// <summary>
        /// The engine skips BeforeRender for a frustum-culled / out-of-range bike: without this its engine would hold its
        /// last note (a vehicle passing behind the listener) and keep playing after the rider got off. Called from the
        /// bike's client game tick while it is not rendered. The own vehicle's pose stays live; somebody else's is
        /// estimated from where it moved, which is all the engine model needs (speed, and the throttle guessed from it).
        /// </summary>
        public void UpdateSoundCulled(float dt)
        {
            if (bike == null || !(dt > 0) || capi.IsGamePaused) return;
            BikePose pose;
            if (bike.SimDriven) pose = bike.Pose;
            else
            {
                EntityPos p = entity.Pos;
                culled ??= new BikePose();
                float v = double.IsNaN(culledX) ? 0f : (float)(((p.X - culledX) * Math.Sin(p.Yaw) + (p.Z - culledZ) * Math.Cos(p.Yaw)) / dt);
                culledX = p.X; culledZ = p.Z;
                culled.X = p.X; culled.BaseY = p.Y; culled.Z = p.Z; culled.Yaw = p.Yaw;
                culled.Speed += (GameMath.Clamp(v, -60f, 60f) - culled.Speed) * Exp1(dt, 6f);
                culled.Airborne = p.Motion.Y != 0;
                culled.OnWater = bike.FeetInLiquid;
                pose = culled;
            }
            UpdateSound(pose, dt);
        }

        void StopEngineSound(double x, double y, double z)
        {
            if (engine == null) return;
            engine.Stop(x, y, z, Cfg.EngineVolume);
            engine.Dispose();
            engine = null;
        }

        public override void Dispose()
        {
            engine?.Dispose();
            engine = null;
            effects?.Dispose();
            effects = null;
            dozerEffects?.Dispose();
            dozerEffects = null;
            lights?.Unregister(lamps);
            lamps = null;
            if (bike != null && bike.VehicleRenderer == this) bike.VehicleRenderer = null;
            base.Dispose();
        }
    }
}
