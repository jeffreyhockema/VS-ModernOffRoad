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
        VehicleEffects effects;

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

            wheelGround = new WheelGround(api.World);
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

            ConsumeEvents(pose);
            UpdateWheelsAndSteer(pose, dt);
            UpdateSuspension(pose, dt);
            UpdateAnimations(pose);
            UpdateSound(pose, dt);
            bike.Effects?.Update(pose, dt, Cfg);
            effects?.Update(pose, Math.Min(dt, 0.25f), Cfg);
        }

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
                if (impact > 0) OnLanded(pose, impact, mounted);
            }
        }

        void UpdateWheelsAndSteer(BikePose pose, float dt)
        {
            float speed = pose.Speed;
            // rear wheel: spins up with wheelspin and when revving in the air (cosmetic)
            float target = speed * (1f + 2.5f * pose.RearSlip);
            if (pose.Airborne && pose.Throttle > 0.5f) target = Math.Max(Math.Abs(speed), 22f) * (speed < 0 ? -1 : 1);
            rearWheelSpeed += (target - rearWheelSpeed) * Exp1(dt, 8f);
            float wr = Math.Max(0.1f, pose.WheelRadius);
            wheelAngleF = GameMath.Mod(wheelAngleF + speed * dt / wr, GameMath.TWOPI);
            wheelAngleR = GameMath.Mod(wheelAngleR + rearWheelSpeed * dt / wr, GameMath.TWOPI);
            steerVis += (pose.Steer - steerVis) * Exp1(dt, 12f);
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
            float r = pose.WheelRadius;
            // the axle moves with the body; the tyre touches one radius below it in the plane of the wheel (lean, no pitch)
            pose.BodyPoint(-arm, r + (float)susp.Rise[wheel], (wheel & 1) == 0 ? half : -half, out x, out y, out z);
            double rotY = pose.Yaw + GameMath.PIHALF, sinL = Math.Sin(pose.Lean);
            x -= r * sinL * Math.Sin(rotY);
            y -= r * Math.Cos(pose.Lean);
            z -= r * sinL * Math.Cos(rotY);
            grounded = (front ? pose.UnloadFront : pose.UnloadRear) < 0.5f;
        }

        // ================================================================== animations

        // The joints are driven by setting the frame of a permanently running animation of speed 0. Which ones exist is up to
        // the shape (the entity json does not have to list them). ClientSide: the server never heard of them, and without the
        // flag every animation packet for this entity would stop them.
        static readonly string[] JointCodes =
        {
            "wheelspinfront", "wheelspinrear", "steer", "suspfront", "susprear", "suspfl", "suspfr", "susprl", "susprr", "lights", "brake",
        };
        static readonly AnimationMetaData[] JointMeta = Array.ConvertAll(JointCodes, c => new AnimationMetaData
        {
            Code = c, Animation = c, AnimationSpeed = 0, Weight = 1, BlendMode = EnumAnimationBlendMode.Add, ClientSide = true,
        }.Init());
        const int SpinF = 0, SpinR = 1, Steer = 2, SuspF = 3, SuspR = 4, SuspFL = 5, SuspFR = 6, SuspRL = 7, SuspRR = 8, LensOn = 9, BrakeOn = 10;

        readonly RunningAnimation[] joints = new RunningAnimation[JointCodes.Length];
        IAnimator jointsOf;

        void UpdateAnimations(BikePose pose)
        {
            var am = entity.AnimManager;
            IAnimator animator = am?.Animator;
            if (animator == null) return;
            if (animator != jointsOf)
            {
                // new animator (shape loaded or reloaded): look the joints up once; null = the shape does not have it
                for (int i = 0; i < joints.Length; i++) joints[i] = animator.GetAnimationState(JointCodes[i]);
                jointsOf = animator;
            }
            SetFrame(am, SpinF, (float)(wheelAngleF / GameMath.TWOPI * 35.0));
            SetFrame(am, SpinR, (float)(wheelAngleR / GameMath.TWOPI * 35.0));
            SetFrame(am, Steer, 10f + steerVis * 10f);

            float tf = pose.TravelFront, tr = pose.TravelRear;
            double[] rise = susp.Rise;
            SetFrame(am, SuspF, SuspensionMath.Frame(0.5 * (rise[0] + rise[1]), tf));
            SetFrame(am, SuspR, SuspensionMath.Frame(0.5 * (rise[2] + rise[3]), tr));
            SetFrame(am, SuspFL, SuspensionMath.Frame(rise[0], tf));
            SetFrame(am, SuspFR, SuspensionMath.Frame(rise[1], tf));
            SetFrame(am, SuspRL, SuspensionMath.Frame(rise[2], tr));
            SetFrame(am, SuspRR, SuspensionMath.Frame(rise[3], tr));

            SetFrame(am, LensOn, lamps != null && lamps.Headlights ? 1 : 0);
            SetFrame(am, BrakeOn, lamps != null && lamps.Brake ? 1 : 0);
        }

        void SetFrame(IAnimationManager am, int joint, float frame)
        {
            RunningAnimation state = joints[joint];
            if (state == null) return;
            // Exactly the last frame is the last key frame (the blend towards the next key, which is frame 0 again, is 0
            // there); anything above it would already turn back.
            frame = GameMath.Clamp(frame, 0f, state.Animation.QuantityFrames - 1);
            if (!am.ActiveAnimationsByAnimCode.ContainsKey(JointCodes[joint]))
            {
                // the animator resets the frame when it picks the animation up later this frame: hand it the right one
                JointMeta[joint].StartFrameOnce = frame;
                am.StartAnimation(JointMeta[joint]);
            }
            state.CurrentFrame = frame;
            state.BlendedWeight = 1f;
            state.EasingFactor = 1f;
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

            BikePose pose = bike.Pose; // after the physics window: this frame's latch
            double dimY = entity.Pos.InternalY - entity.Pos.Y;

            // Reference point. When we sit on this bike the camera and our own model are on our seat, so draw the
            // bike relative to the render-time seat: bike and rider are then rigid by construction. Otherwise the
            // camera. Differences are taken in double before the cast (world coordinates can be ~500000).
            double rx, ry, rz;
            IMountableSeat mySeat = self.MountedOn;
            if (mySeat != null && mySeat.Entity == entity)
            {
                EntityPos sp = mySeat.SeatPosition;
                rx = sp.X; ry = sp.InternalY; rz = sp.Z;
            }
            else
            {
                Vec3d cam = self.CameraPos;
                rx = cam.X; ry = cam.Y; rz = cam.Z;
            }

            Mat4f.Identity(ModelMat);
            Mat4f.Translate(ModelMat, ModelMat, (float)(pose.X - rx), (float)(pose.BaseY + dimY - ry), (float)(pose.Z - rz));
            Mat4f.Mul(ModelMat, ModelMat, pose.Body.Values);
            float size = entity.Properties.Client.Size;
            ScaleVec[0] = ScaleVec[1] = ScaleVec[2] = size;
            Mat4f.Scale(ModelMat, ModelMat, ScaleVec);
            Mat4f.Translate(ModelMat, ModelMat, -0.5f, 0f, -0.5f);

            Vec3d cameraPos = self.CameraPos;
            OriginPos.Set((float)(pose.X - cameraPos.X), (float)(pose.BaseY + dimY - cameraPos.Y), (float)(pose.Z - cameraPos.Z));

            if (isShadowPass)
            {
                DoRender3DAfterOIT(dt, true);
            }
        }

        // ================================================================== sound

        void UpdateSound(BikePose pose, float dt)
        {
            bool occupied = bike.Rider != null;
            DirtBikeConfig cfg = Cfg;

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
                ListenerOnBoard = self?.MountedOn?.Entity == entity,
                Listener = self?.CameraPos,
            });
        }

        /// <summary>
        /// The engine skips BeforeRender for a frustum-culled / out-of-range bike, so the loops would keep playing at
        /// their last place after the rider got off. Called from the bike's client game tick while it is not rendered:
        /// stops the engine when nobody sits on it, otherwise keeps it at the bike's position.
        /// </summary>
        public void UpdateSoundCulled()
        {
            if (engine == null) return;
            EntityPos p = entity.Pos;
            if (bike?.Rider == null)
            {
                wasOccupied = false;
                StopEngineSound(p.X, p.Y, p.Z);
                return;
            }
            engine.SetPosition(p.X, p.Y, p.Z);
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
            lights?.Unregister(lamps);
            lamps = null;
            if (bike != null && bike.VehicleRenderer == this) bike.VehicleRenderer = null;
            base.Dispose();
        }
    }
}
