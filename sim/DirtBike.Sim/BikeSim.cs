using System;

namespace DirtBike.Sim
{
    /// <summary>
    /// Dirt bike ride model (design section 4, v2.1 sections 2 and 4b). Pure C#, no engine types; sees the world only
    /// through ITerrain.
    ///
    /// HOW TO DRIVE THIS FROM A HOST
    /// -----------------------------
    ///   var sim = new BikeSim(terrain, tuning);          // one per bike; tuning filled from DirtBikeConfig
    ///   sim.Reset(x, y, z, yaw);                         // y = height of the wheel line (entity Pos.Y)
    ///   sim.SetVelocity(vx, vy, vz);                     // optional, e.g. when taking over a moving bike
    ///   every fixed physics tick (normally 1/60 s):
    ///       obstacle hooks (optional, host decides what the bike is pushing through, set EVERY tick):
    ///         sim.ObstacleResistance = b/s² of deceleration (0 = none);
    ///         sim.ObstacleSpeedCap   = soft speed cap in b/s (float.PositiveInfinity = none);
    ///         sim.ObstacleWobble     = 0..1 steering / chassis disturbance;
    ///         sim.ObstacleHit(strength) once per break / branch strike (b/s of speed taken out, plus a jolt);
    ///         all are smoothed inside the sim (SimTuning.ObstacleSmoothing) and deterministic.
    ///         sim.InFoliage = ... still works (exponential FoliageDrag) until the host switches to the hooks.
    ///       sim.Tick(dt, input);                         // input = default(BikeInput) when nobody rides
    ///       publish sim.Cur.X/Y/Z/Yaw to the entity; consume sim.Events then sim.ClearEvents()
    ///   rendering: BikeState.Lerp(sim.Prev, sim.Cur, alpha), alpha = time since the last tick / tick length: the
    ///   (Prev, Cur) pair of the last two ticks, as the mod's BikeRenderClock does. (Prev2 is kept for hosts that
    ///   render one more tick behind.)
    ///   a riderless bike that has come to rest reports AtRest; the host may stop ticking it until something
    ///   changes (Tick itself is also cheap then: it only re-checks the ground twice a second).
    ///   water: Cur.InDeepWater = chassis submerged beyond ShallowDepth (dismount the rider); Cur.WaterDepth, Cur.Skimming,
    ///   Events.Splash / SplashStrength on entry. Cur.EngineLoad 0..1 drives the engine sound (0 when drowned).
    ///   Never call Tick with dt <= 0; dt is clamped to 0.1 s and substepped internally (<= 1/120 s, <= 0.25 block).
    ///   Position is kept internally as integer block origin + local offset, so results do not depend on where
    ///   in the world the bike is. After a teleport call Reset.
    ///
    /// MODEL IN ONE PARAGRAPH
    ///   Rigid chassis with heave (y) and pitch on two spring/damper wheels (progressive bump stop, inelastic hard
    ///   stop whose normal impulse also brakes the bike) that ride on Surface's ground G, evaluated along the travel
    ///   line. G removes block quantisation (speed-scaled big wheel, up to QuantisationHeight deep) but keeps hill
    ///   geometry (ramp feet with GeometryRadius, so the shocks load with v²; crests rounded to ConvexFollowFactor x g, so
    ///   they unload; sharp lips launch, the rider soaks LipSoak of it unless preloading). The state is the world
    ///   velocity; on the ground a power-limited engine (force <= power / speed), brake, rolling resistance, material
    ///   and ford drag act along the surface, limited by traction (wheelspin / lockup); slope gravity comes from the
    ///   wheel loads on the local ground gradient, and a capped tyre side force pulls the velocity onto the heading
    ///   (drift with a slip-angle cap). Brief skips keep the ground model; real air is ballistic with air control, air
    ///   throttle and a pitch assist towards the landing slope; ground adhesion pulls an unintentionally lifted wheel
    ///   back. Walls only remove the velocity component into them. Water: the bed is the floor (fording), planing above
    ///   SkimMinSpeed, buoyancy and drag when submerged. The rider / camera line (SeatY) follows the chassis line WITH
    ///   its suspension motion through a fast motion-limited controller (acceleration <= SeatMaxAccel, so never more
    ///   than 2 b/s of velocity change per 60 Hz tick); seat pitch and lean are exact critically damped followers. A
    ///   riderless bike with no motion for RestTime is frozen (AtRest).
    ///
    /// ORDER INSIDE A SUBSTEP: ground at the current pose -> suspension forces -> heave/pitch (semi-implicit) ->
    ///   bottom-out projection -> ceiling -> water -> horizontal dynamics + obstacle hooks + collision move ->
    ///   ground/air transitions -> followers. The ground evaluated at the end of a tick is published (wheel heights)
    ///   and reused by the first substep of the next tick.
    /// </summary>
    public sealed class BikeSim
    {
        public readonly SimTuning Tuning;
        public readonly Surface Surface;

        /// <summary>Snapshots after the last three ticks (Cur newest). Render Lerp(Prev, Cur, alpha).</summary>
        public BikeState Prev2, Prev, Cur;
        /// <summary>Latched one-shot events; clear with ClearEvents after consuming.</summary>
        public BikeEvents Events;
        /// <summary>Set by the host: the bike is plowing through leaves (speed decays with FoliageDrag).</summary>
        public bool InFoliage;

        /// <summary>Set by the host: the land ahead ends soon (it is still loading), so the engine pushes no faster than this (blocks/s). +inf = no end near.</summary>
        public float RoadCap = float.PositiveInfinity;

        // ---- obstacle hooks (round 3, design 2): the host classifies what the bike is pushing through and sets these
        //      every tick; the sim smooths them (time constant ObstacleSmoothing) and applies them deterministically.
        /// <summary>Deceleration (b/s²) while pushing through (bushes, branches). 0 = none.</summary>
        public float ObstacleResistance;
        /// <summary>Soft speed cap (b/s): above it the bike is slowed by ObstacleCapRate x the excess. +inf = none.</summary>
        public float ObstacleSpeedCap = float.PositiveInfinity;
        /// <summary>0..1: deterministic steering / yaw disturbance and chassis jolts (a function of distance travelled).</summary>
        public float ObstacleWobble;
        /// <summary>One-off strike (a branch, a break): strength in b/s of speed taken out over ~0.1 s plus a pitch /
        /// heave jolt in proportion. Latched until applied in the next tick; reported back as Events.ObstacleJolt.</summary>
        public void ObstacleHit(float strength) { if (strength > pendingHit) pendingHit = strength; }
        /// <summary>Riderless bike has come to a complete stop; all velocities are exactly zero.</summary>
        public bool AtRest => atRest;

        // ---- diagnostics
        public int LastSubsteps;
        /// <summary>Big-wheel ground heights (incl. sink) under the wheels at the last substep.</summary>
        public double GroundFront => pubG[0];
        public double GroundRear => pubG[1];
        /// <summary>Diagnostics: rider line target and the upward acceleration the ground ahead demanded (last substep).</summary>
        public double DebugSeatTarget, DebugSeatNeed;
        /// <summary>Step height in force (blocks): grows with speed for momentum climbing.</summary>
        public double StepHeightNow => stepEff;

        // ================================================================== state
        double lx, lz, y;          // local position (origin in Surface), y world
        double vx, vz, vy;         // world velocity
        double vs, vw;             // ground frame: along-surface speed, lateral horizontal speed
        double yaw, pitch, pitchRate, lean, leanRate;
        double seatY, seatS, seatV, seatA, seatPitch, seatPitchRate, seatFloorPrev, seatTargetV, seatFloorV;
        bool haveSeatRef;

        float steer, throttle, jumpCharge;
        bool groundMode, launched, prevJump, atRest, unloadedAhead, boosting, braking, onWater;
        double airTime, noContact, sinceJump = 10, coyote, climbRate, restTimer, restCheck, lipComp;
        double tanSlope, chord, supportSlope, crossSlope, rearSlip, slipAngle, yawRateCmd;
        // four wheels: how fast it turns (rad/s, left positive) and where the front wheels point
        double yawRate, wheelAngle;
        // a bike that ran against something stays jammed until it is a block away from there: until then its rider heaves it round
        bool jammed;
        double wedged;
        double jamX, jamZ;
        bool Heaved => jammed && Leans && Math.Abs(vs) < 3 && (wantDrive || wantBack);
        // the trailer on the ball: its angle, the one the driver is after while backing up, and how far the hands are on that (0..1)
        double fold, foldAim, backing;
        bool wantBack, wantDrive, foldingUp;
        readonly double[] g = new double[2], gPrev = new double[2], gRest = new double[2], force = new double[2], comp = new double[2];
        readonly SurfaceProps[] props = new SurfaceProps[2];
        readonly float[] water = new float[2];
        readonly double[] wheelDepth = new double[2];
        // water (round 3): skimming across deep water at speed, submerged depth of the chassis, latched splash
        bool skimming, inDeepWater, wasInWater, firstWaterCheck;
        double liquidAtBike = double.NaN, waterDepthAtBike, submerged;

        double lastDrive, lastLoad, surfSpeed, engineLoad, engineLoadTarget;
        // momentum climbing (0.302): step height in force, follows the speed (fast up, slow down)
        double stepEff;
        double obsRes, obsCapW, obsCap = 1e9, obsWobble, obsDist, hitLeft;
        float pendingHit;

        public BikeSim(ITerrain terrain, SimTuning tuning)
        {
            Tuning = tuning ?? new SimTuning();
            Surface = new Surface(terrain, Tuning);
        }

        double Omega => 2 * Math.PI * Tuning.SuspensionFrequency;
        double Sag => Tuning.Gravity / (Omega * Omega);
        double Wheelbase => Tuning.WheelFront - Tuning.WheelRear;
        /// <summary>Static load share of wheel i (0 front, 1 rear): level at rest with equal sag.</summary>
        double Share(int i) => i == 0 ? -Tuning.WheelRear / Wheelbase : Tuning.WheelFront / Wheelbase;
        double Arm(int i) => i == 0 ? Tuning.WheelFront : Tuning.WheelRear;
        double Inertia => Share(0) * Tuning.WheelFront * Tuning.WheelFront + Share(1) * Tuning.WheelRear * Tuning.WheelRear;

        // ================================================================== host API

        /// <summary>
        /// Places the bike (world coordinates, y = wheel line) at rest, on the ground if there is ground near.
        /// snapToGround = false keeps y exactly and starts airborne: for taking over a bike that is in the air
        /// (a host hand-over mid-jump must not teleport it onto the ground up to 2 blocks below).
        /// </summary>
        public void Reset(double x, double yWorld, double z, float yawRad, bool snapToGround = true)
        {
            int ox = (int)Math.Floor(x), oz = (int)Math.Floor(z);
            Surface.OriginX = ox; Surface.OriginZ = oz;
            lx = x - ox; lz = z - oz; y = yWorld;
            Surface.GridAnchorX = lx; Surface.GridAnchorZ = lz;
            vx = vz = vy = vs = vw = 0;
            yaw = BikeState.WrapPi(yawRad); if (yaw < 0) yaw += 2 * Math.PI;
            pitch = pitchRate = lean = leanRate = 0;
            steer = throttle = jumpCharge = 0;
            launched = prevJump = atRest = unloadedAhead = boosting = braking = onWater = false;
            skimming = inDeepWater = wasInWater = false; firstWaterCheck = true; liquidAtBike = double.NaN; waterDepthAtBike = submerged = 0;
            airTime = 0; noContact = 0; sinceJump = 10; coyote = 0; climbRate = 0; restTimer = 0; restCheck = 0; lipComp = 0;
            tanSlope = chord = supportSlope = crossSlope = rearSlip = slipAngle = yawRateCmd = yawRate = wheelAngle = wedged = 0; jammed = false;
            lastDrive = 0; lastLoad = 1; engineLoad = engineLoadTarget = 0;
            stepEff = Tuning.StepHeight; Surface.StepHeight = stepEff;
            obsRes = obsCapW = obsWobble = obsDist = hitLeft = 0; obsCap = 1e9; pendingHit = 0;
            Events = default;

            Surface.BeginTick();
            EvaluateGround(0);
            for (int i = 0; i < 2; i++) props[i] = targetProps[i];
            double gc = 0.5 * (g[0] + g[1]);
            if (snapToGround && gc > y - 2 && gc < y + Tuning.StepHeight)
            {
                y = gc;
                pitch = Math.Atan(tanSlope);
                EvaluateGround(0);
                y = Share(0) * (g[0] - Arm(0) * Math.Sin(pitch)) + Share(1) * (g[1] - Arm(1) * Math.Sin(pitch));
                supportSlope = Math.Max(-1.5, Math.Min(1.5, chord));
                groundMode = true;
            }
            else groundMode = false;
            for (int i = 0; i < 2; i++) gPrev[i] = g[i];
            for (int i = 0; i < 2; i++) comp[i] = g[i] - (y + Arm(i) * Math.Sin(pitch));
            seatY = seatS = y; seatV = seatA = 0; haveSeatRef = false; haveGLim = false; seatTargetV = seatFloorV = 0; seatPitch = pitch; seatPitchRate = 0;
            Publish();
            Prev2 = Prev = Cur;
        }

        /// <summary>Sets the world velocity (e.g. taking over a moving bike, scripted tests).</summary>
        public void SetVelocity(double wx, double wy, double wz)
        {
            vx = wx; vy = wy; vz = wz;
            surfSpeed = Math.Sqrt(wx * wx + wz * wz);
            rawValid = false;
            UpdateDerived();
            atRest = false; restTimer = 0;
            Publish();
        }

        /// <summary>The angle to the trailer that hangs on the ball (see <see cref="BikeState.Fold"/>; the tuning says whether there is one).</summary>
        public void SetFold(double angle)
        {
            angle = BikeState.WrapPi(angle);
            fold = foldAim = double.IsNaN(angle) ? 0 : Math.Max(-MaxFold, Math.Min(MaxFold, angle));
            Cur.Fold = Tuning.TowLength > 0 ? (float)fold : float.NaN;
        }

        /// <summary>Wakes a resting bike (something changed around it).</summary>
        public void Wake() { atRest = false; restTimer = 0; }

        public void ClearEvents() => Events = default;

        // ================================================================== tick

        public void Tick(float dt, in BikeInput input)
        {
            if (!(dt > 0)) return;
            if (dt > 0.1f) dt = 0.1f;
            SimTuning t = Tuning;
            Surface.BeginTick();

            if (atRest)
            {
                if (input.Any) atRest = false;
                else
                {
                    restCheck += dt;
                    if (restCheck >= 0.5)
                    {
                        restCheck = 0;
                        // the re-check must not clobber the filter state: the first substep after waking limits the rise
                        // of a changed ground (a block placed under the parked bike) like any other
                        double g0 = g[0], g1 = g[1], gl0 = gLim[0], gl1 = gLim[1], ch = chord, ts0 = tanSlope, cs0 = crossSlope;
                        bool hg = haveGLim;
                        EvaluateGround(0);
                        bool moved = Math.Abs(g[0] - gRest[0]) > 0.02 || Math.Abs(g[1] - gRest[1]) > 0.02;
                        g[0] = g0; g[1] = g1; gLim[0] = gl0; gLim[1] = gl1; chord = ch; tanSlope = ts0; crossSlope = cs0; haveGLim = hg;
                        if (moved) { atRest = false; restTimer = 0; }
                    }
                    if (atRest) { LastSubsteps = 0; Rotate(); return; }
                }
            }

            // ---- smoothed inputs (exact exponentials: frame-rate independent)
            float steerTarget = (input.Left ? 1f : 0f) - (input.Right ? 1f : 0f);
            steer += (steerTarget - steer) * (float)(1 - Math.Exp(-dt * t.SteerResponsiveness));
            throttle += ((input.Forward ? 1f : 0f) - throttle) * (float)(1 - Math.Exp(-dt * 6));
            boosting = input.Sprint && input.Forward;
            braking = input.Backward != input.Forward && (input.Backward ? Cur.Speed > 0.3f : Cur.Speed < -0.3f);

            // ---- jump: hold to preload, release to launch (tap = small hop)
            bool released = prevJump && !input.Jump;
            prevJump = input.Jump;
            if (input.Jump) jumpCharge = Math.Min(1f, jumpCharge + dt / Math.Max(0.05f, t.JumpChargeTime));
            if (released)
            {
                if (groundMode || coyote > 0) Jump();
                jumpCharge = 0;
            }
            if (!input.Jump && !released) jumpCharge = Math.Max(0, jumpCharge - dt * 4);

            LookAhead();

            // ---- substeps
            double hs = Math.Sqrt(vx * vx + vz * vz);
            double vmax = Math.Max(Math.Max(hs, Math.Abs(vs)), Math.Abs(vy));
            int n = (int)Math.Ceiling(Math.Max(dt / t.MaxSubstepDt, vmax * dt / t.MaxSubstepTravel) - 1e-9);
            if (n < 1) n = 1; if (n > t.MaxSubsteps) n = t.MaxSubsteps;
            double h = dt / (double)n;
            for (int i = 0; i < n; i++) Substep(h, input);
            LastSubsteps = n;
            if (coyote > 0) coyote -= dt;

            // ---- coming to rest (only without input): velocities exactly zero, then frozen
            bool still = !input.Any && groundMode && (force[0] > 0 || force[1] > 0)
                && Math.Abs(vs) < t.RestSpeed && Math.Abs(vw) < t.RestSpeed && Math.Abs(vy) < t.RestSpeed
                && Math.Abs(pitchRate) < t.RestSpeed && Math.Abs(seatV) < t.RestSpeed && Math.Abs(leanRate) < t.RestSpeed;
            restTimer = still ? restTimer + dt : 0;
            if (restTimer >= t.RestTime)
            {
                atRest = true; restCheck = 0;
                vx = vz = vy = vs = vw = 0; pitchRate = leanRate = seatV = seatA = seatPitchRate = 0; seatTargetV = seatFloorV = 0;
                gRest[0] = g[0]; gRest[1] = g[1];
                lastDrive = 0; rearSlip = 0; slipAngle = 0; yawRate = 0;
            }

            // ground at the final pose: published (wheel heights) and reused by the first substep of the next tick
            EvalRaw();

            // ---- keep the local offset small (exact integer shift)
            if (Math.Abs(lx) > 32 || Math.Abs(lz) > 32)
            {
                int sx = (int)Math.Floor(lx), sz = (int)Math.Floor(lz);
                Surface.ShiftOrigin(sx, sz);
                lx -= sx; lz -= sz;
            }
            Rotate();
        }

        void Rotate()
        {
            Prev2 = Prev; Prev = Cur;
            Publish();
        }

        void Jump()
        {
            SimTuning t = Tuning;

            double v = t.JumpMinVelocity + (t.JumpMaxVelocity - t.JumpMinVelocity) * jumpCharge;
            // on top of the vertical speed the ground gives the bike (up a ramp: the ramp's), so a preloaded release
            // at the lip pops higher than one mid-ramp (the launch cap MaxRampLaunchVelocity still applies)
            // (0.302) with the lip no longer soaked, a full preload on top of a fast ramp face would send the bike
            // 10+ blocks up: the pop counts for less the faster the face already throws the bike up
            double rise = Math.Max(0, Math.Min(vy, climbRate + 2));
            v *= 1 - 0.5 * Smoothstep(rise / 12);
            vy = v + rise;
            groundMode = false; launched = true; sinceJump = 0; airTime = 0; coyote = 0; climbRate = 0;
            Events.Jumped = true;
        }

        /// <summary>Terrain that has not loaded yet: notice it a stopping distance ahead (as 1.x).</summary>
        void LookAhead()
        {
            unloadedAhead = false;
            double sp = groundMode ? vs : (vx * Math.Sin(yaw) + vz * Math.Cos(yaw));
            if (Math.Abs(sp) <= 4) return;
            double sgn = sp < 0 ? -1 : 1, dist = 4 + sp * sp / (2 * Tuning.UnloadedBrake);
            double hx = Math.Sin(yaw) * sgn, hz = Math.Cos(yaw) * sgn;
            unloadedAhead = !Surface.Column(lx + hx * dist, lz + hz * dist, y + 0.5).Loaded
                         || !Surface.Column(lx + hx * dist * 0.5, lz + hz * dist * 0.5, y + 0.5).Loaded;
        }

        // ================================================================== ground evaluation

        readonly SurfaceProps[] targetProps = new SurfaceProps[2];

        // raw big-wheel ground at a pose (before sink), shared between the end-of-tick publish and the next substep
        double rawF, rawR, rawOffF, rawOffR, rawLookF, rawLookR, rawSeatNeed, rawLineSpeed;
        bool rawValid;

        /// <summary>Big-wheel ground, gradients and target materials at the current pose (no filters touched).</summary>
        void EvalRaw()
        {
            SimTuning t = Tuning;
            double hx = Math.Sin(yaw), hz = Math.Cos(yaw);
            double hs = surfSpeed;
            double cosP = Math.Cos(pitch);
            // The big wheel rolls along the direction of travel (not the heading: in a 25 deg drift the wheels meet
            // a terrace edge from the side). Blended towards the heading at walking pace so the line never flips.
            double vxs = vx, vzs = vz;
            if (vxs * hx + vzs * hz < 0) { vxs = -vxs; vzs = -vzs; }
            double dx = vxs + hx, dz = vzs + hz, dl = Math.Sqrt(dx * dx + dz * dz);
            dx /= dl; dz /= dl;
            double along = hx * dx + hz * dz;
            rawOffF = Arm(0) * cosP * along; rawOffR = Arm(1) * cosP * along;
            // rider anticipation: the seat target is read this far ahead along the travel line (cancels the lag of
            // its critically damped follower on slopes: 2/w is that lag)
            double look = (vx * dx + vz * dz) * t.SeatLookahead;
            look = Math.Max(-8, Math.Min(8, look));
            Surface.Lookahead = look;
            double fwdSpeed = vx * dx + vz * dz;
            rawLineSpeed = fwdSpeed;
            // fixed by speed (the ground shape must never depend on the rider line state)
            Surface.AheadSpan = Math.Min(30, Math.Max(0, fwdSpeed) * 0.1); // 0.1 s of travel: covers a coarse (1/20) tick; the rider line reads within this profile
            Surface.ChainHalfLength = Surface.Reach(hs) + 2.5 + Math.Max(Math.Abs(look), Surface.AheadSpan);
            Surface.Skim = skimming;
            Surface.SetReference(lx, lz, y, dx, dz);
            rawDx = dx; rawDz = dz;
            double blend = 1 - hs / Math.Max(0.1, t.ExactBlendSpeed);
            double wExact = blend <= 0 ? 0 : blend * blend * (3 - 2 * blend);
            Surface.Wheels(lx, lz, dx, dz, hs, wExact, rawOffF, rawOffR, out rawF, out rawR, out gSlope[0], out gSlope[1]);
            rawLookF = Surface.LookA; rawLookR = Surface.LookB;
            // what the rider line needs to clear the ground ahead (valley floors, climbs) with its bounded acceleration
            double sinkNow = 0.5 * (props[0].Sink + props[1].Sink) * Planing;
            // horizon: at least the time the line needs to brake its current descent with half its acceleration
            double horizon = Math.Min(0.8, Math.Max(t.SeatHorizon, seatV < 0 ? -seatV / (0.5 * Math.Max(1, t.SeatMaxAccel)) + 0.1 : 0));
            rawSeatNeed = Surface.RequiredUpAccel(0, seatS, seatV, fwdSpeed, horizon, sinkNow + t.SeatFloorMargin);
            if (along < 0.9999 && t.DriftCorrection)
            {
                // the wheels sit beside the travel line in a drift: carry the smooth surface's lateral change over
                // and keep the never-sink-into-blocks guard at the true wheel position
                for (int i = 0; i < 2; i++)
                {
                    double a = Arm(i) * cosP, off = i == 0 ? rawOffF : rawOffR;
                    double tx = lx + hx * a, tz = lz + hz * a;
                    double corr = Surface.H(tx, tz) - Surface.H(lx + dx * off, lz + dz * off);
                    double gi = (i == 0 ? rawF : rawR) + corr;
                    gi = Math.Max(gi, Surface.Guard(tx, tz, dx, dz, t.SurfaceTolerance + 0.04));
                    if (i == 0) rawF = gi; else rawR = gi;
                }
            }
            for (int i = 0; i < 2; i++)
            {
                double a = Arm(i) * cosP;
                targetProps[i] = Surface.Props(lx + hx * a, lz + hz * a, out water[i], out wheelDepth[i]);
            }
            Surface.H(lx, lz, out double gx, out double gz);
            crossSlope = Math.Atan(gx * hz - gz * hx);
            rawValid = true;
        }

        double Planing => 1 - Tuning.SinkPlaning * Math.Min(1, surfSpeed / Math.Max(1, Tuning.MaxSpeed));

        /// <summary>Evaluates G (incl. sink) under both wheels at the current pose. h = substep (0 = no filtering).</summary>
        void EvaluateGround(double h)
        {
            SimTuning t = Tuning;
            double hsNow = Math.Sqrt(vx * vx + vz * vz);
            // the surface shape depends on a low-passed speed: braking hard must not reshape the ground under the
            // wheels within a few ticks (that loop - slower, higher exact blend, harder hit, slower - catapults)
            if (h > 0) surfSpeed += (hsNow - surfSpeed) * (1 - Math.Exp(-h / Math.Max(1e-3, t.SurfaceSpeedTime)));
            else surfSpeed = hsNow;
            if (!rawValid || h <= 0) EvalRaw();
            rawValid = false;
            double offF = rawOffF, offR = rawOffR;
            double k = h > 0 ? 1 - Math.Exp(-h / Math.Max(1e-3, t.SurfaceBlendTime)) : 1;
            for (int i = 0; i < 2; i++)
                if (h > 0) props[i] = BlendProps(props[i], targetProps[i], (float)k);
            double planing = Planing;
            g[0] = rawF - props[0].Sink * planing;
            g[1] = rawR - props[1].Sink * planing;
            // G continuous in time (round 2). G is a function of the wheel position along the travel line, but its
            // classification is not: a slope seen as a wall from one heading is a climbable staircase from the next,
            // a ledge is re-classified as the bike rises next to it. The big-wheel envelope then jumped by up to 3.5
            // blocks between ticks, the bottom-out projection moved the chassis with it, and no bounded rider line can
            // follow a teleport. So the part of G ABOVE the terrain may rise at most GroundRiseRate b/s faster than
            // its own slope predicts; the never-sink guard under the wheel (true top - 0.3) is never limited.
            for (int i = 0; i < 2; i++)
            {
                if (h > 0 && haveGLim)
                {
                    double off = i == 0 ? offF : offR;
                    double cap = RiseCap(i, h);
                    if (g[i] > cap)
                    {
                        double sink = props[i].Sink * planing;
                        double floorG = Surface.Guard(lx + rawDx * off, lz + rawDz * off, rawDx, rawDz, 0.3) - sink;
                        double v = Math.Min(g[i], Math.Max(cap, floorG));
                        if (i == 0) rawLookF -= g[i] - v; else rawLookR -= g[i] - v;
                        g[i] = v;
                    }
                }
                gLim[i] = g[i];
            }
            haveGLim = true;
            if (h > 0) lastSubH = h;
            double ts = (g[0] - g[1]) / Math.Max(0.2, offF - offR);
            chord = ts;
            // the reference line follows the ground while it is near, else relaxes to level
            double clearance = Math.Min(y + Arm(0) * Math.Sin(pitch) - g[0], y + Arm(1) * Math.Sin(pitch) - g[1]);
            if (clearance < 2) tanSlope = Math.Max(-1.5, Math.Min(1.5, ts));
            else if (h > 0) tanSlope *= Math.Exp(-h / TanSlopeRelaxTau); // was 0.9 per substep (~0.73 per 60 Hz tick): now substep independent
        }

        /// <summary>Time constant (s) of the airborne reference-slope relaxation; 0.9 per substep at ~3 substeps per 60 Hz tick.</summary>
        const double TanSlopeRelaxTau = 0.05;

        /// <summary>The highest G the rise limiter admits for wheel i after h seconds (shared by EvaluateGround and Publish).</summary>
        double RiseCap(int i, double h) => gLim[i] + (gSlope[i] * rawLineSpeed + Tuning.GroundRiseRate) * h;

        static SurfaceProps BlendProps(SurfaceProps a, SurfaceProps b, float k)
        {
            a.Grip += (b.Grip - a.Grip) * k;
            a.Drag += (b.Drag - a.Drag) * k;
            a.Sink += (b.Sink - a.Sink) * k;
            a.Roughness += (b.Roughness - a.Roughness) * k;
            a.Kind = b.Kind;
            return a;
        }

        // ================================================================== substep

        void Substep(double h, in BikeInput input)
        {
            SimTuning t = Tuning;
            double grav = t.Gravity;

            UpdateStepHeight(h);

            // ---------------------------------------------------------- ground under the wheels (state at the start of the substep)
            EvaluateGround(h);
            double[] gd = gDot;
            // Ground vertical velocity under each wheel: the CONTINUOUS one, local slope of G along the travel line
            // times the speed along it (not a finite difference of G). Whatever makes G jump between substeps
            // (a column reclassified, the low-speed blend, the line turning) is then resolved by the bottom-out
            // projection as a position correction only and can never inject vertical velocity: round 1 turned a
            // 1.3-block jump of G into vy = 47 b/s (catapult) through the finite difference and the impulse.
            double gdMax = t.MaxGroundSlope * (Math.Sqrt(vx * vx + vz * vz) + 1);
            for (int i = 0; i < 2; i++)
            {
                double v = gSlope[i] * rawLineSpeed;
                gd[i] = v > gdMax ? gdMax : v < -gdMax ? -gdMax : v;
            }

            // ---------------------------------------------------------- suspension forces (per unit mass)
            double w = Omega, sag = Sag, sinP = Math.Sin(pitch), cosP = Math.Cos(pitch);
            double inertia = Inertia;
            // buoyancy of the submerged body (from the last substep's water state) takes part of the weight
            double fy = -grav * (1 - t.WaterBuoyancy * submerged) * AirGravityScale(), torque = 0;
            bool anyContact = false;
            bool adhesionAllowed = !launched && sinceJump > 0.3;
            double adhesion = AdhesionNow();
            for (int i = 0; i < 2; i++)
            {
                double a = Arm(i), m = Share(i);
                double c = g[i] - (y + a * sinP);
                double cDot = gd[i] - (vy + a * cosP * pitchRate);
                double x = c + sag;
                comp[i] = c;
                double f = 0;
                if (x > 0)
                {
                    double zeta = cDot > 0 ? t.DampingBump : t.DampingRebound;
                    // progressive bump stop over the last part of the travel (like a hydraulic bottoming cone).
                    // The deflection saturates at full travel: anything beyond it is the inelastic hard stop's job
                    // (bottom-out projection below). Unbounded, a jump of G of a block or two between ticks (a
                    // column re-classified from wall to step as the bike rises next to it) made the quadratic term
                    // ~200x the bike's weight and catapulted it (seen at 75 b/s on generated terrain).
                    double xs = Math.Min(x, t.SuspensionTravel);
                    double xb = t.BumpStopStart * t.SuspensionTravel, spring = xs;
                    if (xs > xb) { double q = (xs - xb) / Math.Max(1e-3, t.SuspensionTravel - xb); spring += t.BumpStopGain * t.SuspensionTravel * q * q; }
                    f = m * (w * w * spring + 2 * zeta * w * cDot);
                    if (f < 0) f = 0;
                    anyContact = true;
                }
                else if (adhesionAllowed && adhesion > 1)
                {
                    double cl = -x;
                    if (cl < t.AdhesionHeight)
                    {
                        // full strength over the lower half of the band, smooth fade over the upper half
                        double e = (cl - 0.5 * t.AdhesionHeight) / (0.5 * t.AdhesionHeight);
                        double fade = e <= 0 ? 1 : 1 - e * e * (3 - 2 * e);
                        // only while the wheel is moving away from the ground: catch the escape speed, never slam
                        // the bike down onto the next rise (it already comes back under plain gravity)
                        double away = (vy + a * cosP * pitchRate) - gd[i];
                        double catchF = Math.Max(0, Math.Min(1, 0.5 + away));
                        // (0.302) only small skips are caught: a bike thrown upwards by the terrain (a ramp face, a lip,
                        // a crest taken fast) flies. Fades out between AdhesionMaxRise / 3 and AdhesionMaxRise of upward speed.
                        catchF *= 1 - Smoothstep((vy - t.AdhesionMaxRise / 3) / (t.AdhesionMaxRise * 2 / 3));
                        f = -(adhesion - 1) * grav * m * Math.Min(1, cl / 0.02) * fade * catchF;
                    }
                }
                force[i] = f > 0 ? f : 0;
                fy += f;
                torque += a * cosP * f;
            }
            if (groundMode && jumpCharge > 0) fy -= t.JumpPreload * grav * jumpCharge;
            lastLoad = (force[0] + force[1]) / grav;

            // support slope: what the loaded wheels stand on (chord with both down, the loaded wheel's local
            // gradient with one, unchanged with none); smoothed over a few substeps
            {
                bool cf = force[0] > 0, cr = force[1] > 0;
                double target = cf && cr ? chord : cf ? gSlope[0] : cr ? gSlope[1] : supportSlope;
                target = Math.Max(-1.5, Math.Min(1.5, target));
                supportSlope += (target - supportSlope) * (1 - Math.Exp(-h / 0.03));
            }

            // drive / brake reaction (squat, dive, wheelie with assist)
            if (groundMode && anyContact)
            {
                double tq = t.CgHeight * lastDrive;
                if (tq > 0)
                {
                    double rel = pitch - Math.Atan(tanSlope), max = t.WheelieMaxDegrees * Math.PI / 180;
                    double e = (rel - 0.55 * max) / (0.45 * max);
                    double fade = e <= 0 ? 1 : e >= 1 ? 0 : 1 - e * e * (3 - 2 * e);
                    tq *= fade;
                    if (rel > max) tq -= 40 * Math.Min(0.3, rel - max) + 4 * pitchRate; // bounded: the ground line flips at a crest
                }
                torque += tq;
            }
            double pitchAcc = torque / inertia;
            if (anyContact && (force[0] > 0) != (force[1] > 0))
            {
                // one wheel down (over a crest, off a ledge, landing nose first): ease towards the ground line so the
                // bike never tips over the other way. A drive-induced wheelie keeps only the damping.
                double target = Math.Atan(Math.Max(-1, Math.Min(1, chord)));
                double wa = t.AirPitchResponse;
                bool wheelie = force[1] > 0 && pitch > target && lastDrive > 0;
                pitchAcc += (wheelie ? 0 : wa * wa * (target - pitch)) - 2 * wa * pitchRate;
            }
            if (!anyContact)
            {
                // airborne: ease towards the landing slope (near ground) / trajectory (far up); W/S tilt
                // the higher wheel's clearance decides: the chord is only a landing slope when both wheels are
                // over the landing surface (not when one of them hangs over a cliff edge)
                double clearHi = -Math.Min(comp[0], comp[1]) - sag;
                double wg = Math.Max(0, Math.Min(1, 1 - (clearHi - 0.5) / 1.5));
                // half the flight path angle, faded out without forward speed (a bike dropping straight down stays level)
                double hsAir = Math.Sqrt(vx * vx + vz * vz);
                double traj = 0.5 * Math.Atan2(vy, Math.Max(1, hsAir)) * Math.Min(1, hsAir / 10);
                double target = wg * Math.Atan(Math.Max(-1, Math.Min(1, chord))) + (1 - wg) * traj;
                if (input.Forward) target -= t.AirPitchAuthority;
                if (input.Backward) target += t.AirPitchAuthority;
                double wa = t.AirPitchResponse;
                pitchAcc += wa * wa * (target - pitch) - 2 * wa * pitchRate;
            }

            // ---------------------------------------------------------- integrate heave and pitch (semi-implicit)
            vy += fy * h;
            if (vy < -t.MaxFallSpeed) vy = -t.MaxFallSpeed;
            if (!anyContact && vy > t.MaxRampLaunchVelocity && sinceJump > 0.05)
                vy = Math.Max(t.MaxRampLaunchVelocity, vy - t.LaunchCapRate * h);
            pitchRate += pitchAcc * h;
            y += vy * h;
            pitch += pitchRate * h;
            double lim = t.PitchLimitDegrees * Math.PI / 180;
            if (pitch > lim) { pitch = lim; if (pitchRate > 0) pitchRate = 0; }
            if (pitch < -lim) { pitch = -lim; if (pitchRate < 0) pitchRate = 0; }

            // ---------------------------------------------------------- bottom-out: hard inelastic stop
            double cmax = t.SuspensionTravel - sag;
            double stopDu = 0;
            for (int pass = 0; pass < 2; pass++)
            {
                for (int i = 0; i < 2; i++)
                {
                    double a = Arm(i) * Math.Cos(pitch);
                    double c = g[i] - (y + Arm(i) * Math.Sin(pitch));
                    if (c <= cmax) continue;
                    double invM = 1 + a * a / inertia;
                    double ex = (c - cmax) / invM;
                    y += ex; pitch += a / inertia * ex;
                    double rel = gd[i] - (vy + a * pitchRate);
                    if (rel > 0)
                    {
                        double j = rel / invM;
                        vy += j; pitchRate += a / inertia * j;
                        // the stop pushes along the ground normal: its horizontal part (j times the local gradient)
                        // brakes the bike into a face, as the spring force does through the slope term. Without it a
                        // ramp foot hit at speed lifted the bike for free and the lip launched it twice as high.
                        stopDu += t.SlopeGravityFactor * j * Math.Max(-t.SlopeForceMaxGrade, Math.Min(t.SlopeForceMaxGrade, gSlope[i]));
                        if (pass == 0 && rel > Events.BottomOut) Events.BottomOut = (float)rel;
                    }
                }
            }

            // ---------------------------------------------------------- ceiling
            ColumnInfo above = Surface.Column(lx, lz, y + 0.5);
            if (above.Loaded && above.CeilingY > y && above.CeilingY < y + t.ChassisHeight)
            {
                y = above.CeilingY - t.ChassisHeight;
                if (vy > 0) vy = 0;
            }
            Water(h, above);

            for (int i = 0; i < 2; i++) gPrev[i] = g[i];
            if (stopDu != 0)
            {
                // along the travel line, never reversing the motion
                double along = vx * rawDx + vz * rawDz;
                double cut = stopDu > 0 ? Math.Min(stopDu, Math.Max(0, along)) : Math.Max(stopDu, Math.Min(0, along));
                vx -= rawDx * cut; vz -= rawDz * cut;
                UpdateDerived();
            }

            // ---------------------------------------------------------- horizontal dynamics + move (uses this substep's loads)
            double yawBefore = yaw, xBefore = lx, zBefore = lz;
            wantBack = input.Backward && !input.Forward; wantDrive = input.Forward && !input.Backward;
            if (groundMode) GroundHorizontal(h, input);
            else AirHorizontal(h, input);
            Obstacles(h);
            KeepTurnOutOfWalls(yawBefore);
            Move(h);
            if (t.TowLength > 0) PullTrailer(xBefore, zBefore, yawBefore);

            // ---------------------------------------------------------- ground / air transitions
            sinceJump += h;
            if (groundMode)
            {
                if (!anyContact)
                {
                    // real air only if the bike leaves the ground faster than the ground itself rises (a crest),
                    // not when it merely rebounds on a long climb
                    noContact += h;
                    double u = vx * Math.Sin(yaw) + vz * Math.Cos(yaw);
                    bool kick = vy - Math.Max(0, u * supportSlope) > t.RampLaunchThreshold;
                    double clear = -Math.Max(comp[0], comp[1]) - sag;
                    // brief skips off the dirt keep the ground model (no traction while unloaded anyway)
                    if (kick || noContact > t.AirGrace || clear > t.AirGraceHeight)
                    {

                        groundMode = false;
                        airTime = noContact;
                        if (kick) launched = true;
                        // the rider soaks the lip (legs absorb the bike coming up while the wheels still touch): part of
                        // the upward takeoff speed is taken out; holding Jump (preload) means popping instead, and
                        // the release adds the jump impulse on top of the full ramp speed
                        if (vy > 0 && jumpCharge <= 0)
                        {
                            // (0.302) small kicks (block edges, little crests) are soaked like before, big lips hardly at
                            // all: the soak goes from SmallLipSoak at vy <= LipSoakBand / 3 to LipSoak at vy >= LipSoakBand
                            double big = Smoothstep((vy - t.LipSoakBand / 3) / Math.Max(0.1, t.LipSoakBand * 2 / 3));
                            double soak = t.SmallLipSoak + (t.LipSoak - t.SmallLipSoak) * big;
                            vy *= 1 - Math.Max(0, Math.Min(1, soak));
                        }
                        // the shocks loaded on the ramp face give some of it back as they leave the lip
                        if (kick && t.LipPop > 0) vy += t.LipPop * Math.Max(0, Math.Min(t.SuspensionTravel, lipComp) - sag);
                        if (!launched) coyote = t.CoyoteTime;
                    }
                }
                else
                {
                    noContact = 0;
                    double k = 1 - Math.Exp(-h / 0.3);
                    climbRate += (vy - climbRate) * k;
                }
                // compression the shocks held just before the wheels left (for LipPop): the recent peak, fading
                double compNow = 0.5 * (Math.Max(0, comp[0] + sag) + Math.Max(0, comp[1] + sag));
                lipComp = Math.Max(compNow, lipComp * Math.Exp(-h / 0.12));
            }
            else
            {
                airTime += h;
                if (anyContact && sinceJump > 0.12) Land(gd);
            }
            onWater = (groundMode && anyContact && (water[0] + water[1]) > 1.0f) || SkimActive;

            Followers(h);
        }

        readonly double[] gDot = new double[2], gSlope = new double[2], pubG = new double[2], gLim = new double[2];
        bool haveGLim; double rawDx, rawDz = 1, lastSubH;

        // ================================================================== horizontal: ground

        void GroundHorizontal(double h, in BikeInput input)
        {
            SimTuning t = Tuning;
            double grav = t.Gravity;
            // State is the horizontal velocity. Along-surface forces are projected with the support slope (the
            // ground the loaded wheels stand on), so a bad slope estimate can never make the bike jump or stall.
            double ca = 1 / Math.Sqrt(1 + supportSlope * supportSlope);
            double fx = Math.Sin(yaw), fz = Math.Cos(yaw);
            double u = vx * fx + vz * fz;
            vw = vx * fz - vz * fx;
            vs = u / ca;
            double load = Math.Max(0, Math.Min(2, lastLoad));
            double lc = Math.Min(1, load);
            double lf = force[0] + force[1];
            double grip = lf > 1e-6 ? (props[0].Grip * force[0] + props[1].Grip * force[1]) / lf : 0.5 * (props[0].Grip + props[1].Grip);
            if (grip < t.MinGrip) grip = t.MinGrip;
            double drag = 0.5 * (props[0].Drag + props[1].Drag);
            double traction = grip * grav * ca * Math.Min(load, 1.5);

            bool drowned = inDeepWater || SkimActive;
            bool fwd = input.Forward && !input.Backward && !drowned, back = input.Backward && !input.Forward && !drowned;
            double vmax = boosting ? t.BoostMaxSpeed : t.MaxSpeed;
            if (onWater) vmax *= t.WaterSpeedFactor;
            if (RoadCap < vmax) vmax = Math.Max(4, RoadCap);
            if (unloadedAhead) vmax = Math.Min(vmax, 4);
            // obstacle soft cap: the engine stops pushing above it (and Obstacles() brakes the excess)
            if (obsCapW > 1e-4 && obsCap < 1e8) vmax = Math.Min(vmax, obsCap + (vmax - obsCap) * (1 - obsCapW));
            double accel = boosting ? t.BoostAcceleration : t.Acceleration;

            double drive = 0, brake = 0, fric = 0, spin = 0, lock_ = 0;
            if (fwd)
            {
                if (vs < -0.3) brake = t.BrakeDeceleration;
                else if (vs < vmax)
                {
                    double fr = Math.Max(0, vs) / vmax;
                    // engine curve 1 - (v/vmax)^n (1.x: n = 2). n = 3 keeps more pull near top speed, so the small losses
                    // of rolling ground do not drag the cruising speed 15-20 % under the top speed
                    drive = accel * Math.Max(0.12, 1 - Math.Pow(fr, t.EngineCurveExponent));
                    // power limit (round 3): force <= P / v, so a climb bleeds speed in proportion to how fast the bike
                    // goes and the engine bogs; at the flat top speed the curve, not the power, is the limit (P/vmax is
                    // well above the rolling losses there), so 28 / 44 are unchanged
                    double pw = boosting ? t.BoostEnginePower : t.EnginePower;
                    if (pw > 0) drive = Math.Min(drive, pw / Math.Max(1, vs));
                    drive *= throttle;
                    if (vs + drive * h > vmax) drive = Math.Max(0, (vmax - vs) / h);
                }
                else drive = -(t.CoastDeceleration + 6) * lc;
            }
            else if (back)
            {
                if (vs > 0.3) brake = t.BrakeDeceleration;
                else if (vs > -ReverseLimit)
                {
                    drive = -t.ReverseAcceleration;
                    if (vs + drive * h < -ReverseLimit) drive = Math.Min(0, (-ReverseLimit - vs) / h);
                }
                else drive = (t.CoastDeceleration + 6) * lc;
            }
            else
            {
                fric += (t.CoastDeceleration + t.CoastDrag * Math.Abs(vs)) * lc * (onWater ? 2.5 : 1);
                if (!input.Any && Math.Abs(vs) < t.ParkHoldSpeed) brake = t.BrakeDeceleration;
            }
            // traction limits: excess throttle is wheelspin, excess brake is lockup
            double dAbs = Math.Abs(drive);
            if (dAbs > traction) { spin = 1 - traction / dAbs; drive = Math.Sign(drive) * traction; }
            {
                // share of the engine's power in use (sound: bogs on climbs, revs freely at top speed / in the air)
                double pw = boosting ? t.BoostEnginePower : t.EnginePower;
                double a0 = Math.Max(0.1, boosting ? t.BoostAcceleration : t.Acceleration);
                double use = fwd && drive > 0 && pw > 0 ? drive * Math.Max(Math.Abs(vs), pw / a0) / pw : back && drive < 0 ? 0.5 * throttle : 0;
                engineLoadTarget = Math.Max(0, Math.Min(1, use));
            }
            if (brake > traction) { lock_ = brake > 1e-6 ? 1 - traction / brake : 0; brake = traction; }
            fric += brake;
            fric += drag * (1 + t.MaterialDragSpeedGain * Math.Abs(vs) / Math.Max(1, t.MaxSpeed)) * lc;
            if (SkimActive) fric += t.SkimDeceleration;
            else
            {
                // fording: the water in front of the wheels and the chassis, quadratic in speed and growing with depth
                double wd = Math.Min(t.ShallowDepth, 0.5 * (wheelDepth[0] + wheelDepth[1]));
                if (wd > 0) fric += t.FordDrag * wd * vs * vs + 2 * wd;
            }
            if (unloadedAhead && Math.Abs(vs) > vmax) fric += t.UnloadedBrake;
            // Slope gravity from the wheel loads on the local ground gradient (horizontal part of the normal force,
            // projected on the surface): equals SlopeGravityFactor * g * sin(slope) on an even slope, and also makes
            // step faces, G-outs and bumps cost speed in proportion to the work the suspension does. A chord-only
            // term would let a bouncing bike climb what it cannot (traction is high exactly when the chord is flat).
            // The local gradient is capped at SlopeForceMaxGrade: at walking pace G follows the block faces, and an
            // uncapped face (gradient 2-5) made the slope force exceed the traction limit, so a bike on a 45 deg
            // staircase of 1-block steps (climbable by StepHeight) parked against a face with full throttle.
            double sm = Math.Max(0.1, t.SlopeForceMaxGrade);
            double s0 = Math.Max(-sm, Math.Min(sm, gSlope[0])), s1 = Math.Max(-sm, Math.Min(sm, gSlope[1]));
            double slope = -t.SlopeGravityFactor * (force[0] * s0 + force[1] * s1) * ca;

            double v1 = vs + (drive + slope) * h, fh = fric * h;
            double vNew = Math.Abs(v1) <= fh ? 0 : v1 - Math.Sign(v1) * fh;
            if (InFoliage) vNew *= Math.Exp(-t.FoliageDrag * h);
            // longitudinal force actually transmitted by the tyres (drive + applied friction): pitch reaction
            lastDrive = drive + (vNew - v1) / h;
            u = vNew == 0 ? 0 : u + (vNew - vs) * ca;
            vs = vNew;

            if (t.SteerLock > 0)
            {
                FourWheels(h, ca, u, drive, brake, grip, spin, lock_);
                return;
            }

            // ---- steering: heading turns at the commanded rate, the velocity follows through tyre side force
            double hsp = Math.Abs(vs);
            double sf = Math.Min(1, hsp / Math.Max(1, t.MaxSpeed));
            double rate = t.TurnRateLowSpeed + (t.TurnRateHighSpeed - t.TurnRateLowSpeed) * sf;
            double low = Math.Max(0, Math.Min(1, 0.35 + hsp / 4));
            double dir = vs < -0.1 ? -1 : 1;
            yawRateCmd = steer * rate * low * dir;
            double dpsi = yawRateCmd * h;
            // velocity stays in the world while the heading rotates
            double cu = Math.Cos(dpsi), su = Math.Sin(dpsi);
            double nu = u * cu + vw * su, nw = -u * su + vw * cu;
            yaw += dpsi;
            u = nu; vw = nw;

            // side force, capped by the grip left after the longitudinal force (friction circle)
            double latCap = grip * grav * t.LateralGripBoost * Math.Min(load, 1.5);
            double along = Math.Abs(drive) + brake;
            double cap = Math.Sqrt(Math.Max(0, latCap * latCap - along * along));
            double want = vw * (1 - Math.Exp(-t.SideForceCoefficient * h));
            double maxd = cap * h;
            double drift = 0;
            if (Math.Abs(want) <= maxd) vw -= want;
            else { vw -= Math.Sign(vw) * maxd; drift = 1; }

            // forgiveness: the slip angle is capped by turning the heading towards the velocity
            double sp = Math.Sqrt(u * u + vw * vw);
            slipAngle = 0;
            if (u > 2)
            {
                double beta = Math.Atan2(vw, u), bmax = t.MaxSlipAngleDegrees * Math.PI / 180;
                if (Math.Abs(beta) > bmax)
                {
                    double corr = (Math.Abs(beta) - bmax) * Math.Sign(beta);
                    yaw += corr;
                    double c2 = Math.Cos(corr), s2 = Math.Sin(corr);
                    double u2 = u * c2 + vw * s2, w2 = -u * s2 + vw * c2;
                    u = u2; vw = w2;
                    beta = Math.Sign(beta) * bmax;
                }
                slipAngle = beta;
            }
            vs = u / ca;
            double driftSlip = sp > 3 ? Math.Max(0, Math.Min(1, (Math.Abs(slipAngle) - 0.08) / 0.3)) * Math.Max(drift, 0.5) : 0;
            rearSlip = Math.Max(Math.Max(spin, lock_), driftSlip);
            WrapYaw();
            fx = Math.Sin(yaw); fz = Math.Cos(yaw);
            vx = fx * u + fz * vw;
            vz = fz * u - fx * vw;
        }

        const double FrontHold = 0.96, RearHold = 1.04;
        /// <summary>A bike's tyres hold a little more than those of four wheels (it leans on them), the front one most: what lets go is the rear.</summary>
        const double BikeHoldFront = 1.35, BikeHoldRear = 1.12;
        /// <summary>The land right ahead is not loaded: the vehicle creeps or stands until it is.</summary>
        public bool AtTheEnd => unloadedAhead;
        /// <summary>A bike: it leans into its turns, and its rider throws it about in the air.</summary>
        bool Leans => Tuning.LeanFactor > 0.5f;

        /// <summary>
        /// Steering with the front wheels: four wheels since 0.700.0-pre.2, the bikes since pre.5 (those lean with it, see SeatAndLean). The front wheels are turned, every axle holds against sliding sideways with a force
        /// that grows with its slip angle up to its grip (what drive and brakes leave of it, on the load it carries right
        /// now), and the vehicle turns because those forces act ahead of and behind its middle. So it goes round on an arc
        /// about the line of the rear axle, does not turn at all while it stands, swings its nose wide and its tail out, runs
        /// wide or slides at the limit, and power pushes out the tail of a rear-wheel drive.
        /// </summary>
        void FourWheels(double h, double ca, double u, double drive, double brake, double grip, double spin, double lock_)
        {
            SimTuning t = Tuning;
            double grav = t.Gravity, au = Math.Abs(u), wb = Wheelbase;

            // ---- where the front wheels point: the lock when slow, faster only as far as the tyres and the vehicle's own
            // turn rate at that speed go (the driver does not throw the wheel over at full speed)
            double lock0 = Math.Min(t.SteerLock * Math.PI / 180, t.TowRadius > 0 ? Math.Atan(wb / t.TowRadius) : 1.2);
            double sf = Math.Min(1, au / Math.Max(1, t.MaxSpeed));
            double rate = t.TurnRateLowSpeed + (t.TurnRateHighSpeed - t.TurnRateLowSpeed) * sf;
            double hold = Math.Max(0.5, grip) * grav * t.LateralGripBoost, front = Leans ? 1 : FrontHold, rear = Leans ? 1 : RearHold;
            rate = Math.Min(rate, (Leans ? 1.05 : 0.92) * hold / Math.Max(1, au));
            // (the last part makes up for the front tyres giving a little more than the rear ones)
            wheelAngle = steer * Math.Min(lock0, Math.Atan(wb * rate / Math.Max(0.5, au)) + (1 / front - 1 / rear) * rate * au / t.CorneringStiffness);
            // a rider leans on the bars until the bike turns as wanted, and steers into a slide as far as the tail is out
            if (Leans && u > 4)
            {
                double most = 0.15 + Math.Abs(slipAngle);
                wheelAngle = Math.Max(-lock0, Math.Min(lock0, wheelAngle + Math.Max(-most, Math.Min(most, 0.32 * (steer * rate - yawRate)))));
            }
            if (t.TowLength > 0) BackUp(h, u);
            double cd = Math.Cos(wheelAngle), sd = Math.Sin(wheelAngle);

            // ---- side forces of the axles, solved together with the motion they cause (stiff at walking pace)
            double af = t.WheelFront, ar = t.WheelRear, iz = Math.Max(0.2, t.YawInertia * -af * ar);
            double lf = force[0], lr = force[1], sum = Math.Max(1e-6, lf + lr);
            double capF = AxleCap(0, lf, drive * t.DriveFront, brake * lf / sum);
            double capR = AxleCap(1, lr, drive * (1 - t.DriveFront), brake * lr / sum);
            double v0 = Math.Max(2, au);
            // a touch more hold at the back: it wants to run straight
            double kf = front * t.CorneringStiffness * lf / grav / v0, kr = rear * t.CorneringStiffness * lr / grav / v0;
            double ff = 0, fr = 0, nvw = vw, nr = yawRate;
            bool slideF = false, slideR = false;
            for (int pass = 0; pass < 3; pass++)
            {
                double a = slideF ? 0 : h * kf * cd * cd, b = slideR ? 0 : h * kr;
                double pf = slideF ? h * ff * cd : h * kf * cd * sd * u, pr = slideR ? h * fr : 0;
                double m11 = 1 + a + b, m12 = a * af + b * ar, m21 = m12 / iz, m22 = 1 + (a * af * af + b * ar * ar) / iz;
                double r1 = vw + pf + pr, r2 = yawRate + (pf * af + pr * ar) / iz, det = m11 * m22 - m12 * m21;
                nvw = (r1 * m22 - r2 * m12) / det;
                nr = (m11 * r2 - m21 * r1) / det;
                bool more = false;
                if (!slideF)
                {
                    ff = -kf * (cd * (nvw + af * nr) - sd * u);
                    if (Math.Abs(ff) > capF) { ff = Math.Sign(ff) * capF; slideF = more = true; }
                }
                if (!slideR)
                {
                    fr = -kr * (nvw + ar * nr);
                    if (Math.Abs(fr) > capR) { fr = Math.Sign(fr) * capR; slideR = more = true; }
                }
                if (!more) break;
            }
            vw = nvw; yawRate = nr;
            // with the wheel against a block a bike is not stuck like a car: its rider puts a foot down and heaves it round
            // with the front wheel light (crests, landings, wheelies) a rider turns the bike with the body, as in the air
            if (Leans)
            {
                double light = 1 - Math.Min(1, lf / (0.2 * grav));
                if (light > 0) yawRate += (steer * rate * Math.Min(1, au / 4) - yawRate) * (1 - Math.Exp(-12 * light * h));
            }
            if (jammed && (lx - jamX) * (lx - jamX) + (lz - jamZ) * (lz - jamZ) > 1.5) jammed = false;
            if (Heaved) { yawRate = steer * Math.Min(1, 0.35 + au / 4) * t.TurnRateLowSpeed; vw = ff = 0; }
            double du = h * ff * sd;
            // turned front wheels brake, but never turn the motion round
            u = u > 0 ? Math.Max(0, u - Math.Max(0, du)) + Math.Max(0, -du) : u < 0 ? Math.Min(0, u - Math.Min(0, du)) - Math.Max(0, du) : 0;

            // ---- the velocity stays in the world while the heading turns
            double dpsi = yawRate * h, cu = Math.Cos(dpsi), su = Math.Sin(dpsi);
            double nu = u * cu + vw * su, nw = -u * su + vw * cu;
            yaw += dpsi;
            u = nu; vw = nw;

            // ---- how far the tail is out; past the vehicle's limit the driver catches it
            double sp = Math.Sqrt(u * u + vw * vw), slide = vw + ar * yawRate;
            slipAngle = 0;
            if (u > 2)
            {
                double beta = Math.Atan2(slide, u), bmax = t.MaxSlipAngleDegrees * Math.PI / 180;
                double over = Math.Abs(beta) - 0.6 * bmax;
                if (over > 0) yawRate += Math.Sign(beta) * Math.Min(over, 0.6) * 60 * h - (yawRate * beta < 0 ? yawRate * 3 * h : 0);
                if (Math.Abs(beta) > bmax)
                {
                    double corr = (Math.Abs(beta) - bmax) * Math.Sign(beta);
                    yaw += corr;
                    double c2 = Math.Cos(corr), s2 = Math.Sin(corr);
                    double u2 = u * c2 + vw * s2, w2 = -u * s2 + vw * c2;
                    u = u2; vw = w2;
                    beta = Math.Sign(beta) * bmax;
                }
                slipAngle = beta;
            }
            yawRateCmd = yawRate;
            vs = u / ca;
            double driftSlip = sp > 3 ? Math.Max(0, Math.Min(1, (Math.Abs(slipAngle) - 0.08) / 0.3)) * (slideR ? 1 : 0.5) : 0;
            rearSlip = Math.Max(Math.Max(spin, lock_), driftSlip);
            WrapYaw();
            double fx = Math.Sin(yaw), fz = Math.Cos(yaw);
            vx = fx * u + fz * vw;
            vz = fz * u - fx * vw;
        }

        /// <summary>The side force an axle can hold: its grip on its load, less what pulling and braking use of it (some always stays to steer with).</summary>
        double AxleCap(int i, double load, double pull, double brake)
        {
            SimTuning t = Tuning;
            double cap = Math.Max(t.MinGrip, props[i].Grip) * Math.Min(load, 1.5 * Share(i) * t.Gravity) * t.LateralGripBoost;
            if (Leans) cap *= i == 0 ? BikeHoldFront : BikeHoldRear;
            double along = Math.Min(Math.Abs(pull) + brake, 0.85 * cap);
            return Math.Sqrt(Math.Max(0, cap * cap - along * along));
        }

        // ================================================================== trailer

        /// <summary>Further than this the vehicle does not go round against its trailer (radians); backing up ends a little earlier, at <see cref="Jackknife"/>.</summary>
        public const double MaxFold = 62 * Math.PI / 180, Jackknife = 55 * Math.PI / 180;

        /// <summary>Backing up slows down shortly before the vehicle and the trailer touch.</summary>
        double ReverseLimit
        {
            get
            {
                double v = Tuning.ReverseMaxSpeed;
                if (Tuning.TowLength > 0 && foldingUp) v *= Math.Max(0.12, Math.Min(1, (Jackknife - Math.Abs(fold)) / 0.17));
                return v;
            }
        }

        /// <summary>
        /// Backing up a trailer. The wheels of a trailer roll, they do not slide (<see cref="PullTrailer"/>), so pushed from behind
        /// it never straightens out by itself: it swings to the other side than the one the vehicle steers to, further and
        /// further, and only counter-steering stops that. Left / right start the swing the way a steering wheel does (left = the
        /// back of the vehicle goes left, the trailer's to the right) and undo it; the driver does the quick part of the work, the
        /// counter-steering that keeps the angle in between. Everything happens through the front wheels.
        /// </summary>
        void BackUp(double h, double u)
        {
            SimTuning t = Tuning;
            bool back = wantBack ? u < 0.3 : u < -0.3;
            backing += ((back ? 1 : 0) - backing) * (1 - Math.Exp(-8 * h));
            if (!back) { foldAim = fold; if (backing < 1e-3) return; }
            const double Swing = 0.36, Hold = 1.6, Straight = 5 * Math.PI / 180;
            double l = t.TowLength, behind = t.WheelRear - t.TowBall, wb = Wheelbase, hands = Math.Min(1, Math.Abs(steer));
            foldAim -= steer * Swing * Math.Max(0, -u) / l * h;
            foldAim = Math.Max(fold - 0.25, Math.Min(fold + 0.25, foldAim));
            // nearly straight and the hands off: straight is what is meant; at an angle that cannot be held for long: a little less
            double aim = hands < 0.15 && Math.Abs(foldAim) < Straight ? 0 : foldAim;
            if (hands < 0.15) aim = foldAim = Math.Max(-0.7, Math.Min(0.7, aim));
            double lever = Math.Max(0.3 * l, l + behind * Math.Cos(fold));
            double turn = Math.Atan(wb * (Math.Sin(fold) + Hold * (fold - aim) + steer * Swing) / lever);
            double full = t.SteerLock * Math.PI / 180;
            wheelAngle += (Math.Max(-full, Math.Min(full, turn)) - wheelAngle) * backing;
        }

        /// <summary>
        /// The vehicle has moved: the trailer's axle rolls after the ball without going sideways, which gives the new angle
        /// between the two. Backwards the vehicle stops where the trailer would be folded into it or its tail pushed into a wall.
        /// </summary>
        void PullTrailer(double x0, double z0, double yaw0)
        {
            SimTuning t = Tuning;
            double l = t.TowLength, hx = Math.Sin(yaw), hz = Math.Cos(yaw), hx0 = Math.Sin(yaw0), hz0 = Math.Cos(yaw0);
            double dx = lx - x0 + t.TowBall * (hx - hx0), dz = lz - z0 + t.TowBall * (hz - hz0);
            double at0 = yaw0 - fold, tx = Math.Sin(at0), tz = Math.Cos(at0);
            double along = dx * tx + dz * tz, left = dx * tz - dz * tx;
            double at = at0 + Math.Atan2(left, l + Math.Max(along, -0.5 * l));
            double next = BikeState.WrapPi(yaw - at);
            foldingUp = Math.Abs(next) > Math.Abs(fold);
            if (along < 0 && vx * hx + vz * hz < 0)
            {
                bool jammed = Math.Abs(next) > Jackknife && foldingUp;
                if (jammed || TailHits(x0, z0, yaw0, at0, lx, lz, yaw, at))
                {
                    float v = (float)Math.Sqrt(vx * vx + vz * vz);
                    if (!jammed && v > 0.8f && v > Events.WallImpact) Events.WallImpact = v;
                    lx = x0; lz = z0; yaw = yaw0;
                    vx = vz = vs = vw = 0; yawRate = 0;
                    foldAim = fold;
                    rawValid = false;
                    return;
                }
            }
            fold = Math.Max(-MaxFold, Math.Min(MaxFold, next));
        }

        /// <summary>Does the back of the trailer move into a wall (or on into the next block of one)?</summary>
        bool TailHits(double x0, double z0, double yaw0, double at0, double x1, double z1, double yaw1, double at1)
        {
            SimTuning t = Tuning;
            int n = t.TowHalfWidth > 1 ? 4 : 2;
            double ax = x1 + Math.Sin(yaw1) * t.TowBall - Math.Sin(at1) * t.TowLength, az = z1 + Math.Cos(yaw1) * t.TowBall - Math.Cos(at1) * t.TowLength;
            ColumnInfo axle = Surface.Column(ax, az, y + 0.5);
            if (!axle.Loaded || !axle.HasFloor) return false;
            for (int i = 0; i <= n; i++)
            {
                double side = 0.95 * t.TowHalfWidth * (2.0 * i / n - 1);
                Tail(x1, z1, yaw1, at1, side, 0, out double px, out double pz);
                Tail(x0, z0, yaw0, at0, side, 0, out double qx, out double qz);
                if (Math.Floor(px) == Math.Floor(qx) && Math.Floor(pz) == Math.Floor(qz)) continue;
                // a wall is what is more than a step higher than the ground a block nearer to the axle (a slope is not)
                Tail(x1, z1, yaw1, at1, side, 1, out double ix, out double iz);
                ColumnInfo near = Surface.Column(ix, iz, axle.FloorY + 0.5);
                double ground = near.Loaded && near.HasFloor ? near.FloorY : axle.FloorY;
                ColumnInfo c = Surface.Column(px, pz, ground + 0.5);
                if (c.Loaded && (c.Wall || c.HasFloor && c.FloorY > ground + 1.4)) return true;
            }
            return false;
        }

        void Tail(double x, double z, double heading, double at, double side, double nearer, out double px, out double pz)
        {
            double tx = Math.Sin(at), tz = Math.Cos(at), back = Tuning.TowLength + Tuning.TowTail - nearer;
            px = x + Math.Sin(heading) * Tuning.TowBall - tx * back + tz * side;
            pz = z + Math.Cos(heading) * Tuning.TowBall - tz * back - tx * side;
        }

        // ================================================================== horizontal: air

        void AirHorizontal(double h, in BikeInput input)
        {
            SimTuning t = Tuning;
            double hsp = Math.Sqrt(vx * vx + vz * vz);
            double sf = Math.Min(1, hsp / Math.Max(1, t.MaxSpeed));
            double rate = t.TurnRateLowSpeed + (t.TurnRateHighSpeed - t.TurnRateLowSpeed) * sf;
            yawRateCmd = steer * rate * t.AirTurnFactor;
            // four wheels keep turning the way they left the ground and come round to what the driver wants
            if (t.SteerLock > 0) yawRateCmd = yawRate += (yawRateCmd - yawRate) * (1 - Math.Exp(-(Leans ? 12 : 4) * h));
            yaw += yawRateCmd * h;
            WrapYaw();
            double fx = Math.Sin(yaw), fz = Math.Cos(yaw);
            if (hsp > 0.1)
            {
                double cur = Math.Atan2(vx, vz);
                double target = yaw;
                if (vx * fx + vz * fz < 0) target += Math.PI;
                double diff = BikeState.WrapPi(target - cur);
                double turn = Math.Max(-t.AirControl * h, Math.Min(t.AirControl * h, diff));
                double nh = hsp * (1 - 0.03 * h);
                vx = Math.Sin(cur + turn) * nh;
                vz = Math.Cos(cur + turn) * nh;
            }
            if (input.Forward && !input.Backward)
            {
                double along = vx * fx + vz * fz;
                if (along < t.AirThrottleSpeed)
                {
                    double add = Math.Min(t.AirThrottleAcceleration * h, t.AirThrottleSpeed - along);
                    vx += fx * add; vz += fz * add;
                }
            }
            if (InFoliage) { double k = Math.Exp(-t.FoliageDrag * h); vx *= k; vz *= k; }
            rearSlip = 0;
            slipAngle = 0;
            engineLoadTarget = 0; // revs freely in the air
        }

        // ================================================================== obstacle hooks

        void Obstacles(double h)
        {
            SimTuning t = Tuning;
            double k = 1 - Math.Exp(-h / Math.Max(1e-3, t.ObstacleSmoothing));
            obsRes += (Math.Max(0, ObstacleResistance) - obsRes) * k;
            bool capped = ObstacleSpeedCap < 1e8f && !float.IsNaN(ObstacleSpeedCap);
            obsCapW += ((capped ? 1 : 0) - obsCapW) * k;
            if (capped) obsCap = obsCap >= 1e8 ? ObstacleSpeedCap : obsCap + (Math.Max(0, ObstacleSpeedCap) - obsCap) * k;
            obsWobble += (Math.Max(0, Math.Min(1, ObstacleWobble)) - obsWobble) * k;
            if (pendingHit > 0) { hitLeft += pendingHit; Events.ObstacleJolt = Math.Max(Events.ObstacleJolt, pendingHit); pitchRate -= 0.08 * pendingHit; vy += 0.05 * pendingHit; pendingHit = 0; }
            double hs = Math.Sqrt(vx * vx + vz * vz);
            obsDist += hs * h;
            double dec = obsRes + (obsCapW > 1e-4 && obsCap < 1e8 ? obsCapW * t.ObstacleCapRate * Math.Max(0, hs - obsCap) : 0);
            double cut = dec * h;
            if (hitLeft > 1e-6)
            {
                double d = hitLeft * (1 - Math.Exp(-h / 0.05));
                hitLeft -= d; cut += d;
                if (hitLeft < 1e-4) hitLeft = 0;
            }
            if (cut > 0 && hs > 1e-9)
            {
                double f = Math.Max(0, hs - cut) / hs;
                vx *= f; vz *= f;
                UpdateDerived();
            }
            if (obsWobble > 1e-4 && hs > 1)
            {
                // two incommensurate sines of the distance: the same bush shakes the bike the same way every time
                double d = obsDist;
                double n1 = Math.Sin(0.6 * d) + 0.6 * Math.Sin(1.7 * d + 1.3);
                double n2 = Math.Sin(1.1 * d + 0.4) + 0.5 * Math.Sin(2.9 * d + 2.1);
                double sp = Math.Min(1, hs / 10);
                yaw += obsWobble * t.ObstacleWobbleYaw * n1 * sp * h;
                WrapYaw();
                pitchRate += obsWobble * t.ObstacleWobbleJolt * n2 * sp * h;
            }
        }

        // ================================================================== water (round 3, design 4b)

        bool SkimActive => skimming && (water[0] + water[1]) > 1.0f;

        /// <summary>
        /// Water at the bike, once per substep (after the vertical integration). Shallow water (bed at most
        /// ShallowDepth below the surface): the wheels drive on the bed, ford drag in GroundHorizontal. Skimming: above
        /// SkimMinSpeed the liquid surface is the floor (Surface.Skim), the bike planes and loses SkimDeceleration
        /// until it drops in. Deep water: buoyancy and drag on the fall, the engine drowns, the bike settles on the bed.
        /// </summary>
        void Water(double h, in ColumnInfo c)
        {
            SimTuning t = Tuning;
            double liq = c.Loaded ? c.LiquidY : double.NaN;
            liquidAtBike = liq;
            double hs = Math.Sqrt(vx * vx + vz * vz);
            bool hasLiq = !double.IsNaN(liq);
            // wheel line below the surface. On the ground the wheels stand on the bed, so suspension compressed by a hard
            // landing in a ford (up to SuspensionTravel - sag below the bed) never reads as deep water
            double yRef = groundMode ? Math.Max(y, Math.Min(g[0], g[1])) : y;
            double sd = hasLiq ? liq - yRef : 0;
            bool skimWas = SkimActive;
            // planing needs speed and the bike at (or above) the surface; once below it there is no coming back up
            skimming = hs >= t.SkimMinSpeed && (!hasLiq || sd < 0.25);
            if (skimWas && !skimming) Splash(hs);
            bool skim = SkimActive;
            waterDepthAtBike = !hasLiq ? 0 : c.HasFloor ? Math.Max(0, liq - c.FloorY) : Math.Max(0, liq - (y + 0.5 - Surface.Terrain.ReachDown));
            submerged = hasLiq && !skim ? Math.Max(0, Math.Min(1, (sd - 0.7) / 1.0)) : 0; // the body, above the wheels
            inDeepWater = hasLiq && !skim && sd > t.ShallowDepth;
            if (submerged > 0)
            {
                // the body in the water: drag slows the fall and the drift (buoyancy is in the force sum)
                vy *= Math.Exp(-t.WaterVerticalDrag * submerged * h);
                if (!groundMode)
                {
                    double k = Math.Exp(-t.WaterHorizontalDrag * submerged * h);
                    vx *= k; vz *= k;
                }
            }
            bool inWater = (water[0] + water[1]) > 0.5f || sd > 0;
            // the first check after a Reset only learns the state: a bike handed over standing in water did not just enter it
            if (inWater && !wasInWater && !firstWaterCheck) Splash(Math.Abs(vy) + 0.3 * hs);
            firstWaterCheck = false;
            wasInWater = inWater;
        }

        void Splash(double strength)
        {
            Events.Splash = true;
            if (strength > Events.SplashStrength) Events.SplashStrength = (float)strength;
        }

        void Land(double[] gd)
        {
            SimTuning t = Tuning;
            // the horizontal velocity carries straight on; the normal-force slope term then turns a landing on a
            // downslope into speed and a landing into a face into a (soft) loss
            if (airTime > 0.25) { vx *= t.LandingSpeedRetention; vz *= t.LandingSpeedRetention; }
            double groundVy = 0.5 * (gd[0] + gd[1]);
            double impact = Math.Max(0, groundVy - vy);
            if (airTime > 0.1 && impact > Events.LandImpact) Events.LandImpact = (float)impact;
            if (airTime > 0.1 && (water[0] + water[1]) > 1.0f) Splash(impact + 0.3 * Math.Sqrt(vx * vx + vz * vz));
            groundMode = true; launched = false; airTime = 0; noContact = 0; coyote = 0; climbRate = 0;
        }

        // ================================================================== collision (3.4)

        /// <summary>
        /// Sample points of the collision footprint: nose, middle and tail on both sides. Blocks are 1 wide, so a vehicle
        /// wider than that also needs its centre line (side step 1 instead of 2) and a long one rows in between (5 rows):
        /// otherwise a tree trunk or a fence post fits between two points and the vehicle drives through it. The two
        /// bikes and the quad keep their 6 points.
        /// </summary>
        static void Footprint(SimTuning t, out int rows, out int side)
        {
            side = t.FootprintHalfWidth > 0.56f ? 1 : 2;
            rows = side == 1 && Math.Max(t.NoseOffset, -t.TailOffset) > 1 ? 5 : 3;
        }

        /// <summary>
        /// Row k of the footprint: its offset along the heading and the height of the wheel line there. A wide vehicle's
        /// bumpers stand well ahead of its axles: climbing, the nose is higher than the front wheel (the approach angle), or
        /// it would butt into the next but one step of a staircase the wheels are climbing.
        /// </summary>
        static void FootprintRow(SimTuning t, int k, int side, double sinP, double wf, double wm, double wr, out double off, out double wy)
        {
            if (side == 1)
            {
                wf += Math.Max(0, (t.NoseOffset - t.WheelFront) * sinP);
                wr += Math.Max(0, (t.TailOffset - t.WheelRear) * sinP);
            }
            switch (k)
            {
                case 0: off = t.NoseOffset; wy = wf; break;
                case 1: off = 0; wy = wm; break;
                case 2: off = t.TailOffset; wy = wr; break;
                case 3: off = 0.5 * t.NoseOffset; wy = 0.5 * (wf + wm); break;
                default: off = 0.5 * t.TailOffset; wy = 0.5 * (wr + wm); break;
            }
        }

        bool BlockedAt(double px, double pz, double hx, double hz)
        {
            SimTuning t = Tuning;
            double sag = Sag, sinP = Math.Sin(pitch);
            double wf = Math.Max(g[0], y + Arm(0) * sinP - sag);
            double wr = Math.Max(g[1], y + Arm(1) * sinP - sag);
            double wm = 0.5 * (wf + wr);
            bool air = !groundMode;
            double nx = hz, nz = -hx, hw = t.FootprintHalfWidth;
            Footprint(t, out int rows, out int side);
            for (int k = 0; k < rows; k++)
            {
                FootprintRow(t, k, side, sinP, wf, wm, wr, out double off, out double wy);
                for (int s = -1; s <= 1; s += side)
                {
                    double qx = px + hx * off + nx * hw * s, qz = pz + hz * off + nz * hw * s;
                    if (Surface.Blocks(qx, qz, wy, air, vy)) return true;
                }
            }
            return false;
        }

        /// <summary>
        /// Moving the footprint from (fx, fz) to (px, pz) pushes it into more of what blocks it: a point that was
        /// free becomes blocked, or a blocked point moves on into another blocking column. (Moving within the
        /// column a point already overlaps stays allowed: that is a step that became a hair too tall under it,
        /// and the suspension lifts the bike onto it.)
        /// </summary>
        bool Deeper(double fx, double fz, double px, double pz, double hx, double hz)
        {
            SimTuning t = Tuning;
            double sag = Sag, sinP = Math.Sin(pitch);
            double wf = Math.Max(g[0], y + Arm(0) * sinP - sag);
            double wr = Math.Max(g[1], y + Arm(1) * sinP - sag);
            double wm = 0.5 * (wf + wr);
            bool air = !groundMode;
            double nx = hz, nz = -hx, hw = t.FootprintHalfWidth;
            Footprint(t, out int rows, out int side);
            for (int k = 0; k < rows; k++)
            {
                FootprintRow(t, k, side, sinP, wf, wm, wr, out double off, out double wy);
                for (int s = -1; s <= 1; s += side)
                {
                    double ox = hx * off + nx * hw * s, oz = hz * off + nz * hw * s;
                    double tx = px + ox, tz = pz + oz;
                    if (!Surface.Blocks(tx, tz, wy, air, vy)) continue;
                    double sx = fx + ox, sz = fz + oz;
                    if (!Surface.Blocks(sx, sz, wy, air, vy)) return true;
                    if (Math.Floor(tx) != Math.Floor(sx) || Math.Floor(tz) != Math.Floor(sz)) return true;
                }
            }
            return false;
        }

        /// <summary>
        /// The footprint is 2 blocks long: turning in place swings nose and tail sideways by up to 1 block, which
        /// the translation test never sees. A heading change that would push the footprint into something that
        /// blocks it is refused (the world velocity is kept; the rider can still turn once there is room).
        /// </summary>
        void KeepTurnOutOfWalls(double yawBefore)
        {
            if (yaw == yawBefore) return;
            double hx = Math.Sin(yaw), hz = Math.Cos(yaw);
            if (!BlockedAt(lx, lz, hx, hz)) return;
            if (!TurnDeeper(yawBefore)) return;
            if (Tuning.SteerLock > 0 && !Heaved)
            {
                // the tail of a long vehicle swings out when it steers away from a wall beside it: let it move over a little
                for (int k = 1; k <= 2; k++)
                    for (int sgn = -1; sgn <= 1; sgn += 2)
                    {
                        double e = 0.04 * k * sgn;
                        if (BlockedAt(lx + hz * e, lz - hx * e, hx, hz)) continue;
                        lx += hz * e; lz -= hx * e;
                        return;
                    }
                yawRate = 0;
            }
            yaw = yawBefore;
        }

        /// <summary>Does the heading change from yawBefore to yaw bring a footprint point into a blocking column it was not in?</summary>
        bool TurnDeeper(double yawBefore)
        {
            SimTuning t = Tuning;
            double sag = Sag, sinP = Math.Sin(pitch);
            double wf = Math.Max(g[0], y + Arm(0) * sinP - sag);
            double wr = Math.Max(g[1], y + Arm(1) * sinP - sag);
            double wm = 0.5 * (wf + wr);
            bool air = !groundMode;
            double ax = Math.Sin(yawBefore), az = Math.Cos(yawBefore), bx = Math.Sin(yaw), bz = Math.Cos(yaw);
            double hw = t.FootprintHalfWidth;
            Footprint(t, out int rows, out int side);
            for (int k = 0; k < rows; k++)
            {
                FootprintRow(t, k, side, sinP, wf, wm, wr, out double off, out double wy);
                for (int s = -1; s <= 1; s += side)
                {
                    double tx = lx + bx * off + bz * hw * s, tz = lz + bz * off - bx * hw * s;
                    if (!Surface.Blocks(tx, tz, wy, air, vy)) continue;
                    double sx = lx + ax * off + az * hw * s, sz = lz + az * off - ax * hw * s;
                    if (!Surface.Blocks(sx, sz, wy, air, vy)) return true;
                    if (Math.Floor(tx) != Math.Floor(sx) || Math.Floor(tz) != Math.Floor(sz)) return true;
                }
            }
            return false;
        }

        // Move(): blocking predicate for the current move (plain BlockedAt, or Deeper while already overlapping)
        bool overlapMove;
        double moveFromX, moveFromZ;

        bool Hit(double px, double pz, double hx, double hz)
            => overlapMove ? Deeper(moveFromX, moveFromZ, px, pz, hx, hz) : BlockedAt(px, pz, hx, hz);

        /// <summary>
        /// Wedged between blocks with neither throttle nor reverse helping: after half a second whoever drives it heaves it
        /// out to the nearest place where it stands free (backwards first, then the sides, forwards last).
        /// </summary>
        bool HeavedOut(double h, double hx, double hz)
        {
            if (wantDrive || wantBack) wedged += h;
            if (wedged < 0.5) return false;
            for (int k = 3; k <= 12; k++)
                for (int d = 0; d < 8; d++)
                {
                    double a = Math.PI + (d % 2 == 0 ? 1 : -1) * ((d + 1) / 2) * Math.PI / 4, e = 0.05 * k;
                    double ex = (hx * Math.Cos(a) + hz * Math.Sin(a)) * e, ez = (hz * Math.Cos(a) - hx * Math.Sin(a)) * e;
                    if (BlockedAt(lx + ex, lz + ez, hx, hz)) continue;
                    lx += ex; lz += ez; wedged = 0;
                    return true;
                }
            return false;
        }

        void Move(double h)
        {
            SimTuning t = Tuning;
            double dx = vx * h, dz = vz * h;
            if (dx == 0 && dz == 0) return;
            double hx = Math.Sin(yaw), hz = Math.Cos(yaw);
            if (!BlockedAt(lx + dx, lz + dz, hx, hz))
            {
                lx += dx; lz += dz; wedged = 0;
                return;
            }
            // Already overlapping something (the wheel height under a footprint point dropped while that point sat
            // in a column, so the column now counts as too tall): never trap the bike - a move that does not reach
            // into anything new is free - but do not let it walk on into further blocking columns either. (Moving
            // freely here used to let the bike drive into hills and roam inside them: inside solid ground every
            // column is a wall, the surface there is the bike's own height, and nothing pushes it out.)
            overlapMove = BlockedAt(lx, lz, hx, hz);
            moveFromX = lx; moveFromZ = lz;
            if (overlapMove && !Deeper(lx, lz, lx + dx, lz + dz, hx, hz))
            {
                lx += dx; lz += dz;
                overlapMove = false;
                return;
            }
            if (overlapMove)
            {
                // Overlapping and every way on is deeper: a side corner of the footprint sits in a taller column
                // beside it (a cross slope steeper than a step per row). Step sideways out of it (at most 0.1 block,
                // never into anything else) instead of staying trapped: seen on 45 deg hillsides, where neither
                // throttle nor reverse could move the bike for 11 s.
                double nx = hz, nz = -hx;
                for (int k = 1; k <= 2; k++)
                    for (int sgn = -1; sgn <= 1; sgn += 2)
                    {
                        double e = 0.05 * k * sgn;
                        if (!BlockedAt(lx + nx * e, lz + nz * e, hx, hz))
                        {
                            lx += nx * e; lz += nz * e;
                            overlapMove = false;
                            return;
                        }
                    }
                if (HeavedOut(h, hx, hz)) { overlapMove = false; return; }
            }
            // advance as far as possible
            double lo = 0, hi = 1;
            for (int i = 0; i < 6; i++)
            {
                double mid = 0.5 * (lo + hi);
                if (Hit(lx + dx * mid, lz + dz * mid, hx, hz)) hi = mid; else lo = mid;
            }
            lx += dx * lo; lz += dz * lo;
            double rem = 1 - lo;
            bool xb = Hit(lx + dx * rem, lz, hx, hz);
            bool zb = Hit(lx, lz + dz * rem, hx, hz);
            overlapMove = false;
            double before = Math.Sqrt(vx * vx + vz * vz);
            if (!xb && !zb)
            {
                // outside corner: keep the larger component
                if (Math.Abs(dx) >= Math.Abs(dz)) { lx += dx * rem; vz = 0; } else { lz += dz * rem; vx = 0; }
            }
            else
            {
                if (xb) vx = 0; else lx += dx * rem;
                if (zb) vz = 0; else lz += dz * rem;
            }
            double after = Math.Sqrt(vx * vx + vz * vz);
            double impact = before - after;
            if (impact > 0.5 && impact > Events.WallImpact) Events.WallImpact = (float)impact;

            if (groundMode)
            {
                double ratio = before > 1e-9 ? after / before : 0;
                if (ratio < 0.2 || after < 0.05)
                {
                    jammed = true; jamX = lx; jamZ = lz;
                    if (BlockedAt(lx + 0.05 * hx, lz + 0.05 * hz, hx, hz) && BlockedAt(lx - 0.05 * hx, lz - 0.05 * hz, hx, hz)) HeavedOut(h, hx, hz);
                    vx = vz = 0; vs = vw = 0; // head on: stop, never bounce back
                    return;
                }
                double slide = Math.Atan2(vx, vz);
                if (vs < 0) slide += Math.PI;
                double yawPrev = yaw;
                yaw += BikeState.WrapPi(slide - yaw) * Math.Min(1, h * t.WallDeflectRate);
                WrapYaw();
                KeepTurnOutOfWalls(yawPrev);
                double keep = 1 - (1 - ratio) * Math.Min(1, h * t.WallSlideFriction);
                vx *= keep; vz *= keep;
                UpdateDerived();
            }
        }

        // ================================================================== frames

        void WrapYaw()
        {
            if (yaw >= 2 * Math.PI) yaw -= 2 * Math.PI;
            else if (yaw < 0) yaw += 2 * Math.PI;
        }

        /// <summary>Along-surface speed and lateral speed (derived, for the engine model and outputs) from the velocity.</summary>
        void UpdateDerived()
        {
            double fx = Math.Sin(yaw), fz = Math.Cos(yaw);
            double ca = 1 / Math.Sqrt(1 + supportSlope * supportSlope);
            vs = (vx * fx + vz * fz) / ca;
            vw = vx * fz - vz * fx;
        }

        // ================================================================== 0.302: momentum climbing, adhesion, hang time

        static double Smoothstep(double e) => e <= 0 ? 0 : e >= 1 ? 1 : e * e * (3 - 2 * e);

        /// <summary>
        /// Step height in force: StepHeight at walking pace, MomentumStepHeight at MomentumStepFullSpeed (smooth in the
        /// speed). It follows the speed quickly upwards and slowly downwards, so a bike that bleeds speed halfway up a
        /// tall step does not have that step turn into a wall under its wheels. Never more than the terrain reports
        /// (ITerrain.ReachUp: anything solid there is a wall anyway).
        /// </summary>
        void UpdateStepHeight(double h)
        {
            SimTuning t = Tuning;
            double baseH = t.StepHeight, maxH = Math.Max(baseH, t.MomentumStepHeight);
            maxH = Math.Min(maxH, Math.Max(baseH, Surface.Terrain.ReachUp - 0.3));
            double target = stepEff;
            if (groundMode)
            {
                double v0 = t.MomentumStepMinSpeed, v1 = Math.Max(v0 + 1, t.MomentumStepFullSpeed);
                double hs = Math.Sqrt(vx * vx + vz * vz);
                target = baseH + (maxH - baseH) * Smoothstep((hs - v0) / (v1 - v0));
            }
            double tau = target > stepEff ? 0.12 : 0.6;
            stepEff += (target - stepEff) * (1 - Math.Exp(-h / tau));
            if (stepEff < baseH) stepEff = baseH;
            if (stepEff > maxH) stepEff = maxH;
            Surface.StepHeight = stepEff;
        }

        /// <summary>Ground adhesion multiplier at the current speed: full when slow, fading to 1 (off) at speed.</summary>
        double AdhesionNow()
        {
            SimTuning t = Tuning;
            if (t.GroundAdhesion <= 1) return 1;
            double v0 = t.AdhesionFadeStartSpeed, v1 = Math.Max(v0 + 1, t.AdhesionFadeEndSpeed);
            double hs = Math.Sqrt(vx * vx + vz * vz);
            return 1 + (t.GroundAdhesion - 1) * (1 - Smoothstep((hs - v0) / (v1 - v0)));
        }

        /// <summary>
        /// Gravity scale in real air (hang time): HangGravityScale near the apex (|vy| below HangSpeedBand), back to 1
        /// on the way up, FallGravityScale once falling fast. Smooth in vy. 1 on the ground, in brief skips, and in water.
        /// </summary>
        double AirGravityScale()
        {
            SimTuning t = Tuning;
            if (groundMode || airTime < 0.06 || submerged > 0 || SkimActive) return 1;
            double band = Math.Max(0.5, t.HangSpeedBand);
            double a = Math.Abs(vy) / band;
            double hang = t.HangGravityScale + (1 - t.HangGravityScale) * Smoothstep(a);
            if (vy < 0) hang += (t.FallGravityScale - 1) * Smoothstep(a - 1);
            return hang;
        }

        // ================================================================== rider line, lean

        void Followers(double h)
        {
            SimTuning t = Tuning;
            // Rider / camera line (round 3). It CARRIES the chassis motion: the target is the chassis wheel line y
            // itself (with the suspension's compression and rebound, so G-outs dip it and crests release it), followed
            // by a fast (SeatFrequency) motion-limited controller that only takes the edge off what is left of block
            // quantisation and of hard stops: acceleration clamped to SeatMaxAccel (105 b/s² = 1.75 b/s per 60 Hz
            // tick), changed at most SeatMaxJerk per second, integrated in the substeps, so SeatY has a continuous
            // velocity BY CONSTRUCTION (no single-tick velocity jump above 2 b/s, whatever the chassis does). It brakes
            // on a curve (v^2 = 2 a d) towards the target and towards the ground line under the bike, and starts
            // braking a descent onto the ground ahead early enough (RequiredUpAccel), so it does not sink into the
            // terrain at landings.
            double floorY = Share(0) * g[0] + Share(1) * g[1] - t.SeatFloorMargin;
            double target = y;
            if (!haveSeatRef) { seatFloorPrev = floorY; haveSeatRef = true; }
            double kv = 1 - Math.Exp(-h / 0.03);
            seatTargetV = vy;
            seatFloorV += (Math.Max(-60, Math.Min(60, (floorY - seatFloorPrev) / h)) - seatFloorV) * kv;
            seatFloorPrev = floorY;

            double A = Math.Max(1, t.SeatMaxAccel), J = Math.Max(1, t.SeatMaxJerk), Ab = 0.5 * A;
            double k = 2 * Math.PI * Math.Max(0.1, t.SeatFrequency) / Math.Sqrt(2);
            double e = target - seatS, ae = Math.Abs(e);
            double vd = seatTargetV + Math.Sign(e) * Math.Min(k * ae, Math.Sqrt(2 * Ab * ae));
            double above = seatS - floorY;
            if (above > 0) vd = Math.Max(vd, seatFloorV - Math.Sqrt(2 * Ab * above));
            else vd = Math.Max(vd, seatFloorV - k * above);
            DebugSeatTarget = target; DebugSeatNeed = rawSeatNeed;
            double ad = 2 * k * (vd - seatV);
            // ground ahead (in the air: the landing): only binds when even coasting would not clear it (re-evaluated
            // every substep).
            // On the ground the chassis itself follows the terrain and the line follows the chassis, unless the ground
            // ahead rises faster than the line could ever follow (a ramp foot hit at boost): then it starts early.
            double needOn = groundMode ? 0.9 * A : t.SeatNeedThreshold * Ab;
            if (rawSeatNeed > needOn && ad < rawSeatNeed) ad = rawSeatNeed;
            // more than 0.5 below the ground line (a hard hit the line could not anticipate) or near its safety limit, the bound
            // rises smoothly to SeatEmergencyAccel, still below one 1.5 b/s velocity step per 60 Hz tick
            double lim = Math.Max(0.5, t.SeatMaxOffset);
            double urg = Math.Max((floorY - seatS - 0.5) / 0.5, (Math.Abs(seatS - y) - (lim - 2.5)) / 1.5);
            double Ae = Math.Max(A, t.SeatEmergencyAccel);
            double Aeff = urg <= 0 ? A : urg >= 1 ? Ae : A + (Ae - A) * urg;
            if (ad > Aeff) ad = Aeff; else if (ad < -Aeff) ad = -Aeff;
            double dj = J * h;
            seatA += Math.Max(-dj, Math.Min(dj, ad - seatA));
            seatV += seatA * h;
            seatS += seatV * h;
            // last-resort safety (teleports, absurd tunings): never further than SeatMaxOffset from the chassis
            if (seatS > y + lim) { seatS = y + lim; seatV = Math.Min(seatV, vy); seatA = 0; }
            if (seatS < y - lim) { seatS = y - lim; seatV = Math.Max(seatV, vy); seatA = 0; }
            seatY = seatS;

            CritDamp(ref seatPitch, ref seatPitchRate, pitch, t.SeatPitchResponse, h);
            engineLoad += (engineLoadTarget - engineLoad) * (1 - Math.Exp(-h / 0.12));

            double hsp = Math.Sqrt(vx * vx + vz * vz);
            double maxLean = t.MaxLeanDegrees * Math.PI / 180;
            double leanTarget = Math.Atan(hsp * yawRateCmd / Math.Max(1, t.Gravity));
            if (!groundMode) leanTarget *= 0.5;
            leanTarget = Math.Max(-maxLean, Math.Min(maxLean, leanTarget)) * t.LeanFactor;
            // a quad sits on the side slope (ground rising to the left tilts the body to the right); not in the air
            if (t.CrossSlopeTilt != 0 && groundMode)
                leanTarget -= t.CrossSlopeTilt * Math.Max(-0.6, Math.Min(0.6, crossSlope));
            CritDamp(ref lean, ref leanRate, leanTarget, t.LeanResponse, h);
        }

        /// <summary>Exact step of a critically damped follower towards a constant target (unconditionally stable).</summary>
        static void CritDamp(ref double x, ref double v, double target, double w, double h)
        {
            double e = x - target;
            double ex = Math.Exp(-w * h);
            double ne = (e + (v + w * e) * h) * ex;
            double nv = (v - w * (v + w * e) * h) * ex;
            x = target + ne; v = nv;
        }

        // ================================================================== publish

        void Publish()
        {
            SimTuning t = Tuning;
            double sag = Sag, sinP = Math.Sin(pitch);
            BikeState s;
            s.X = Surface.OriginX + lx; s.Y = y; s.Z = Surface.OriginZ + lz;
            s.Yaw = (float)yaw; s.Pitch = (float)pitch; s.Lean = (float)lean; s.SlipAngle = (float)slipAngle;
            s.SeatY = seatY; s.SeatPitch = (float)seatPitch;
            double cf = comp[0], cr = comp[1]; // as seen by the springs in the last substep
            s.CompFront = (float)Math.Max(0, Math.Min(t.SuspensionTravel, cf + sag));
            s.CompRear = (float)Math.Max(0, Math.Min(t.SuspensionTravel, cr + sag));
            double planing = Planing;
            for (int i = 0; i < 2; i++)
            {
                if (!rawValid) { pubG[i] = g[i]; continue; }
                double sink = props[i].Sink * planing, v = (i == 0 ? rawF : rawR) - sink;
                double cap = RiseCap(i, lastSubH);
                if (v > cap)
                {
                    // same rule as in EvaluateGround: the limiter never holds G below the never-sink floor
                    double off = i == 0 ? rawOffF : rawOffR;
                    v = Math.Max(cap, Surface.Guard(lx + rawDx * off, lz + rawDz * off, rawDx, rawDz, 0.3) - sink);
                }
                pubG[i] = v;
            }
            s.WheelFrontY = Math.Max(pubG[0], y + Arm(0) * sinP - sag);
            s.WheelRearY = Math.Max(pubG[1], y + Arm(1) * sinP - sag);
            s.Speed = (float)(groundMode ? vs : vx * Math.Sin(yaw) + vz * Math.Cos(yaw));
            s.VelX = (float)vx; s.VelY = (float)vy; s.VelZ = (float)vz;
            s.CrossSlope = (float)crossSlope;
            s.Steer = t.SteerLock > 0 ? (float)Math.Max(-1, Math.Min(1, wheelAngle / BikeState.DrawnLock)) : steer; s.Throttle = throttle; s.JumpCharge = jumpCharge;
            s.RearSlip = (float)rearSlip;
            s.EngineLoad = (float)engineLoad;
            SurfaceProps p = props[1];
            SurfaceProps pf = props[0];
            p.Grip = 0.5f * (p.Grip + pf.Grip); p.Drag = 0.5f * (p.Drag + pf.Drag);
            p.Sink = 0.5f * (p.Sink + pf.Sink); p.Roughness = 0.5f * (p.Roughness + pf.Roughness);
            s.Surface = p;
            s.Boosting = boosting;
            s.Braking = braking;
            s.OnGround = groundMode && (force[0] > 0 || force[1] > 0);
            s.OnWater = onWater;
            s.Skimming = SkimActive;
            s.InDeepWater = inDeepWater;
            s.WaterDepth = (float)waterDepthAtBike;
            s.Airborne = !groundMode;
            s.UnloadedAhead = unloadedAhead;
            s.AtRest = atRest;
            s.Fold = t.TowLength > 0 ? (float)fold : float.NaN;
            Cur = s;
        }
    }
}
