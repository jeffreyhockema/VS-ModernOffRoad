using System;

namespace DirtBike.Sim
{
    /// <summary>
    /// The bulldozer's way of driving (SimTuning.Tracked): two rigid tracks instead of sprung wheels. It shares the state, the
    /// collision footprint, the water and the published <see cref="BikeState"/> with the ride model of the other vehicles,
    /// so hosts, seats, camera and sounds do not know the difference; everything between input and pose is its own:
    ///   - each track is a rigid beam that lies on the highest points of the ground under it (the upper hull at its middle),
    ///     so it bridges gaps, tips over edges and climbs a half slab without a bump;
    ///   - A / D turn it, also on the spot;
    ///   - what the blade holds it back with (<see cref="BladeDrag"/>) lowers the speed it can keep, down to a crawl but
    ///     never to nothing: heavy, but it always gets moving again.
    /// </summary>
    public sealed partial class BikeSim
    {
        /// <summary>Set by the host every tick: the dirt on the blade and the cut in front of it, 0 = nothing, 1 = as much as the engine can push at all.</summary>
        public float BladeDrag;
        /// <summary>Set by the host: the blade is up and empty, so it may run in its road gear.</summary>
        public bool RoadGear;
        /// <summary>Would the blade stand in something it cannot dig with the machine there (world x, z, yaw)? Null = no blade.</summary>
        public Func<double, double, double, bool> BladeHits;
        /// <summary>The blade was held up by something in this tick.</summary>
        public bool BladeBlocked { get; private set; }
        /// <summary>Loose dirt on a world column (blocks above its solid ground), null = none.</summary>
        public Func<int, int, double> LooseTop;

        double trackLoad;
        const int TrackPoints = 5;
        readonly double[] trackH = new double[TrackPoints];

        /// <summary>0..1: how hard the blade works (smoothed).</summary>
        public double TrackLoad => trackLoad;

        double CrawlerGround(double x, double z, out bool known)
        {
            ColumnInfo c = Surface.Column(x, z, y + 0.3);
            known = c.Loaded && !c.Wall;
            if (!known) return y;   // a wall beside or ahead says nothing about the height; the footprint keeps out of it
            double top = c.HasFloor ? c.FloorY : y - 4;
            if (LooseTop != null) top += LooseTop(Surface.OriginX + (int)Math.Floor(x), Surface.OriginZ + (int)Math.Floor(z));
            // what is much higher than a step is not under the track yet, it is in front of it
            return Math.Min(top, y + Tuning.StepHeight + 0.3);
        }

        /// <summary>How one track lies: its height at the middle and its slope (rise per block forwards).</summary>
        void TrackRest(double side, double hx, double hz, double keep, out double mid, out double slope)
        {
            SimTuning t = Tuning;
            double sx = hz * side, sz = -hx * side, front = t.WheelFront, rear = t.WheelRear;
            for (int i = 0; i < TrackPoints; i++)
            {
                double a = rear + (front - rear) * i / (TrackPoints - 1), sum = 0; int n = 0;
                // three readings around each point: an edge comes under the track over 0.7 blocks instead of at once
                for (int k = -1; k <= 1; k++)
                {
                    double at = a + 0.35 * k, h = CrawlerGround(lx + hx * at + sx, lz + hz * at + sz, out bool known);
                    if (known) { sum += h; n++; }
                }
                trackH[i] = n > 0 ? sum / n : y;
            }
            // the beam's middle rests on the upper hull of the points there
            double span = front - rear;
            mid = double.NegativeInfinity;
            for (int i = 0; i < TrackPoints; i++)
            {
                double xi = rear + span * i / (TrackPoints - 1);
                if (Math.Abs(xi) < 1e-6) { mid = Math.Max(mid, trackH[i]); continue; }
                if (xi > 0) continue;
                for (int j = i + 1; j < TrackPoints; j++)
                {
                    double xj = rear + span * j / (TrackPoints - 1);
                    if (xj <= 0) continue;
                    mid = Math.Max(mid, trackH[i] + (trackH[j] - trackH[i]) * -xi / (xj - xi));
                }
            }
            double lo = -1.2, hi = 1.2;
            for (int i = 0; i < TrackPoints; i++)
            {
                double xi = rear + span * i / (TrackPoints - 1);
                if (xi > 1e-6) lo = Math.Max(lo, (trackH[i] - mid) / xi);
                else if (xi < -1e-6) hi = Math.Min(hi, (trackH[i] - mid) / xi);
            }
            if (lo > hi) lo = hi = 0.5 * (lo + hi);
            slope = Math.Max(lo, Math.Min(hi, keep));   // on an edge it stays as it is until the ground tips it
        }

        void CrawlerRest(out double restY, out double restPitch, out double restLean)
        {
            double hx = Math.Sin(yaw), hz = Math.Cos(yaw), w = Math.Max(0.3, Tuning.TrackHalf), keep = Math.Tan(pitch);
            TrackRest(w, hx, hz, keep, out double left, out double sl);
            TrackRest(-w, hx, hz, keep, out double right, out double sr);
            restY = 0.5 * (left + right);
            restPitch = Math.Atan(0.5 * (sl + sr));
            restLean = Math.Max(-0.45, Math.Min(0.45, Math.Atan((right - left) / (2 * w))));
            crossSlope = -restLean;
        }

        /// <summary>After a Reset: down on its tracks, or in the air as it was handed over.</summary>
        void CrawlerPlace(bool snap)
        {
            pitch = lean = trackLoad = 0;
            // twice: the height decides what counts as ground
            for (int i = 0; i < 2; i++)
            {
                CrawlerRest(out double ry, out double rp, out double rl);
                groundMode = snap && ry > y - 2 && ry < y + Tuning.StepHeight + 0.3 || Math.Abs(ry - y) < 0.05;
                if (!groundMode) break;
                y = ry; pitch = rp; lean = rl;
            }
            CrawlerWheels();
            seatY = seatS = y; seatPitch = pitch; haveSeatRef = false;
        }

        bool Hits(double atYaw) => BladeHits != null && BladeHits(Surface.OriginX + lx, Surface.OriginZ + lz, atYaw);

        void CrawlerWheels()
        {
            double sinP = Math.Sin(pitch);
            g[0] = y + Arm(0) * sinP; g[1] = y + Arm(1) * sinP;
            comp[0] = comp[1] = 0;
            force[0] = force[1] = groundMode ? 0.5 * Tuning.Gravity : 0;
            rawValid = false;
        }

        void CrawlerTick(float dt, in BikeInput input)
        {
            SimTuning t = Tuning;
            Surface.StepHeight = t.StepHeight;
            if (atRest)
            {
                if (input.Any) atRest = false;
                else
                {
                    restCheck += dt;
                    if (restCheck >= 0.5)
                    {
                        restCheck = 0;
                        CrawlerRest(out double ry, out _, out _);
                        if (Math.Abs(ry - y) > 0.02) { atRest = false; restTimer = 0; }
                    }
                    if (atRest) { LastSubsteps = 0; Rotate(); return; }
                }
            }

            float steerTarget = (input.Left ? 1f : 0f) - (input.Right ? 1f : 0f);
            steer += (steerTarget - steer) * (float)(1 - Math.Exp(-dt * t.SteerResponsiveness));
            bool drive = input.Forward != input.Backward;
            throttle += ((drive || steerTarget != 0 ? 1f : 0f) - throttle) * (float)(1 - Math.Exp(-dt * 4));
            boosting = false;
            braking = !drive && Math.Abs(vs) > 0.3 || input.Backward && vs > 0.3 || input.Forward && vs < -0.3;
            LookAhead();
            BladeBlocked = false;

            int n = Math.Max(1, Math.Min(t.MaxSubsteps, (int)Math.Ceiling(Math.Max(dt / t.MaxSubstepDt, Math.Max(Math.Abs(vs), Math.Abs(vy)) * dt / 0.15) - 1e-9)));
            double h = dt / (double)n;
            for (int i = 0; i < n; i++) CrawlerSubstep(h, input, drive);
            LastSubsteps = n;

            bool still = !input.Any && groundMode && Math.Abs(vs) < t.RestSpeed && Math.Abs(vy) < t.RestSpeed && Math.Abs(pitchRate) < t.RestSpeed
                && Math.Abs(leanRate) < t.RestSpeed && Math.Abs(yawRate) < 0.01 && Math.Abs(seatV) < t.RestSpeed;
            restTimer = still ? restTimer + dt : 0;
            if (restTimer >= t.RestTime)
            {
                atRest = true; restCheck = 0;
                vx = vz = vy = vs = vw = 0; pitchRate = leanRate = seatV = seatPitchRate = yawRate = 0; rearSlip = 0;
            }

            if (Math.Abs(lx) > 32 || Math.Abs(lz) > 32)
            {
                int sx = (int)Math.Floor(lx), sz = (int)Math.Floor(lz);
                Surface.ShiftOrigin(sx, sz);
                lx -= sx; lz -= sz; jamX -= sx; jamZ -= sz;
            }
            CrawlerWheels();
            Rotate();
        }

        void CrawlerSubstep(double h, in BikeInput input, bool drive)
        {
            SimTuning t = Tuning;
            double hx = Math.Sin(yaw), hz = Math.Cos(yaw);

            // ---- what it stands on
            CrawlerRest(out double restY, out double restPitch, out double restLean);
            ColumnInfo under = Surface.Column(lx, lz, y + 0.3);
            for (int i = 0; i < 2; i++)
            {
                SurfaceProps p = Surface.Props(lx + hx * Arm(i), lz + hz * Arm(i), out water[i], out wheelDepth[i]);
                props[i] = BlendProps(props[i], p, (float)(1 - Math.Exp(-h / Math.Max(1e-3, t.SurfaceBlendTime))));
            }
            double grip = Math.Max(t.MinGrip, 0.5 * (props[0].Grip + props[1].Grip));

            bool was = groundMode;
            if (y - restY > 0.3) groundMode = false;
            else if (y - restY < 0.02) groundMode = true;
            if (groundMode)
            {
                if (!was && vy < -2) Events.LandImpact = Math.Max(Events.LandImpact, (float)-vy);
                // thirty tonnes settle, they do not hop: up and down at a bounded pace, quicker the faster it drives
                double before = y, d = restY - y, pace = 1.6 + 1.1 * Math.Abs(vs);
                y += Math.Max(-pace * h * 1.5, Math.Min(pace * h, d * (1 - Math.Exp(-h * 14))));
                vy = (y - before) / h;
                airTime = 0;
                CritDamp(ref pitch, ref pitchRate, restPitch, t.TrackSettle, h);
                CritDamp(ref lean, ref leanRate, restLean, t.TrackSettle, h);
            }
            else
            {
                airTime += h;
                vy = Math.Max(-t.MaxFallSpeed, vy - t.Gravity * h);
                y += vy * h;
                if (y < restY) { if (vy < -2) Events.LandImpact = Math.Max(Events.LandImpact, (float)-vy); y = restY; vy = 0; groundMode = true; }
                CritDamp(ref pitch, ref pitchRate, Math.Max(-0.6, Math.Min(0.6, restPitch)), 3, h);
                CritDamp(ref lean, ref leanRate, 0.5 * restLean, 3, h);
            }
            CrawlerWheels();
            Water(h, under);
            onWater = (water[0] + water[1]) > 1.0f;

            // ---- turning: one track faster than the other, on the spot against each other
            double drag = Math.Max(0, Math.Min(1.5, BladeDrag));
            trackLoad += (Math.Min(1, drag) - trackLoad) * (1 - Math.Exp(-h / 0.2));
            double can = groundMode && !inDeepWater ? Math.Min(1, grip) : 0;
            double turn = steer * t.TurnRateLowSpeed * can * (1 - 0.55 * trackLoad);
            yawRate += (turn - yawRate) * (1 - Math.Exp(-h / 0.18));
            double yawBefore = yaw, xBefore = lx, zBefore = lz;
            yaw += yawRate * h;
            WrapYaw();
            KeepTurnOutOfWalls(yawBefore);
            if (yaw != yawBefore && Hits(yaw) && !Hits(yawBefore)) { yaw = yawBefore; yawRate = 0; BladeBlocked = true; }
            hx = Math.Sin(yaw); hz = Math.Cos(yaw);

            // ---- driving
            double grade = Math.Tan(pitch), sinG = Math.Sin(pitch);
            double top = RoadGear ? t.MaxSpeed : Math.Min(t.MaxSpeed, t.WorkSpeed);
            double want = !drive || inDeepWater ? 0 : input.Forward ? top : -Math.Min(ReverseLimit, t.MaxSpeed);
            if (want > 0)
            {
                want *= 1 - 0.88 * Smoothstep(Math.Min(1, drag));   // nearly stalls under a load that is too much, never quite
                if (RoadCap < want) want = Math.Max(0, RoadCap);
            }
            double uphill = Math.Sign(want) * sinG;
            if (uphill > 0) want *= Math.Max(0.25, 1 - 1.1 * uphill);
            if (unloadedAhead && want * vs >= 0) want *= 0.3;
            want /= 1 + 0.08 * 0.5 * (props[0].Drag + props[1].Drag);
            want *= 1 - 0.35 * Math.Abs(steer) * (Math.Abs(vs) > 0.5 ? 1 : 0);
            if (groundMode)
            {
                bool slower = Math.Abs(want) < Math.Abs(vs) || want * vs < 0;
                double a = slower ? t.BrakeDeceleration * (1 + 2 * Math.Min(1, drag)) : t.Acceleration * can * (1 - 0.6 * trackLoad);
                vs += Math.Max(-a * h, Math.Min(a * h, want - vs));
                double ca = Math.Cos(pitch);
                vx = hx * vs * ca; vz = hz * vs * ca; vw = 0;
            }
            else vs = vx * hx + vz * hz;

            double slipWant = groundMode && want != 0 ? Math.Max(0, trackLoad - 0.45) * 1.1 + Math.Max(0, 0.6 - grip) : BladeBlocked && input.Forward ? 0.5 : 0;
            rearSlip += (Math.Min(1, slipWant) - rearSlip) * (1 - Math.Exp(-h / 0.25));
            engineLoadTarget = !drive && Math.Abs(steer) < 0.1 ? 0 : Math.Min(1, 0.2 + 0.8 * trackLoad + Math.Max(0, uphill) + 0.15 * Math.Abs(steer));
            engineLoad += (engineLoadTarget - engineLoad) * (1 - Math.Exp(-h / 0.25));

            if (vs > 0 && BladeHits != null)
            {
                double wx = Surface.OriginX + lx + vx * h, wz = Surface.OriginZ + lz + vz * h;
                if (BladeHits(wx + hx * 0.05, wz + hz * 0.05, yaw)) { if (vs > 1.5) Events.WallImpact = Math.Max(Events.WallImpact, (float)vs); vs = vx = vz = 0; BladeBlocked = true; }
            }
            Move(h);
            if (groundMode) vs = Math.Sign(vs) * Math.Min(Math.Abs(vs), Math.Sqrt(vx * vx + vz * vz) / Math.Max(0.3, Math.Cos(pitch)));
            if (t.TowLength > 0) PullTrailer(xBefore, zBefore, yawBefore);

            // ---- the seat: on springs of its own, a little behind the machine
            CritDamp(ref seatS, ref seatV, y, t.SeatPitchResponse, h);
            if (Math.Abs(seatS - y) > 0.5) seatS = y + 0.5 * Math.Sign(seatS - y);
            seatY = seatS;
            CritDamp(ref seatPitch, ref seatPitchRate, pitch, t.SeatPitchResponse, h);
            slipAngle = 0; supportSlope = grade; chord = tanSlope = grade; surfSpeed = Math.Abs(vs); wheelAngle = steer * BikeState.DrawnLock;
        }
    }
}
