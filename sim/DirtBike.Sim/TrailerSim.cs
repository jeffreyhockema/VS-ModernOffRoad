using System;

namespace DirtBike.Sim
{
    /// <summary>
    /// A single-axle trailer behind a vehicle. Not a force model: the axle follows the tow ball the way a rolling wheel has to
    /// (no sideways slip), the wheels ride on the ground under them, and the pitch is whatever puts the coupler on the ball.
    /// The result depends on the ball's path alone and forgets old errors while it rolls, so the server and every client can
    /// run their own copy from the tow vehicle's position and agree without sending more than which vehicle pulls it.
    ///
    /// Pushed backwards the same wheels make small differences grow instead of forgetting them, so there the copies would drift
    /// apart. The angle to the vehicle therefore comes from the one who simulates the vehicle (BikeSim.PullTrailer, sent along
    /// with the vehicle's position); this works out everything else. Without that angle it helps itself forwards as described
    /// and straightens out backwards.
    ///
    /// Conventions as in BikeSim: heading (sin yaw, cos yaw), left of it (cos yaw, -sin yaw), positive pitch = nose up,
    /// positive lean = left side down.
    /// </summary>
    public sealed class TrailerSim
    {
        // ---- geometry, blocks
        /// <summary>Axle to coupler.</summary>
        public double Length = 1.85;
        /// <summary>Coupler height above the wheel bottoms when the trailer stands level.</summary>
        public double CouplerHeight = 0.375;
        public double WheelRadius = 0.325;
        public double HalfTrack = 0.65;
        /// <summary>The wheels stand under a body this far to the left of the line behind the coupler (a harvester that runs beside the tractor).</summary>
        public double Side;
        /// <summary>Where the stand touches the ground, ahead of the axle.</summary>
        public double StandArm = 1.4;

        // ---- feel
        public double Gravity = 22;
        /// <summary>Largest angle between the vehicle and the trailer (further would put the body into the vehicle).</summary>
        public double MaxFold = 62 * Math.PI / 180;
        public double MaxPitch = 48 * Math.PI / 180;
        const double StandPitch = 32 * Math.PI / 180;
        public double MaxLean = 20 * Math.PI / 180;
        /// <summary>A jump of the ball further than this in one step is a teleport, not a drive.</summary>
        public const double TeleportDistance = 8;
        const double SubstepTravel = 0.2;
        const double BounceFrequency = 3.2, BounceDamping = 0.35, BounceTravel = 0.1;
        /// <summary>From this speed the wheels plane across water instead of running on the bed (as BikeSim's SkimMinSpeed).</summary>
        const double SkimSpeed = 30;

        // ---- state
        /// <summary>Point on the ground between the wheels.</summary>
        public double X, Y, Z;
        public double Yaw, Pitch, Lean;
        public double VelY;
        /// <summary>Along the heading, blocks/s (negative: pushed backwards).</summary>
        public double Speed;
        /// <summary>The body on its springs against the wheels, blocks.</summary>
        public double Bounce;
        public bool Airborne;
        /// <summary>Length of the way rolled, signed (turns the drawn wheels).</summary>
        public double Rolled;
        /// <summary>Hardest touchdown since somebody set it back to 0, blocks/s.</summary>
        public double Impact;
        /// <summary>Nothing has moved for a while (only <see cref="Stand"/> sets it).</summary>
        public bool Settled { get; private set; }

        readonly ITerrain terrain;
        bool hitched;
        double ballX, ballY, ballZ, towYaw, bounceVel, restTime, given = double.NaN;

        public TrailerSim(ITerrain terrain) { this.terrain = terrain; }

        /// <summary>Puts it somewhere; the next <see cref="Follow"/> starts from this heading.</summary>
        public void Place(double x, double y, double z, double yaw, double pitch = 0, double lean = 0)
        {
            X = x; Y = y; Z = z; Yaw = yaw; Pitch = pitch; Lean = lean;
            Release();
            Wake();
        }

        /// <summary>Forgets the ball (unhitched).</summary>
        public void Release()
        {
            hitched = false;
            VelY = Speed = Bounce = bounceVel = 0;
            Wake();
        }

        public void Wake() { Settled = false; restTime = 0; }

        /// <summary>Straight behind the ball, on the ground there.</summary>
        void PlaceBehind(double bx, double by, double bz, double yaw)
        {
            Yaw = yaw; Pitch = Lean = 0; VelY = Speed = Bounce = bounceVel = 0;
            X = bx - Math.Sin(yaw) * Length; Z = bz - Math.Cos(yaw) * Length; Y = by - CouplerHeight;
            double g = Ground(X, Z, Math.Sin(yaw), Math.Cos(yaw), Y, 0.45, false);
            if (!double.IsNaN(g)) Y = g;
        }

        // ================================================================== hitched

        /// <summary>One step with the tow ball at its new place. <paramref name="vehicleYaw"/>: heading of the tow vehicle; <paramref name="fold"/>: its angle to the trailer (BikeState.Fold), NaN = not known.</summary>
        public void Follow(double bx, double by, double bz, double vehicleYaw, double dt, double fold = double.NaN)
        {
            if (!(dt > 0)) return;
            Wake();
            terrain.BeginTick();
            double dx = bx - ballX, dy = by - ballY, dz = bz - ballZ, dYaw = Wrap(vehicleYaw - towYaw);
            double d = Math.Sqrt(dx * dx + dz * dz);
            if (!hitched) { d = dx = dy = dz = dYaw = 0; hitched = true; ballX = bx; ballY = by; ballZ = bz; towYaw = vehicleYaw; }
            else if (d > TeleportDistance || Math.Abs(dy) > TeleportDistance)
            {
                PlaceBehind(bx, by, bz, double.IsNaN(fold) ? vehicleYaw : vehicleYaw - fold);
                d = dx = dy = dz = dYaw = 0;
                ballX = bx; ballY = by; ballZ = bz; towYaw = vehicleYaw;
            }
            int n = (int)Math.Ceiling(Math.Max(d / SubstepTravel, Math.Max(Math.Abs(dYaw) / 0.1, dt / 0.02)));
            n = n < 1 ? 1 : n > 60 ? 60 : n;
            double h = dt / n, x0 = ballX, y0 = ballY, z0 = ballZ, yaw0 = towYaw;
            for (int i = 1; i <= n; i++)
            {
                double k = (double)i / n;
                given = double.IsNaN(fold) ? double.NaN : Yaw + Wrap(vehicleYaw - fold - Yaw) / (n - i + 1);
                Step(x0 + dx * k, y0 + dy * k, z0 + dz * k, yaw0 + dYaw * k, h);
            }
            ballX = bx; ballY = by; ballZ = bz; towYaw = vehicleYaw;
        }

        void Step(double bx, double by, double bz, double vehicleYaw, double h)
        {
            double fx = Math.Sin(Yaw), fz = Math.Cos(Yaw);
            double dx = bx - ballX, dz = bz - ballZ;
            double along = dx * fx + dz * fz, left = dx * fz - dz * fx;
            double reach = Math.Max(0.3, HorizontalReach());

            // ---- heading
            if (!double.IsNaN(given)) Yaw = given;
            else
            {
                double turn = Math.Atan2(left, reach + Math.Max(along, -0.5 * reach));
                double fold = Wrap(vehicleYaw - Yaw);
                if (along < 0)
                {
                    if (turn * fold < 0) turn = 0;      // what would fold it up
                    turn += fold * (1 - Math.Exp(1.8 * along / Length));
                }
                Yaw += turn;
                fold = Wrap(vehicleYaw - Yaw);
                if (Math.Abs(fold) > MaxFold) Yaw = vehicleYaw - Math.Sign(fold) * MaxFold;
            }
            Yaw = Wrap(Yaw);
            fx = Math.Sin(Yaw); fz = Math.Cos(Yaw);

            double v = along / h;
            Speed += (v - Speed) * (1 - Math.Exp(-h * 25));
            Rolled += along;
            X = bx - fx * reach; Z = bz - fz * reach;

            // ---- height: the wheels are on the ground or fall towards it, and the coupler stays on the ball
            double fast = Math.Abs(Speed), ballLine = by - CouplerHeight, ballVel = (by - ballY) / h;
            double radius = Math.Min(2.4, 0.6 + 0.07 * fast);
            Wheels(fx, fz, Math.Max(Y, ballLine), radius, by > 0 && fast > SkimSpeed, out double gl, out double gr);
            double ground = 0.5 * (gl + gr);
            bool known = !double.IsNaN(ground);
            double y0 = Y, fallen = VelY;
            if (!known) { Y += Clamp(ballLine - Y, -6 * h, 6 * h); VelY = 0; Airborne = false; }
            else
            {
                double climb = (4 + 1.5 * fast) * h;        // a wheel takes a moment to get up a step it meets sideways
                if (ground >= Y - 1e-9) { Y = Math.Min(ground, Y + climb); Land(y0, h, ballVel, fast); }
                else if (!Airborne && ground > Y - 0.3 && VelY < 1.5 + 0.1 * fast) { Y = Math.Max(ground, Y - climb); Land(y0, h, ballVel, fast); }
                else
                {
                    Airborne = true;
                    VelY -= Gravity * h;
                    Y += VelY * h;
                    if (Y <= ground) { Impact = Math.Max(Impact, -VelY); Y = ground; Land(y0, h, ballVel, fast); }
                }
            }
            double drop = Length * Math.Sin(MaxPitch);
            double yc = Clamp(Y, ballLine - drop, ballLine + drop);
            if (yc != Y) { VelY = ballVel; Y = yc; }

            // ---- body on its springs
            double w = 2 * Math.PI * BounceFrequency;
            bounceVel -= Clamp(VelY - fallen, -3, 3) * 0.5;
            bounceVel += (-w * w * Bounce - 2 * BounceDamping * w * bounceVel) * h;
            Bounce += bounceVel * h;
            if (Math.Abs(Bounce) > BounceTravel) { Bounce = Math.Sign(Bounce) * BounceTravel; bounceVel = 0; }

            LeanTo(known && !Airborne ? Math.Atan2(gr - gl, 2 * HalfTrack) : Lean, 10, h);
            Pitch = PitchFor(by - Y - Bounce);
            reach = HorizontalReach();
            X = bx - fx * reach; Z = bz - fz * reach;
            ballX = bx; ballY = by; ballZ = bz;
        }

        /// <summary>The wheels touched down or rolled on: the speed they carry over a lip is never more than what the vehicle itself does.</summary>
        void Land(double before, double h, double ballVel, double fast)
        {
            Airborne = false;
            VelY = Math.Min((Y - before) / h, Math.Max(ballVel, 1 + 0.05 * fast));
        }

        /// <summary>Pitch that brings the coupler to <paramref name="height"/> above the (bounced) wheel line.</summary>
        double PitchFor(double height)
        {
            double a = Length, b = CouplerHeight - WheelRadius, r = Math.Sqrt(a * a + b * b);
            double s = Clamp((height - WheelRadius) / r, -0.95, 0.95);
            return Clamp(Math.Asin(s) - Math.Atan2(b, a), -MaxPitch - 0.1, MaxPitch + 0.1);
        }

        /// <summary>Level distance from the axle to the coupler at the current pitch.</summary>
        double HorizontalReach() => Length * Math.Cos(Pitch) - (CouplerHeight - WheelRadius) * Math.Sin(Pitch);

        // ================================================================== on its own

        /// <summary>Not hitched: falls, settles on wheels and stand, then rests.</summary>
        public void Stand(double dt)
        {
            if (!(dt > 0)) return;
            terrain.BeginTick();
            dt = Math.Min(dt, 0.25);
            int n = (int)Math.Ceiling(dt / 0.02);
            double h = dt / n, moved = 0;
            Speed = 0; Bounce = bounceVel = 0;
            for (int i = 0; i < n; i++)
            {
                double fx = Math.Sin(Yaw), fz = Math.Cos(Yaw), y0 = Y, p0 = Pitch, l0 = Lean;
                Wheels(fx, fz, Y, 0.35, false, out double gl, out double gr);
                double ground = 0.5 * (gl + gr);
                if (double.IsNaN(ground)) { VelY = 0; Settled = false; restTime = 0; return; } // chunk not there yet: wait
                if (Y > ground + 1e-6)
                {
                    VelY = Math.Max(VelY - Gravity * h, -60);
                    Y = Math.Max(ground, Y + VelY * h);
                }
                else Y = Math.Min(ground, Y + 4 * h);
                if (Y <= ground + 1e-6) VelY = 0;
                Airborne = Y > ground + 0.05;
                double front = Ground(X + fx * StandArm, Z + fz * StandArm, fx, fz, Y, 0.2, false);
                double pitch = double.IsNaN(front) || Airborne ? Pitch : Clamp(Math.Atan2(front - Y, StandArm), -StandPitch, StandPitch);
                Pitch += Clamp(pitch - Pitch, -2 * h, 2 * h);
                LeanTo(Airborne ? Lean : Math.Atan2(gr - gl, 2 * HalfTrack), 10, h);
                moved = Math.Max(moved, Math.Abs(Y - y0) + Math.Abs(Pitch - p0) + Math.Abs(Lean - l0));
            }
            restTime = moved < 1e-4 ? restTime + dt : 0;
            Settled = restTime > 0.5;
        }

        void LeanTo(double target, double rate, double h)
        {
            Lean += (Clamp(target, -MaxLean, MaxLean) - Lean) * (1 - Math.Exp(-rate * h));
        }

        // ================================================================== ground

        /// <summary>Support heights of the left and the right wheel (both NaN when nothing is known about the ground).</summary>
        void Wheels(double fx, double fz, double refY, double radius, bool skim, out double left, out double right)
        {
            double l = Side + HalfTrack, r = Side - HalfTrack;
            left = Ground(X + fz * l, Z - fx * l, fx, fz, refY, radius, skim);
            right = Ground(X + fz * r, Z - fx * r, fx, fz, refY, radius, skim);
            // one wheel over something unknown (inside a wall): the other one carries
            if (double.IsNaN(left)) left = right; else if (double.IsNaN(right)) right = left;
            if (Side == 0) return;
            // what that means at the line behind the coupler, where Y counts
            double mid = Clamp(Side * (right - left) / (2 * HalfTrack), -0.5, 0.5);
            left += mid; right += mid;
        }

        /// <summary>
        /// Height of the lowest point of a wheel of this radius standing on the block tops around (x, z) along the heading.
        /// A wheel touches each flat top at the nearest point of it, so walking the columns under its width is exact and the
        /// result has no steps while it rolls. A radius larger than the real one at speed rounds block steps into ramps.
        /// Anything more than a step above both the trailer and the vehicle is a wall beside the way and is ignored.
        /// </summary>
        double Ground(double x, double z, double fx, double fz, double refY, double radius, bool skim)
        {
            double best = double.NegativeInfinity, t = -radius;
            bool any = false;
            for (int guard = 0; guard < 24 && t < radius; guard++)
            {
                double px = x + fx * (t + 1e-7), pz = z + fz * (t + 1e-7);
                int bx = (int)Math.Floor(px), bz = (int)Math.Floor(pz);
                double end = radius;
                if (fx > 1e-9) end = Math.Min(end, (bx + 1 - x) / fx); else if (fx < -1e-9) end = Math.Min(end, (bx - x) / fx);
                if (fz > 1e-9) end = Math.Min(end, (bz + 1 - z) / fz); else if (fz < -1e-9) end = Math.Min(end, (bz - z) / fz);
                if (end <= t) end = t + 1e-4;
                ColumnInfo c = terrain.Column(bx, bz, refY);
                if (c.Loaded && !c.Wall)
                {
                    double top = c.HasFloor ? c.FloorY : refY - 4;
                    if (skim && !double.IsNaN(c.LiquidY) && c.LiquidY > top) top = c.LiquidY;
                    if (top <= refY + 1.35)
                    {
                        any = true;
                        double near = t > 0 ? t : end < 0 ? end : 0;
                        best = Math.Max(best, top + Math.Sqrt(Math.Max(0, radius * radius - near * near)) - radius);
                    }
                }
                t = end;
            }
            return any ? best : double.NaN;
        }

        static double Clamp(double v, double lo, double hi) => v < lo ? lo : v > hi ? hi : v;

        static double Wrap(double a)
        {
            a %= 2 * Math.PI;
            return a > Math.PI ? a - 2 * Math.PI : a <= -Math.PI ? a + 2 * Math.PI : a;
        }
    }
}
