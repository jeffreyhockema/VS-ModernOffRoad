using System;

namespace DirtBike.Sim
{
    /// <summary>What the driver does with the blade in one tick.</summary>
    public struct BladeInput { public bool Raise, Lower; }

    /// <summary>
    /// The bulldozer's blade between the tracks (<see cref="BikeSim"/>) and the dirt (<see cref="DirtPile"/>). By hand the blade keeps the height the driver
    /// gave it above or below the tracks. With the grade held it stays on a plane in the world: level, or rising or
    /// falling at one of a few slopes, whatever the machine does on the way.
    /// </summary>
    public sealed class Dozer
    {
        public readonly BikeSim Sim;
        public readonly DirtPile Pile;
        /// <summary>Middle of the blade ahead of the machine's centre; how low and high it goes against the tracks.</summary>
        public double BladeAhead = 3.0, Lowest = -1.0, Highest = 1.6, HeapFull = 14;
        /// <summary>Slopes the grade can be held at, blocks per block.</summary>
        public static readonly double[] Slopes = { -0.5, -0.25, -0.125, 0, 0.125, 0.25, 0.5 };

        /// <summary>Height of the cutting edge against the ground under the tracks, as the driver set it.</summary>
        public double Lift = 0.9;
        /// <summary>What the arms really show (against the tracks at the blade).</summary>
        public double Arm = 0.9;
        public bool Holding;
        public int SlopeIndex = 3;
        double holdY, softPitch, liftRate, relief;
        bool stepped, placed;
        BladePose last;

        public BladePose Blade => last;
        public double Slope => Slopes[SlopeIndex];
        /// <summary>Height the held plane has at the blade now.</summary>
        public double HoldY => holdY;
        public bool Reversing { get; private set; }
        /// <summary>0..1.. how much of what the engine can push it pushes.</summary>
        public double Drag { get; private set; }

        public Dozer(BikeSim sim, IEarth earth)
        {
            Sim = sim; Pile = new DirtPile(earth);
            sim.LooseTop = Pile.LooseAt;
            sim.BladeHits = (x, z, yaw) =>
            {
                double s = Math.Sin(yaw), c = Math.Cos(yaw);
                return Pile.Hits(new BladePose { X = x + s * BladeAhead, Z = z + c * BladeAhead, Yaw = yaw, Edge = last.Edge, Tilt = last.Tilt });
            };
        }

        public void ToggleHold()
        {
            Holding = !Holding;
            if (!Holding) { Lift = Math.Max(Lowest, Math.Min(Highest, last.Edge - Plane())); return; }
            holdY = Math.Round(last.Edge * 2) / 2;
            SlopeIndex = 3;     // always level first: climbing out of its own cut the machine stands nose up without meaning a ramp
        }

        /// <summary>The ground at the blade as the tracks have it. Nose down counts for less than half: a blade held low would otherwise dig
        /// itself in, each cut tipping the machine into the next, and by hand no floor would ever come out even.</summary>
        double Plane() => Sim.Cur.Y + Math.Sin(softPitch) * BladeAhead * (softPitch < 0 ? 0.4 : 1);

        /// <summary>Call after every Sim.Tick.</summary>
        public void Tick(double dt, in BikeInput drive, in BladeInput input, bool manned)
        {
            BikeState s = Sim.Cur;
            double hx = Math.Sin(s.Yaw), hz = Math.Cos(s.Yaw);
            if (placed && (s.X + hx * BladeAhead - last.X) * (s.X + hx * BladeAhead - last.X) + (s.Z + hz * BladeAhead - last.Z) * (s.Z + hz * BladeAhead - last.Z) > 16)
                Resume(Math.Max(Lowest, Math.Min(Highest, Arm)));      // moved from elsewhere: the grade that was held means nothing here
            softPitch = placed ? softPitch + (s.Pitch - softPitch) * (1 - Math.Exp(-dt / 0.6)) : s.Pitch;
            var now = new BladePose { X = s.X + hx * BladeAhead, Z = s.Z + hz * BladeAhead, Yaw = s.Yaw };
            if (!placed) { last = now; last.Edge = Plane() + Lift; placed = true; }
            double along = (now.X - last.X) * hx + (now.Z - last.Z) * hz;
            Reversing = s.Speed < -0.15 || drive.Backward && !drive.Forward && s.Speed < 0.3;

            double plane = Plane(), edge;
            if (Holding)
            {
                // Raise / Lower change the slope one step per press
                if (input.Raise != input.Lower) { if (!stepped) { SlopeIndex = Math.Max(0, Math.Min(Slopes.Length - 1, SlopeIndex + (input.Raise ? 1 : -1))); stepped = true; } }
                else stepped = false;
                holdY += Slope * along;
                edge = holdY;
                liftRate = 0;
            }
            else
            {
                double want = manned && input.Raise != input.Lower ? (input.Raise ? 1.1 : -0.9) : 0;
                liftRate += (want - liftRate) * (1 - Math.Exp(-dt / 0.09));
                Lift = Math.Max(Lowest, Math.Min(Highest, Lift + liftRate * dt));
                edge = plane + Lift;
            }
            // more dirt than it can heap up (a bank coming down on it): the blade floats up and the machine climbs on what stays below
            relief = Pile.Jam > 0.01 ? Math.Min(0.3, relief + dt) : Math.Max(0, relief - 0.7 * dt);
            edge += relief;
            if (Reversing) edge = Math.Max(edge, plane + 0.35);           // floats over what it left behind
            double real = s.Y + Math.Sin(s.Pitch) * BladeAhead;
            edge = Math.Max(real + Lowest - 0.35, Math.Min(real + Highest + 0.2, edge));
            if (Pile.HardTop > edge) edge = Math.Min(Pile.HardTop, edge + 0.65);
            // the rams have a speed too
            double step = (Holding ? 2.2 : 1.8) * dt + Math.Abs(along) * 0.7;
            now.Edge = last.Edge + Math.Max(-step, Math.Min(step, edge - last.Edge));
            now.Tilt = Holding ? 0 : -0.5 * Math.Tan(s.Lean);

            bool push = !Reversing && s.OnGround;
            Pile.Step(dt, last, now, push, manned, drive.Forward && Sim.BladeBlocked);
            last = now;
            Arm = now.Edge - real;

            Drag = push ? 0.5 * Pile.Heap / HeapFull + 0.35 * Pile.CutDepth : 0;
            Sim.BladeDrag = (float)Drag;
            Sim.RoadGear = Pile.Heap < 0.3 && Arm > 0.7;
        }

        /// <summary>Somebody takes the controls (again), or the machine was moved: the blade starts at this height, no grade is held.</summary>
        public void Resume(double lift) { placed = Holding = stepped = false; liftRate = relief = 0; Lift = lift; }
    }
}
