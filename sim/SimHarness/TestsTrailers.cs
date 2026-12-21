using System;
using System.Collections.Generic;
using System.Linq;
using DirtBike.Sim;

namespace SimHarness
{
    /// <summary>Trailers (0.600) behind the shipped vehicles, and the vehicles that came with them.</summary>
    static partial class Tests
    {
        /// <summary>A vehicle with a trailer on its ball, as the game couples them.</summary>
        sealed class Rig
        {
            public readonly Ride R;
            public readonly TrailerSim T;
            public readonly double Fwd, Up;
            public double MaxFold, MaxOver, MaxUnder, MaxGap, MaxStep, AirTime, MaxLean;
            public bool Finite = true;
            double lastY = double.NaN;

            public Rig(TestTerrain terr, string vehicle, string trailer, double x, double v, Func<double, BikeState, BikeInput> rider)
            {
                SimTuning t = Vehicles.Make(vehicle);
                double N(string k) => Vehicles.Number(trailer, "trailer", k);
                t.Tow((float)N("speed"), (float)N("power"), (float)N("jump"), (float)N("length"));
                R = new Ride(terr, t, x, 0.5, Scenarios.East).WithSpeed(v);
                R.Rider = rider;
                Fwd = (8 - Vehicles.Number(vehicle, "tow", "x")) / 16; Up = Vehicles.Number(vehicle, "tow", "y") / 16;
                T = new TrailerSim(terr) { Length = N("length"), HalfTrack = 0.65, WheelRadius = Vehicles.Number(trailer, "vehicle", "wheelRadius") };
                BikeState c = R.Sim.Cur;
                T.Place(c.X + (Fwd - T.Length) * Math.Sin(c.Yaw), c.Y, c.Z + (Fwd - T.Length) * Math.Cos(c.Yaw), c.Yaw);
            }

            public void Ball(out double x, out double y, out double z)
            {
                BikeState c = R.Sim.Cur;
                x = c.X + Math.Sin(c.Yaw) * Fwd; y = c.Y + Up + Math.Sin(c.Pitch) * Fwd; z = c.Z + Math.Cos(c.Yaw) * Fwd;
            }

            public Rig Run(double secs)
            {
                int n = (int)Math.Round(secs * 60);
                for (int i = 0; i < n; i++)
                {
                    R.Run(1.0 / 60);
                    Ball(out double bx, out double by, out double bz);
                    T.Follow(bx, by, bz, R.Sim.Cur.Yaw, 1.0 / 60);
                    Finite &= double.IsFinite(T.X + T.Y + T.Z + T.Yaw + T.Pitch + T.Lean + T.Bounce);
                    // coupler of the posed trailer against the ball
                    double b = T.CouplerHeight - T.WheelRadius, reach = T.Length * Math.Cos(T.Pitch) - b * Math.Sin(T.Pitch);
                    double cy = T.Y + T.Bounce + T.WheelRadius + T.Length * Math.Sin(T.Pitch) + b * Math.Cos(T.Pitch);
                    MaxGap = Math.Max(MaxGap, Math.Sqrt(Math.Pow(T.X + Math.Sin(T.Yaw) * reach - bx, 2) + Math.Pow(T.Z + Math.Cos(T.Yaw) * reach - bz, 2) + Math.Pow(cy - by, 2)));
                    double fold = Math.IEEERemainder(R.Sim.Cur.Yaw - T.Yaw, 2 * Math.PI);
                    MaxFold = Math.Max(MaxFold, Math.Abs(fold) * 180 / Math.PI);
                    MaxLean = Math.Max(MaxLean, Math.Abs(T.Lean) * 180 / Math.PI);
                    double g = R.Terrain.Floor((int)Math.Floor(T.X), (int)Math.Floor(T.Z));
                    MaxUnder = Math.Max(MaxUnder, g - T.Y);
                    MaxOver = Math.Max(MaxOver, T.Y - g);
                    if (T.Airborne) AirTime += 1.0 / 60;
                    if (!double.IsNaN(lastY))
                    {
                        MaxStep = Math.Max(MaxStep, Math.Abs(T.Y - lastY));
                    }
                    lastY = T.Y;
                }
                return this;
            }
        }

        static void V7_TrailerRoad()
        {
            string info = ""; bool pass = true;
            foreach (var (v, tr) in new[] { ("atv", "trailer"), ("golfcart", "trailer"), ("buggy", "trailer"), ("snowmobile", "trailer"), ("utv", "cargotrailer"), ("farmutv", "cargotrailer"), ("golfcart", "sleepertrailer"), ("buggy", "sleepertrailer"), ("golfcart", "tooltrailer"), ("pickup", "cargotrailer"), ("pickup", "traveltrailer") })
            {
                // weaving flat out, then backwards for a while with the wheel turned
                var g = new Rig(Terrains.Flat(Mat.Soil), v, tr, 0, 0, Ride.Cruise(40, Ride.Weave)).Run(20);
                double fwd = g.MaxFold;
                g.R.Rider = (t, s) => new BikeInput { Backward = true, Left = t < 27 };
                g.MaxFold = 0; g.Run(12);
                double end = Math.Abs(Math.IEEERemainder(g.R.Sim.Cur.Yaw - g.T.Yaw, 2 * Math.PI)) * 180 / Math.PI;
                info += $"{v}: fold {F(fwd, 0)} / back {F(g.MaxFold, 0)} -> {F(end, 0)} deg, gap {F(g.MaxGap, 3)}; ";
                pass &= g.Finite && g.MaxGap < 0.01 && fwd < 61 && end < 8 && g.MaxUnder < 0.001 && g.MaxOver < 0.001;
            }
            Add("V7", "trailers: coupler stays on the ball, no jackknife forwards, straightens out when reversing", pass, info.TrimEnd(' ', ';'), "gap < 0.01, fold < 61 deg, < 8 deg after reversing, wheels on the ground");
        }

        static void V8_TrailerTerrain()
        {
            string info = ""; var bad = new List<string>();
            foreach (var (v, tr) in new[] { ("atv", "trailer"), ("utv", "cargotrailer"), ("buggy", "sleepertrailer"), ("pickup", "tooltrailer"), ("pickup", "traveltrailer") })
                foreach (string terr in new[] { "hills", "washboard", "stairs", "ramp6" })
                {
                    var g = new Rig(Scenarios.TerrainByName(terr), v, tr, terr == "hills" ? 0.5 : -20, 0, terr == "ramp6" ? Boost : Ride.Cruise(terr == "stairs" ? 18 : 40, terr == "hills" ? Ride.Weave : null)).Run(terr == "hills" ? 40 : 12);
                    info += $"{v} {tr} {terr}: under {F(g.MaxUnder, 2)} over {F(g.MaxOver, 2)} step {F(g.MaxStep, 2)} gap {F(g.MaxGap, 2)} fold {F(g.MaxFold, 0)} lean {F(g.MaxLean, 0)} air {F(g.AirTime, 1)} s; ";
                    if (!g.Finite || g.MaxUnder > (v == "pickup" && terr == "stairs" ? 2.6 : 1.2) || g.MaxGap > 0.6 || g.MaxFold > 63) bad.Add(v + " " + terr);
                }
            Add("V8", "trailers over hills, washboard, stairs and a jump", bad.Count == 0, info.TrimEnd(' ', ';'), "finite, coupler < 0.6 off the ball, wheels < 1.2 in the ground (45 deg stairs; 2.6 behind the pickup with its long tail)");
        }

        /// <summary>The server sees the vehicle 15 times a second, a client every frame: both must end up with the same trailer.</summary>
        static void V9_TrailerAgreement()
        {
            double worst = 0;
            foreach (double fps in new[] { 15.0, 37, 144 })
            {
                var terr = Scenarios.TerrainByName("hills");
                var g = new Rig(terr, "utv", "trailer", 0.5, 0, Ride.Cruise(25, Ride.Weave));
                var other = new TrailerSim(terr) { Length = g.T.Length, WheelRadius = g.T.WheelRadius };
                other.Place(g.T.X, g.T.Y, g.T.Z, g.T.Yaw + 0.6);            // starts out wrong as well
                double acc = 0;
                for (int i = 0; i < 60 * 12; i++)
                {
                    BikeState a = g.R.Sim.Cur; g.Ball(out double ax, out double ay, out double az);
                    g.Run(1.0 / 60);
                    BikeState b = g.R.Sim.Cur; g.Ball(out double bx, out double by, out double bz);
                    acc += 1.0 / 60;
                    while (acc >= 1 / fps)
                    {
                        acc -= 1 / fps;
                        double k = 1 - Math.Min(1, acc * 60);
                        other.Follow(ax + (bx - ax) * k, ay + (by - ay) * k, az + (bz - az) * k, a.Yaw + Math.IEEERemainder(b.Yaw - a.Yaw, 2 * Math.PI) * k, 1 / fps);
                    }
                }
                // let both arrive at the same ball
                g.R.Rider = (t, s) => new BikeInput();
                for (int i = 0; i < 240; i++) { g.Run(1.0 / 60); g.Ball(out double x, out double y, out double z); other.Follow(x, y, z, g.R.Sim.Cur.Yaw, 1.0 / 60); }
                worst = Math.Max(worst, Math.Sqrt(Math.Pow(other.X - g.T.X, 2) + Math.Pow(other.Z - g.T.Z, 2) + Math.Pow(other.Y - g.T.Y, 2)));
            }
            Add("V9", "trailer: server and clients agree (15 / 37 / 144 updates a second, wrong start heading)", worst < 0.15, $"apart by {F(worst, 3)} blocks", "< 0.15");
        }

        static void V10_TrailerStanding()
        {
            string info = ""; bool pass = true;
            foreach (var (name, terr, x) in new[] { ("flat", Terrains.Flat(), 5.3), ("edge", (TestTerrain)new FnTerrain("e", (a, b) => a >= 5 ? 1 : 0), 4.2), ("slope", new FnTerrain("s", (a, b) => (int)Math.Floor(a / 2.0)), 9.3) })
            {
                var s = new TrailerSim(terr);
                s.Place(x, terr.Floor((int)Math.Floor(x), 0) + 2.5, 0.5, Scenarios.East);
                double t = 0;
                while (!s.Settled && t < 10) { s.Stand(1.0 / 30); t += 1.0 / 30; }
                double y = s.Y; for (int i = 0; i < 30; i++) s.Stand(0.5);
                info += $"{name}: {F(t, 1)} s, pitch {F(s.Pitch * 180 / Math.PI, 0)}, over the ground {F(s.Y - terr.Floor((int)Math.Floor(x), 0), 2)}; ";
                pass &= s.Settled && t < 4 && Math.Abs(s.Y - y) < 1e-6 && s.Y >= terr.Floor((int)Math.Floor(x), 0) - 0.01;
            }
            Add("V10", "trailer on its own: falls, settles on wheels and stand, rests", pass, info.TrimEnd(' ', ';'), "settled in < 4 s and stays");
        }

        /// <summary>Four wheels steer with the front axle: nothing turns on the spot, a slow circle is the one the wheels point at, a fast one slides a little and no more.</summary>
        static void V13_FourWheels()
        {
            var bad = new List<string>(); string info = "";
            foreach (string v in new[] { "atv", "buggy", "utv", "farmutv", "golfcart", "pickup", "snowmobile" })
            {
                SimTuning t = Vehicles.Make(v);
                SurfaceProps home = v == "snowmobile" ? Mat.Snow : Mat.Soil;
                double geometry = (t.WheelFront - t.WheelRear) / Math.Tan(t.SteerLock * Math.PI / 180);
                double Heading(BikeInput k)
                {
                    var r = new Ride(Terrains.Flat(), t, 0.5, 0.5, Scenarios.East) { Rider = (tt, s) => k };
                    r.Run(1.5);
                    return BikeState.WrapPi(r.S.Last().Yaw - Scenarios.East) * 180 / Math.PI;
                }
                double still = Heading(new BikeInput { Left = true }), go = Heading(new BikeInput { Left = true, Forward = true }), back = Heading(new BikeInput { Left = true, Backward = true });
                Vehicles.Turn slow = Vehicles.SteadyTurn(t, 2, home), fast = Vehicles.SteadyTurn(t, 0.95 * t.MaxSpeed, home, true), ice = Vehicles.SteadyTurn(t, Math.Min(16, 0.95 * t.MaxSpeed), Mat.Ice);
                info += $"{v}: circle {F(slow.RearRadius, 1)} (wheels {F(geometry, 1)}), flat out {F(fast.Radius, 0)} at {F(fast.Speed, 0)} slip {F(fast.Slip, 0)}, ice slip {F(ice.Slip, 0)}; ";
                if (Math.Abs(still) > 0.01 || go * back >= 0) bad.Add(v + " turns wrong");
                if (slow.RearRadius < 0.9 * geometry || slow.RearRadius > 1.35 * geometry) bad.Add(v + " slow circle");
                if (Math.Abs(fast.Slip) > 14 || Math.Abs(ice.Slip) > 35 || fast.Radius > 40) bad.Add(v + " fast circle");
            }
            Add("V13", "four wheels: no turning on the spot, circles that the wheels point at, slides that hold", bad.Count == 0, info.TrimEnd(' ', ';'), "slow circle within -10 / +35 % of the steering geometry; slip under 14 deg on soil (snowmobile: snow), 35 on ice" + (bad.Count > 0 ? "; BAD: " + string.Join(", ", bad) : ""));
        }

        static void V11_NewVehicles()
        {
            double Top(string v, SurfaceProps m, bool boost)
            {
                var r = OnTerrain(Terrains.Flat(m), v, 0.5, 0.5, 0, 14, boost ? Boost : Throttle);
                return r.S.Last().HSpeed;
            }
            double ss = Top("snowmobile", Mat.Snow, false), sb = Top("snowmobile", Mat.Snow, true), so = Top("snowmobile", Mat.Soil, true), si = Top("snowmobile", Mat.Ice, false), sh = Top("snowmobile", Mat.Hard, true), sg = Top("snowmobile", Mat.Sand, true);
            double best = new[] { "dirtbike", "enduro", "atv", "utv", "farmutv", "buggy" }.Max(v => Top(v, Mat.Snow, true));
            double bs = Top("buggy", Mat.Sand, false), bb = Top("buggy", Mat.Sand, true), bo = Top("buggy", Mat.Soil, true), us = Top("utv", Mat.Sand, true);
            double fn = Top("farmutv", Mat.Soil, false), fb = Top("farmutv", Mat.Soil, true);
            bool pass = sb > best && so < 0.6 * sb && sh < 0.6 * sb && so > 8 && bb > us && fb < 40;
            Add("V11", "new vehicles where they belong", pass,
                $"snowmobile snow {F(ss, 1)} / {F(sb, 1)} (next best {F(best, 1)}), ice {F(si, 1)}, soil boost {F(so, 1)}, rock {F(sh, 1)}, sand {F(sg, 1)}; buggy sand {F(bs, 1)} / {F(bb, 1)} (utv {F(us, 1)}), soil boost {F(bo, 1)}; farm utv {F(fn, 1)} / {F(fb, 1)}",
                "snowmobile fastest on snow, under 60 % off it; buggy beats the UTV on sand; farm UTV slow");
            // everything new also goes over rough ground in one piece
            string info = ""; var bad = new List<string>();
            foreach (string v in new[] { "farmutv", "buggy", "snowmobile", "clunker", "pickup" })
                foreach (string terr in new[] { "hills", "washboard", "stairs" })
                {
                    Ride r = new Ride(Scenarios.TerrainByName(terr), Vehicles.Make(v), terr == "hills" ? 0.5 : -20, 0.5, Scenarios.East);
                    r.Rider = Ride.Cruise(44, Ride.Weave);
                    r.Run(30);
                    double p = r.S.Max(s => Math.Abs(s.Pitch)) * 180 / Math.PI, l = r.S.Max(s => Math.Abs(s.Lean)) * 180 / Math.PI, d = WheelDepth(r);
                    info += $"{v} {terr}: pitch {F(p, 0)} lean {F(l, 0)} depth {F(d, 2)}; ";
                    if (!AllFinite(r) || p > 62 || l > 50 || d > 0.6) bad.Add(v + " " + terr);
                }
            Add("V12", "new vehicles: boost and weave on hills, washboard, stairs", bad.Count == 0, info.TrimEnd(' ', ';'), "finite, never over, depth < 0.6");
        }
    }
}
