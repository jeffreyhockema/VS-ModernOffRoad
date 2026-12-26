using System;
using System.Collections.Generic;
using System.Linq;
using DirtBike.Sim;

namespace SimHarness
{
    /// <summary>The tractor and the strip its implements work.</summary>
    static partial class Tests
    {
        static readonly string[] Implements = { "plough", "seeder", "harvester", "spreader", "sprayer", "mower" };

        /// <summary>The tractor with an implement behind it, and what that has worked.</summary>
        sealed class Field
        {
            public readonly Rig G; public readonly Swath Sw; public readonly RowHold Hold = new RowHold();
            public readonly Dictionary<(int x, int z), int> Done = new();
            readonly List<(int x, int z)> cells = new();
            public Func<double, BikeInput> Keys = t => Go;
            public bool Lowered = true;
            public double Off, T;

            public Field(string implement, double z = 0.5, double yaw = Math.PI / 2, TestTerrain terr = null)
            {
                double N(string k) { try { double v = Vehicles.Number(implement, "implement", k); return double.IsNaN(v) ? 0 : v; } catch { return 0; } }
                G = new Rig(terr ?? Terrains.Flat(Mat.Soil), "tractor", implement, 0.5, 0, (t, s) =>
                {
                    BikeInput i = Keys(T); Hold.Tick(1 / 60.0, s, ref i); return i;
                });
                Sw = new Swath { At = N("at"), Side = N("side") }; Hold.Side = Sw.Side;
                G.R.Sim.WorkCap = (float)N("speed");
                G.R.Sim.Reset(0.5, 0, z, (float)yaw); G.R.Sim.SetFold(0);
            }
            public Field Run(double secs)
            {
                for (int i = 0; i < (int)Math.Round(secs * 60); i++)
                {
                    G.Run(1 / 60.0); T += 1 / 60.0;
                    if (!Lowered || G.T.Speed < 0.2) { Sw.Reset(); continue; }
                    // the server sees every other step
                    if (i % 2 == 0) { cells.Clear(); Sw.Advance(G.T.X, G.T.Z, G.T.Yaw, cells); foreach (var c in cells) Done[c] = Done.GetValueOrDefault(c) + 1; }
                    if (Hold.On) Off = Hold.Off(G.R.Sim.Cur.X, G.R.Sim.Cur.Z);
                }
                return this;
            }
        }

        static void K1_Strip()
        {
            // straight along the rows: three rows without gaps, each block once
            string info = ""; bool pass = true;
            foreach (string n in Implements)
            {
                var f = new Field(n); f.Hold.Start(0.5, 0.5, Math.PI / 2); f.Run(20);
                int x0 = 8, x1 = (int)f.G.T.X - 4; var rows = f.Done.Keys.Where(c => c.x >= x0 && c.x <= x1).Select(c => c.z).Distinct().OrderBy(z => z).ToArray();
                int gaps = 0; foreach (int z in rows) for (int x = x0; x <= x1; x++) if (f.Done.GetValueOrDefault((x, z)) != 1) gaps++;
                info += $"{n}: rows {string.Join("/", rows)}, {gaps} wrong in {x1 - x0 + 1}, {F(f.G.R.Sim.Cur.Speed, 1)} b/s; ";
                pass &= rows.Length == 3 && gaps == 0 && x1 - x0 > 30 && rows[2] - rows[0] == 2;
            }
            Add("K1", "implements: a straight pass works three rows, every block once", pass, info.TrimEnd(' ', ';'), "3 rows, 0 wrong");
        }

        static void K2_RowHold()
        {
            // from a crooked start (40 degrees off, half a block beside the row) onto the row and dead straight along it, any direction
            string info = ""; bool pass = true;
            for (int q = 0; q < 4; q++)
                foreach (double off in new[] { -0.65, 0.65 })
                {
                    var f = new Field("harvester", 0.93, q * Math.PI / 2 + off); f.Hold.Start(0.5, 0.93, q * Math.PI / 2 + off);
                    f.Run(5); double max = 0; for (int i = 0; i < 300; i++) { f.Run(1 / 60.0); max = Math.Max(max, Math.Abs(f.Off)); }
                    double turn = Math.Abs(Math.IEEERemainder(f.G.R.Sim.Cur.Yaw - q * Math.PI / 2, 2 * Math.PI)) * 180 / Math.PI;
                    info += $"{F(max, 3)}/{F(turn, 1)} "; pass &= f.Hold.On && max < 0.05 && turn < 1;
                }
            Add("K2", "tractor: row hold finds the row and stays on it (blocks off / degrees)", pass, info.Trim(), "< 0.05, < 1 deg");
        }

        static void K3_NextStrip()
        {
            // there, round at the end of the field, and back: the next strip lies right beside the first
            var f = new Field("plough"); f.Hold.Start(0.5, 0.5, Math.PI / 2); f.Run(12);
            int first = f.Hold.Lane; f.Hold.Stop(); f.Lowered = false;
            f.Keys = t => new BikeInput { Forward = true, Left = Math.IEEERemainder(f.G.R.Sim.Cur.Yaw - 3 * Math.PI / 2, 2 * Math.PI) is double d && (d > 0.3 || d < -0.3) };
            f.Run(12); BikeState c = f.G.R.Sim.Cur; double wide = Math.Abs(c.Z - 0.5);
            f.Hold.Start(c.X, c.Z, c.Yaw); int second = f.Hold.Lane; f.Lowered = true; f.Keys = t => Go; f.Run(10);
            bool on = f.Hold.On;
            // a tap moves it over by one, a held key takes the wheel
            f.Keys = t => new BikeInput { Forward = true, Right = true }; f.Run(0.1); f.Keys = t => Go; f.Run(3); int tapped = f.Hold.Lane;
            double off = Math.Abs(f.Off); f.Keys = t => new BikeInput { Forward = true, Right = true }; f.Run(0.5);
            Add("K3", "tractor: row hold puts the next strip beside the last, taps move it, holding a key ends it",
                on && Math.Abs(first - second) == 3 && Math.Abs(tapped - second) == 1 && off < 0.1 && !f.Hold.On,
                $"strips {first} and {second} after a turn {F(wide, 1)} wide, tapped to {tapped} ({F(off, 2)} off), ended {!f.Hold.On}", "3 apart, 1, ended");
        }

        static void K7_Headland()
        {
            // at full speed, throttle open: the turn at the end of the field, and a tap that must not brake it
            var r = new Ride(Terrains.Flat(Mat.Soil), Vehicles.Make("tractor"), 0.5, 0.5, Scenarios.East) { Rider = (a, s) => Go }; r.Run(8);
            double fast = r.Sim.Cur.Speed; r.Rider = (a, s) => new BikeInput { Forward = true, Left = true }; r.Run(0.15); r.Rider = (a, s) => Go; r.Run(0.3); double tap = r.Sim.Cur.Speed;
            r.Run(3); double x0 = r.Sim.Cur.X, z0 = r.Sim.Cur.Z, yaw0 = r.Sim.Cur.Yaw, far = 0, time = 0;
            r.Rider = (a, s) => new BikeInput { Forward = true, Left = true };
            while (Math.Abs(r.Sim.Cur.Yaw - yaw0) < Math.PI && time < 15) { r.Run(1 / 60.0); time += 1 / 60.0; far = Math.Max(far, r.Sim.Cur.X - x0); }
            double wide = Math.Abs(r.Sim.Cur.Z - z0);
            Add("K7", "tractor: turns round at the end of a field with the throttle open", wide < 9 && far < 9 && time < 5 && tap > fast - 1, $"{F(wide, 1)} wide, {F(far, 1)} deep, {F(time, 1)} s, after a tap {F(tap, 1)} of {F(fast, 1)} b/s", "< 9, < 9, < 5 s, < 1 slower");
        }

        static void K8_RoundField()
        {
            // the harvester goes round a field with the crop on its left: every strip lies beside or a whole number of strips from the ones before it
            string info = ""; bool pass = true;
            foreach (int size in new[] { 18, 21, 24 })
            {
                var h = new RowHold { Side = 3 }; var cut = new Dictionary<(int x, int z), int>(); double half = size / 2.0;
                for (int lap = 0; lap < size / 6; lap++)
                    for (int side = 0; side < 4; side++)
                    {
                        // yaw 0 = +z, left = +x: along the four edges with the middle of the field on the left, half a block off the line
                        double yaw = side * Math.PI / 2, fx = Math.Sin(yaw), fz = Math.Cos(yaw), lx = fz, lz = -fx, line = -half + lap * 3 + 1.5 - 3 + 0.4;
                        double px = lx * line - fx * half, pz = lz * line - fz * half;
                        h.Start(px, pz, yaw); BikeInput i = Go;
                        for (int n = 0; n < 9; n++) h.Tick(1 / 60.0, new BikeState { X = px + fx * n, Z = pz + fz * n, Yaw = (float)yaw, Speed = 3 }, ref i);
                        bool alongZ = (side & 1) == 0;
                        for (int k = -size / 2; k < size - size / 2; k++) for (int w = -1; w <= 1; w++)
                        { var c = alongZ ? (h.Lane + w, k) : (k, h.Lane + w); cut[c] = cut.GetValueOrDefault(c) + 1; }
                        h.Stop();
                    }
                int left = 0, lo = -size / 2, hi = lo + size; for (int x = lo; x < hi; x++) for (int z = lo; z < hi; z++) if (!cut.ContainsKey((x, z))) left++;
                info += $"{size} x {size}: {left} left standing; "; pass &= left <= (size % 6 == 0 ? 0 : 9);
            }
            Add("K8", "harvester: row hold leaves nothing standing on the way round a field", pass, info.TrimEnd(' ', ';'), "0 (an odd middle strip of 3 x 3 at most)");
        }

        static void K4_Drive()
        {
            SimTuning t = Vehicles.Make("tractor");
            var r = new Ride(Terrains.Flat(Mat.Soil), t, 0.5, 0.5, Scenarios.East) { Rider = (a, s) => Go }; r.Run(12); double top = r.Sim.Cur.Speed;
            // full lock at walking pace: how wide does it turn
            r.Rider = (a, s) => new BikeInput { Forward = s.Speed < 3, Left = true }; r.Run(4);
            double x0 = 1e9, x1 = -1e9; for (int i = 0; i < 900; i++) { r.Run(1 / 60.0); x0 = Math.Min(x0, r.Sim.Cur.X); x1 = Math.Max(x1, r.Sim.Cur.X); }
            var h = new Ride(new FnTerrain("hill", (x, z) => x < 8 ? 0 : Math.Min(20, x - 7)), Vehicles.Make("tractor"), 0.5, 0.5, Scenarios.East) { Rider = (a, s) => Go }; h.Run(12);
            var w = new Ride(new FnTerrain("wall", (x, z) => x < 8 ? 0 : 3), Vehicles.Make("tractor"), 0.5, 0.5, Scenarios.East) { Rider = (a, s) => Go }; w.Run(6);
            Add("K4", "tractor: top speed, turning circle, climbs 45 degrees, stops at a wall",
                top > 8 && top < 11 && x1 - x0 < 9.5 && h.Sim.Cur.Y > 19 && w.Sim.Cur.X < 8, $"{F(top, 1)} b/s, circle {F(x1 - x0, 1)} wide, hill {F(h.Sim.Cur.Y, 1)} high at {F(h.Sim.Cur.X, 0)}, wall at x {F(w.Sim.Cur.X, 1)}", "8-11, < 9.5, 20, < 8");
        }

        static void K5_Pulls()
        {
            // everything it can pull: round bends, over rolling ground, backwards
            string info = ""; bool pass = true;
            foreach (string tr in Implements.Concat(new[] { "trailer", "cargotrailer", "sleepertrailer", "tooltrailer", "traveltrailer" }))
            {
                var g = new Rig(Terrains.Flat(Mat.Soil), "tractor", tr, 0, 0, Ride.Cruise(40, Ride.Weave)).Run(12); double fold = g.MaxFold, gap = g.MaxGap;
                g.R.Rider = (t, s) => new BikeInput { Backward = true, Left = true }; g.Run(8); g.R.Rider = (t, s) => Go; g.Run(7); double end = Math.Abs(g.FoldDeg);
                var h = new Rig(Scenarios.TerrainByName("hills"), "tractor", tr, 0.5, 0, Ride.Cruise(40, null)).Run(15);
                bool ok = g.Finite && h.Finite && gap < 0.01 && fold < 61 && end < 8 && h.R.Sim.Cur.X > 60;
                if (!ok) info += "BAD ";
                info += $"{tr} {F(fold, 0)}/{F(end, 0)}/{F(h.R.Sim.Cur.X, 0)} "; pass &= ok;
            }
            Add("K5", "tractor: pulls every implement and trailer (fold in bends / after backing / way in 15 s of hills)", pass, info.Trim(), "< 61, < 8, > 60");
        }

        static void K6_Wide()
        {
            // a crooked drive: no holes between the strips of a bend that a block's middle was under
            var f = new Field("seeder"); f.Keys = t => new BikeInput { Forward = true, Left = t % 6 < 1.2, Right = t % 6 > 3 && t % 6 < 4.2 }; f.Run(30);
            int twice = f.Done.Values.Count(v => v > 1), holes = 0;
            foreach (var c in f.Done.Keys) if (!f.Done.ContainsKey((c.x + 1, c.z)) && f.Done.ContainsKey((c.x + 2, c.z)) && f.Done.ContainsKey((c.x + 1, c.z + 1)) && f.Done.ContainsKey((c.x + 1, c.z - 1))) holes++;
            Add("K6", "implements: no holes and nothing twice on a winding way", holes == 0 && twice == 0 && f.Done.Count > 200, $"{f.Done.Count} blocks, {holes} holes, {twice} twice", "0, 0");
        }
    }
}
