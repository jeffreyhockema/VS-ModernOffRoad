using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using DirtBike.Sim;

namespace SimHarness
{
    /// <summary>Ground that can be dug and raised in half blocks: a stack of materials per column (1 soil, 2 sand, 3 gravel, 0 rock).</summary>
    sealed class EarthTerrain : TestTerrain, IEarth
    {
        readonly Func<int, int, double> start; readonly Func<int, int, int> mat;
        readonly Dictionary<(int, int), double> top = new(); readonly Dictionary<(int, int), List<int>> put = new();
        public int Digs, Raises;
        /// <summary>Columns without ground within reach.</summary>
        public Func<int, int, bool> Nothing = (x, z) => false;
        /// <summary>Somebody's land: nothing may be put there.</summary>
        public Func<int, int, bool> Closed = (x, z) => false;
        public readonly Dictionary<int, double> Net = new();
        public EarthTerrain(Func<int, int, double> start, Func<int, int, int> mat = null) { this.start = start; this.mat = mat ?? ((x, z) => 1); Name = "earth"; }
        public override double Floor(int x, int z) => top.TryGetValue((x, z), out double t) ? t : start(x, z);
        int MatAt(int x, int z) => put.TryGetValue((x, z), out var l) && l.Count > 0 ? l[^1] : mat(x, z);
        EarthColumn IEarth.Column(int x, int z, double refY) => Nothing(x, z) ? new EarthColumn { Loaded = true, Wall = true, Void = true } : new EarthColumn { Loaded = true, Top = Floor(x, z), Material = MatAt(x, z) };
        public bool Dig(int x, int z, in EarthColumn at, out EarthColumn now)
        {
            now = at; int m = MatAt(x, z);
            if (m == 0) return false;
            if (put.TryGetValue((x, z), out var l) && l.Count > 0) l.RemoveAt(l.Count - 1);
            top[(x, z)] = Math.Ceiling(at.Top * 2 - 1e-9) / 2 - 0.5; Digs++; Net[m] = Net.GetValueOrDefault(m) - 0.5;
            now = ((IEarth)this).Column(x, z, at.Top); return true;
        }
        public bool Raise(int x, int z, in EarthColumn at, int material, out EarthColumn now, out int replaced)
        {
            replaced = 0; now = at; if (Closed(x, z)) return false;
            top[(x, z)] = Math.Floor(at.Top * 2 + 1e-9) / 2 + 0.5; Raises++; Net[material] = Net.GetValueOrDefault(material) + 0.5;
            if (!put.TryGetValue((x, z), out var l)) put[(x, z)] = l = new();
            l.Add(material); now = ((IEarth)this).Column(x, z, at.Top); return true;
        }
        public double Repose(int m) => m == 2 ? 0.65 : 0.75;
        public double Weight(int m) => 1;
    }

    sealed class DozerRide
    {
        public readonly Ride R; public readonly Dozer D; public readonly EarthTerrain E; public double T;
        public Func<double, (BikeInput, BladeInput)> Driver = t => default;
        public readonly List<(double t, double x, double y, double pitch, double v, double edge, double heap, double drag)> Log = new();
        public DozerRide(EarthTerrain e, double x = 0.5, double z = 0.5, float yaw = 1.5707964f) { E = e; R = new Ride(e, Vehicles.Make("bulldozer"), x, z, yaw); D = new Dozer(R.Sim, e); D.BladeAhead = 2.6; }
        public DozerRide Run(double s)
        {
            for (double end = T + s; T < end - 1e-9; T += 1 / 60.0)
            {
                var (b, l) = Driver(T);
                R.Sim.Tick(1f / 60, b); D.Tick(1 / 60.0, b, l, true);
                var c = R.Sim.Cur; Log.Add((T, c.X, c.Y, c.Pitch, c.Speed, D.Blade.Edge, D.Pile.Heap, D.Drag));
            }
            return this;
        }
        /// <summary>dug = loose + held + put back, and every material by itself.</summary>
        public double Lost() => D.Pile.Dug - D.Pile.Placed - D.Pile.Loose - D.Pile.Held;
        /// <summary>Side view through z, or a map of heights.</summary>
        public string Map(int x0, int x1, int z0, int z1)
        {
            var sb = new StringBuilder();
            for (int z = z1; z >= z0; z--) { sb.Append($"{z,4}: "); for (int x = x0; x <= x1; x++) { double l = D.Pile.LooseAt(x, z), f = E.Floor(x, z); sb.Append(l > 0.02 ? $"{f,4:0.#}+{l,-4:0.0}" : f == 0 ? "   .     " : $"{f,4:0.#}     "); } sb.AppendLine(); }
            return sb.ToString();
        }
    }

    static partial class Tests
    {
        static readonly BikeInput Go = new BikeInput { Forward = true };

        public static void DozerShow(string what)
        {
            if (what == "edge")
            {
                var q = Level(new EarthTerrain((x, z) => 0), 0.5, 6.4);
                for (int i = 0; i < 50; i++)
                {
                    q.Run(1 / 30.0);
                    var s = q.D.Pile.Tiles.Where(t => t.X == 16 && t.Z >= 1 && t.Z <= 3).OrderBy(t => t.Z).Select(t => $"z{t.Z} top {t.Ground.Top} vol {t.Volume:F2} [{string.Join(' ', t.H.Select(h => (h * 10).ToString("F0")))}]");
                    Console.WriteLine($"blade {q.D.Blade.X:F2} floor {q.E.Floor(16, 1)} {q.E.Floor(16, 2)} {q.E.Floor(16, 3)} | " + string.Join("  ", s));
                }
                return;
            }
            if (what.StartsWith("wall"))
            {
                // side view of a high bank being pushed into: solid ground, loose dirt on it, the machine (M) and the blade (/)
                int high = what.Length > 4 ? what[4] - '0' : 5; bool held = what.EndsWith("h");
                var w = new DozerRide(new EarthTerrain((x, z) => x >= 8 ? high : 0));
                if (held) { w = Level(w.E, 0.5, 0.1); } else { w.D.Lift = 0.02; w.Driver = t => (Go, default); }
                for (int k = 0; k < 6; k++)
                {
                    w.Run(4); var c = w.R.Sim.Cur;
                    double top = w.D.Pile.Tiles.Select(t => t.Ground.Top + t.H.Max()).DefaultIfEmpty().Max();
                    Console.WriteLine($"t {w.T:F0} x {c.X:F1} y {c.Y:F2} pitch {c.Pitch * 57.3:F0} v {c.Speed:F2} edge {w.D.Blade.Edge:F2} heap {w.D.Pile.Heap:F1} drag {w.D.Drag:F2} highest dirt {top:F1} lost {w.Lost():E0} blocked {w.R.Sim.BladeBlocked}");
                    foreach (int z in new[] { 0, 3 })
                        for (double y = high + 4; y > -1; y -= 0.5)
                        {
                            var sb = new StringBuilder(z == 0 ? "   middle " : "   beside "); bool any = false;
                            for (double x = c.X - 7; x < c.X + 9; x += 0.25)
                            {
                                int X = (int)Math.Floor(x); double f = w.E.Floor(X, z), l = 0;
                                var t = w.D.Pile.Tiles.FirstOrDefault(q => q.X == X && q.Z == z); if (t != null) { f = t.Ground.Top; l = t.H[4 + (int)((x - X) * 4)]; }
                                char ch = y - 0.25 < f - 0.01 ? '#' : y - 0.25 < f + l ? 'o' : z == 0 && Math.Abs(x - c.X) < 1.4 && y - 0.25 > c.Y && y - 0.25 < c.Y + 2 ? 'M' : z == 0 && Math.Abs(x - w.D.Blade.X) < 0.13 && y - 0.25 > w.D.Blade.Edge && y - 0.25 < w.D.Blade.Edge + 1.45 ? '/' : ' ';
                                any |= ch != ' '; sb.Append(ch);
                            }
                            if (any) Console.WriteLine(sb.ToString().TrimEnd());
                        }
                }
                return;
            }
            var e = new EarthTerrain((x, z) => what == "hill" && x > 12 ? Math.Min(6, Math.Floor((x - 12) / 2.0)) : what == "bank" && x > 12 ? 2 : 0);
            var d = new DozerRide(e);
            d.Driver = t => (t < 1 ? default : Go, new BladeInput { Lower = t < (what == "manual" ? 1.45 : 1) && t > 0.02 });
            d.D.Lift = what == "deep" ? 0 : 0.4; d.Run(1);
            if (what != "manual") { d.D.ToggleHold(); }
            Console.WriteLine($"edge {d.D.Blade.Edge:F2} hold {d.D.Holding} {d.D.HoldY} slope {d.D.Slope}");
            for (int i = 0; i < 6; i++)
            {
                d.Run(2);
                var l = d.Log[^1]; Console.WriteLine($"t {l.t:F1} x {l.x:F2} y {l.y:F2} pitch {l.pitch * 57.3:F1} v {l.v:F2} edge {l.edge:F2} heap {l.heap:F2} drag {l.drag:F2} loose {d.D.Pile.Loose:F2} held {d.D.Pile.Held:F2} dug {d.D.Pile.Dug:F1} placed {d.D.Pile.Placed:F1} lost {d.Lost():E1} blocked {d.R.Sim.BladeBlocked}");
                if (i == 1 || i == 5) Console.WriteLine(d.Map((int)l.x - 8, (int)l.x + 9, -5, 5));
            }
        }

        static double SumAll(DozerRide d) => d.E.Net.Values.Sum() + d.D.Pile.Loose + d.D.Pile.Held;

        /// <summary>Digs down to a held grade of so much, then drives.</summary>
        static DozerRide Level(EarthTerrain e, double depth, double secs)
        {
            var d = new DozerRide(e); d.D.Lift = 0.6 - depth;
            d.Driver = t => (t < 1 ? default : Go, new BladeInput { Lower = t < 0.6 });
            d.Run(1); d.D.ToggleHold(); d.Run(secs);
            return d;
        }

        static void D1_CutAndMound()
        {
            var d = Level(new EarthTerrain((x, z) => 0), 0.5, 12);
            double x1 = d.Log[^1].x;
            int off = 0, n = 0;
            for (int x = 5; x < x1 - 1; x++) for (int z = -1; z <= 2; z++) { n++; if (d.E.Floor(x, z) != -0.5 || d.D.Pile.LooseAt(x, z) > 0.02) off++; }
            if (off > 0) Console.WriteLine(d.Map(3, 20, -5, 6));
            double ridge = 0; for (int x = 5; x < x1 - 2; x++) foreach (int z in new[] { -4, -3, 3, 4, 5 }) ridge += d.E.Floor(x, z);
            double high = d.D.Pile.Tiles.Max(t => t.Ground.Top + t.H.Max());
            Add("D1", "bulldozer: cuts level, mounds up, leaves ridges beside", off == 0 && ridge > 5 && high > 1 && d.D.Pile.Heap > 6 && Math.Abs(d.Lost()) < 1e-6 && Math.Abs(SumAll(d)) < 1e-6,
                $"{off} of {n} blocks off level (drift {F(d.R.Sim.Cur.Z - 0.5, 3)}), ridges {F(ridge, 1)}, heap {F(d.D.Pile.Heap, 1)} up to {F(high, 2)}, held {F(d.D.Pile.Held, 2)}, lost {d.Lost():E0}", "0 off, ridges > 5, heap > 6, nothing lost");
            Add("D1b", "bulldozer: slows under the load, never stops", d.Log.Skip(90).Min(l => l.v) > 0.3 && d.Log.Skip(90).Max(l => l.v) > 2.2 && d.Log[^1].v < 2.5,
                $"{F(d.Log.Skip(90).Max(l => l.v), 1)} -> {F(d.Log[^1].v, 1)} b/s, least {F(d.Log.Skip(90).Min(l => l.v), 2)}", "slower, > 0.3");
        }

        static void D2_Spread()
        {
            // takes a heap along, then opens up half a block above the ground and drives on: a layer of exactly half a block
            var d = Level(new EarthTerrain((x, z) => 0), 0.5, 4);
            d.D.ToggleHold(); double x0 = d.Log[^1].x + 3.2;
            d.Driver = t => (Go, new BladeInput { Raise = d.D.Blade.Edge < 0.5 }); d.Run(0.9);
            d.D.ToggleHold(); d.D.SlopeIndex = 3; double hold = d.D.HoldY; d.Driver = t => (Go, default); d.Run(5);
            int half = 0, zero = 0, other = 0;
            for (int x = (int)x0 + 2; x < d.Log[^1].x; x++) for (int z = -1; z <= 2; z++) { double f = d.E.Floor(x, z); if (f == 0.5) half++; else if (f == 0) zero++; else other++; }
            Add("D2", "bulldozer: a raised blade spreads a level layer", half >= 10 && other == 0 && Math.Abs(d.Lost()) < 1e-6, $"held at {F(hold, 2)}: {half} blocks at 0.5, {zero} at 0, {other} else; heap left {F(d.D.Pile.Heap, 1)}", ">= 10 at 0.5, none higher");
        }

        static void D3_FillDitch()
        {
            var d = Level(new EarthTerrain((x, z) => x >= 14 && x < 17 ? -1.5 : 0), 0.5, 25);
            d.D.Pile.SettleAll();
            double left = 0; for (int x = 14; x < 17; x++) for (int z = -1; z <= 2; z++) left += Math.Max(0, -0.5 - d.E.Floor(x, z));
            Add("D3", "bulldozer: fills a ditch on the way and drives over it", left < 1.5 && d.Log[^1].x > 18 && d.Log.Min(l => l.y) > -1.2 && Math.Abs(SumAll(d)) < 1e-6, $"{F(left, 1)} blocks unfilled, at x {F(d.Log[^1].x, 1)}, lowest {F(d.Log.Min(l => l.y), 2)}", "< 1.5, past 18");
        }

        static void D4_Slopes()
        {
            string res = ""; bool ok = true;
            foreach (int idx in new[] { 1, 2, 4, 5 })
            {
                double g = Dozer.Slopes[idx];
                // out of a hill side for the falling grades, up a heap of its own for the rising ones: ground that follows the grade roughly
                var e = new EarthTerrain((x, z) => x < 4 ? 0 : Math.Round((x - 4) * g * 2 + ((x * 7 + z * 3) % 3 - 1) * 0.8) / 2 + 0.5);
                var d = new DozerRide(e); d.D.Lift = 0.1; d.Run(0.3); d.D.ToggleHold(); d.D.SlopeIndex = idx; d.Driver = t => (Go, default);
                d.Run(14);
                var a = d.Log[^1]; var b = d.Log[^301]; double made = (a.y - b.y) / (a.x - b.x);
                res += $"{F(g)}: {F(made, 2)} ({F(a.x, 0)} on)  "; ok &= Math.Abs(made - g) < 0.07 && a.x > 9;
            }
            Add("D4", "bulldozer: holds a slope", ok, res, "within 0.07 of the grade");
        }

        static void D5_Obstacles()
        {
            var rock = new EarthTerrain((x, z) => x >= 12 ? 1 : 0, (x, z) => x >= 12 ? 0 : 1);
            var d = Level(rock, 0.5, 14); double stop = d.Log[^1].x + 2.6;
            var low = new EarthTerrain((x, z) => 0, (x, z) => x >= 12 ? 0 : 1);
            var d2 = Level(low, 0.5, 14);
            // against the rock, blade up: it gets away over it
            d.D.ToggleHold(); d.Driver = t => (t % 14 < 1.5 ? default : Go, new BladeInput { Raise = true }); d.Run(9);
            Add("D5", "bulldozer: rock stops the blade, half a block it rides over, raising it frees it", stop > 11 && stop < 12.3 && rock.Net.GetValueOrDefault(0) == 0 && d2.Log[^1].x > 13 && d.Log[^1].x > 14, $"stopped at {F(stop, 2)} of 12, over the low one to {F(d2.Log[^1].x, 1)}, freed to {F(d.Log[^1].x, 1)}", "at the rock, > 13, > 14");
        }

        static void D9_HighBank()
        {
            // a bank three times as high as the blade caves in and is pushed on; one of rock that high holds it
            var e = new EarthTerrain((x, z) => x >= 12 ? 5 : 0); var d = Level(e, 0.5, 0.1); double high = 0;
            for (int i = 0; i < 150; i++) { d.Run(0.2); foreach (var t in d.D.Pile.Tiles) high = Math.Max(high, t.Ground.Top + t.H.Max()); }
            double held = 0, most = 0, last = d.Log[0].x; foreach (var l in d.Log.Skip(120)) { if (l.x - last < 0.05) { held += 1 / 60.0; most = Math.Max(most, held); } else { held = 0; last = l.x; } }
            var d2 = Level(new EarthTerrain((x, z) => x >= 12 ? 5 : 0, (x, z) => x >= 12 ? 0 : 1), 0.5, 14);
            Add("D9", "bulldozer: a high bank caves in, it does not stop for good", d.Log[^1].x > 14 && most < 2.5 && high < 7.3 && d2.Log[^1].x + 2.6 < 12.3 && Math.Abs(d.Lost()) < 1e-6 && Math.Abs(SumAll(d)) < 1e-6,
                $"30 s to x {F(d.Log[^1].x, 1)}, held up {F(most, 2)} s at most, dirt up to {F(high, 1)} (bank 5), heap {F(d.D.Pile.Heap, 1)}, lost {d.Lost():E0}, rock at {F(d2.Log[^1].x + 2.6, 2)}", "> 14, < 2.5 s, no towers");
        }

        static void D10_TreeFall()
        {
            // pushed at walking pace: leans with the blade, falls quicker and quicker, never swings back, its foot stays before the blade; left alone it falls too
            string text = ""; bool ok = true;
            foreach (var (height, speed) in new[] { (3.0, 2.0), (6.0, 2.0), (12.0, 2.0), (6.0, 0.0), (6.0, 8.0) })
            {
                var f = new TreeFall(height, 1.4); double t = 0, before = 0, landed = -1, behind = 0, jump = 0; int lands = 0;
                for (int i = 0; i < 600; i++)
                {
                    t += 1 / 60.0; double blade = speed * t;
                    if (f.Step(1 / 60.0, blade)) { landed = t; lands++; }
                    ok &= f.Angle >= before && f.Angle <= 1.4 + 1e-9; jump = Math.Max(jump, f.Angle - before); before = f.Angle;
                    if (speed > 0) behind = Math.Max(behind, blade - f.Foot - 0.7);
                }
                ok &= lands == 1 && landed > 0.5 && landed < 4 && jump < 0.12 && behind < 0.01;
                text += $"{F(height, 0)} high at {F(speed, 0)} b/s: {F(landed, 1)} s  ";
            }
            Add("D10", "bulldozer: a pushed tree tips over", ok, text, "down once in 0.5 .. 4 s, steadily, foot before the blade");
        }

        static void D11_Trailer()
        {
            // round a bend it follows at an angle, on the straight it comes back behind the machine
            var g = new Rig(Terrains.Flat(Mat.Soil), "bulldozer", "trailer", 0.5, 0, (t, s) => new BikeInput { Forward = true, Left = t > 2 && t < 4 });
            g.Run(4); double bent = g.FoldDeg; g.Run(8); double after = g.FoldDeg;
            Add("D11", "bulldozer: a trailer folds in a bend and straightens out", g.Finite && bent > 10 && Math.Abs(after) < 3, $"{F(bent, 0)} deg in the bend, {F(after, 1)} after it", "> 10, < 3");
        }

        static void D12_Bridge()
        {
            // a bridge three blocks wide over a gorge without a bottom: narrower than the blade, wide enough for the tracks
            var e = new EarthTerrain((x, z) => x < 6 || z >= -1 && z <= 1 ? 0 : -40) { Nothing = (x, z) => x >= 6 && (z < -1 || z > 1) };
            var d = new DozerRide(e); d.Driver = t => (Go, default); d.Run(8);
            Add("D12", "bulldozer: crosses a bridge narrower than its blade", d.Log[^1].x > 14 && d.Log.Min(l => l.y) > -0.1, $"at x {F(d.Log[^1].x, 1)}, lowest {F(d.Log.Min(l => l.y), 2)}", "past 14, stays on it");
        }

        static void D13_Resume()
        {
            // somebody else drove it away and changed its height: the grade of the earlier ride must not come back
            var d = Level(new EarthTerrain((x, z) => 0), 0.5, 3); d.D.SlopeIndex = 5;
            d.R.Sim.Reset(200.5, 0, 0.5, Scenarios.East); d.Driver = t => default; d.Run(1);
            Add("D13", "bulldozer: moved away, it holds no old grade", !d.D.Holding && Math.Abs(d.D.Blade.Edge - d.R.Sim.Cur.Y - d.D.Lift) < 0.1 && Math.Abs(d.D.HoldY) < 5, $"holding {d.D.Holding}, edge {F(d.D.Blade.Edge, 2)}, lift {F(d.D.Lift, 2)}", "not holding, edge at the lift");
        }

        static void D14_ClosedLand()
        {
            // the driver gets off while half of the heap lies on somebody's land: it goes beside it, none of it is lost
            var e = new EarthTerrain((x, z) => 0); var d = Level(e, 0.5, 12);
            e.Closed = (x, z) => z > 0;
            double loose = d.D.Pile.Loose + d.D.Pile.Held, put = d.D.Pile.Placed; d.D.Pile.SettleAll(); put = d.D.Pile.Placed - put;
            double high = 0; for (int x = -5; x < 90; x++) for (int z = -9; z < 10; z++) high = Math.Max(high, e.Floor(x, z));
            Add("D14", "bulldozer: dirt over closed land comes to rest beside it", loose > 8 && loose - put < 0.51 && high < 6, $"{F(loose, 1)} loose, {F(put, 1)} put down, up to {F(high, 1)} high", "all but a rest under half a block, < 6 high");
        }

        static void D6_Drive()
        {
            SimTuning t = Vehicles.Make("bulldozer");
            var top = new Ride(Terrains.Flat(Mat.Soil), t, 0.5, 0.5, Scenarios.East) { Rider = Throttle }; top.Sim.RoadGear = true; top.Run(6);
            var piv = new Ride(Terrains.Flat(Mat.Soil), t, 0.5, 0.5, Scenarios.East) { Rider = (a, s) => new BikeInput { Left = true } }; piv.Run(3);
            double turned = BikeState.WrapPi(piv.S.Last().Yaw - Scenarios.East), away = Math.Abs(piv.S.Last().X - 0.5) + Math.Abs(piv.S.Last().Z - 0.5);
            // half slabs at random, whole steps, stairs: up and down without a jolt, and smooth for the driver
            var rough = new Ride(new FnTerrain("rough", (x, z) => ((x * 73856093 ^ z * 19349663) >> 4 & 1) * 0.5), t, 0.5, 0.5, Scenarios.East) { Rider = Throttle }; rough.Run(10);
            double jolt = 0; for (int i = 2; i < rough.S.Count; i++) jolt = Math.Max(jolt, Math.Abs(rough.S[i].SeatY - 2 * rough.S[i - 1].SeatY + rough.S[i - 2].SeatY) * 3600);
            var stairs = new Ride(Terrains.Stairs(), t, -6, 0.5, Scenarios.East) { Rider = Throttle }; stairs.Run(60);
            var wall = new Ride(Terrains.Wall3(), t, 20, 0.5, Scenarios.East) { Rider = Throttle }; wall.Run(6);
            var cliff = new Ride(Terrains.Cliff10(), t, 14, 0.5, Scenarios.East) { Rider = Throttle }; cliff.Run(8);
            bool fin = new[] { top, piv, rough, stairs, wall, cliff }.All(r => r.S.All(s => s.Finite));
            Add("D6", "bulldozer: drives, turns on the spot, climbs", fin && Math.Abs(top.S.Last().HSpeed - 8) < 0.8 && turned > 1.5 && away < 0.05 && stairs.S.Last().X > 35 && wall.S.Last().X < 28.4 && Math.Abs(cliff.S.Last().Y + 10) < 0.05,
                $"top {F(top.S.Last().HSpeed, 1)}, 3 s left {F(turned * 57.3, 0)} deg (moved {F(away, 3)}), stairs x {F(stairs.S.Last().X, 1)} y {F(stairs.S.Max(s => s.Y), 1)}, wall at 30: {F(wall.S.Last().X, 1)}, cliff y {F(cliff.S.Last().Y, 1)}", "8 b/s, > 86 deg in place, over the stairs, held by the wall");
            Add("D6b", "bulldozer: random half slabs do not shake the driver", jolt < 60, $"seat acceleration up to {F(jolt, 0)} b/s2", "< 60");
        }

        static void D7_LongWork()
        {
            // ten minutes of wild work on rough mixed ground: nothing lost, nothing huge, quick enough
            var rnd = new Random(5);
            var e = new EarthTerrain((x, z) => Math.Round(8 * Terrains.Noise(x, z)) / 2 + (((x * 31 + z * 17) & 7) == 0 ? 0.5 : 0), (x, z) => (x / 6 + z / 9 & 3) switch { 0 => 1, 1 => 2, 2 => 3, _ => ((x + z) % 23 == 0 ? 0 : 1) });
            var d = new DozerRide(e); BikeInput b = Go; BladeInput l = default; double next = 0; int most = 0; double worst = 0;
            d.Driver = t =>
            {
                if (t >= next)
                {
                    next = t + 0.3 + rnd.NextDouble() * 2.5; int r = rnd.Next(10);
                    b = new BikeInput { Forward = r < 7, Backward = r == 8, Left = rnd.Next(4) == 0, Right = rnd.Next(4) == 0 };
                    l = new BladeInput { Lower = rnd.Next(4) == 0, Raise = rnd.Next(4) == 0 };
                    if (rnd.Next(12) == 0) d.D.ToggleHold();
                }
                most = Math.Max(most, d.D.Pile.Tiles.Count); worst = Math.Max(worst, d.D.Pile.Held);
                return (b, l);
            };
            var sw = System.Diagnostics.Stopwatch.StartNew(); double slowest = 0;
            for (int i = 0; i < 600; i++) { double t0 = sw.Elapsed.TotalMilliseconds; d.Run(1); slowest = Math.Max(slowest, (sw.Elapsed.TotalMilliseconds - t0) / 60); }
            bool finite = d.Log.All(q => double.IsFinite(q.x + q.y + q.pitch + q.edge + q.heap));
            double lost = SumAll(d); d.D.Pile.SettleAll(); double after = SumAll(d);
            var per = e.Net.Where(k => k.Key != 0).Select(k => k.Value + d.D.Pile.HeldByMaterial.Where(h => h.Key == k.Key).Sum(h => h.Value));
            Add("D7", "bulldozer: ten minutes of wild work", finite && Math.Abs(lost) < 1e-5 && Math.Abs(after) < 1e-5 && per.All(v => Math.Abs(v) < 1e-5) && worst < 4 && slowest < 1.5,
                $"dug {F(d.D.Pile.Dug, 0)}, lost {lost:E0}, held at most {F(worst, 2)}, {most} tiles, {F(sw.Elapsed.TotalMilliseconds / 36000)} ms a tick, slowest second {F(slowest)}", "nothing lost per material, held < 4, < 1.5 ms");
        }

        /// <summary>The scripted rides of the engine check are for wheels and jumps; the governed diesel has its own.</summary>
        static void D8_Engine()
        {
            EngineSpec spec = EngineTrace.Spec("bulldozer");
            var names = Enumerable.Range(0, spec.LayerCount).Select(spec.LayerName).Concat(new[] { "start", "stop", "start2", "start3" });
            string missing = string.Join(" ", names.Where(n => !System.IO.File.Exists(EngineTrace.FilePath(spec, n))));
            var e = new EngineAudio(spec);
            double lo = 9, hi = 0, far = 0;
            float After(float seconds, float throttle, float load, float speed)
            {
                for (int i = 0; i < seconds * 60; i++)
                {
                    e.Update(1 / 60f, new EngineInput { Speed = speed, Throttle = throttle, EngineLoad = load, TopSpeed = 8 });
                    double p = 0; for (int k = 0; k < e.Weight.Length; k++) { p += e.Weight[k] * e.Weight[k]; if (e.Weight[k] > 0.3f && e.Rpm > spec.IdleRpm * 1.2f && k < e.Weight.Length - 1) far = Math.Max(far, Math.Abs(Math.Log(e.Pitch[k]))); }
                    lo = Math.Min(lo, p); hi = Math.Max(hi, p);
                }
                return e.Rpm;
            }
            float idle = After(3, 0, 0, 0), free = After(4, 1, 0.2f, 3), full = After(4, 1, 1, 1.5f), back = After(4, 1, 0.2f, 3), off = After(5, 0, 0, 0);
            Add("D8", "bulldozer: engine", missing == "" && idle < 800 && free > 1900 && full < 0.8 * free && full > 1000 && back > 1900 && off < 820 && lo > 0.49 && hi < 2.01 && far < Math.Log(1.4),
                $"idle {F(idle, 0)}, light load {F(free, 0)}, full blade {F(full, 0)}, raised again {F(back, 0)}, let go {F(off, 0)} rpm, mix power {F(lo, 2)}..{F(hi, 2)}, pitch <= x{F(Math.Exp(far), 2)}" + (missing == "" ? "" : ", missing " + missing),
                "governed revs that a full blade pulls down, all files");
        }
    }
}
