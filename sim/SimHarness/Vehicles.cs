using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using DirtBike.Sim;

namespace SimHarness
{
    /// <summary>
    /// The vehicle types (0.302) for the harness: reads the same <c>attributes.vehicle</c> block of
    /// assets/modernvehicles/entities/&lt;name&gt;.json that the mod's VehicleProfile reads (scale = multipliers on the
    /// defaults, set = absolute values), so the offline tests ride exactly the shipped tuning.
    /// <c>--vehicle &lt;name&gt;</c> anywhere on the command line makes every ride use that vehicle;
    /// <c>--vehicles</c> prints a side-by-side comparison.
    /// </summary>
    static class Vehicles
    {
        public static readonly string[] Names = { "dirtbike", "enduro", "atv", "golfcart", "utv", "farmutv", "buggy", "snowmobile", "clunker", "pickup" };

        static string EntitiesDir
        {
            get
            {
                string d = AppContext.BaseDirectory;
                for (int i = 0; i < 10 && d != null; i++)
                {
                    string c = Path.Combine(d, "assets", "modernvehicles", "entities");
                    if (Directory.Exists(c)) return c;
                    d = Path.GetDirectoryName(d.TrimEnd(Path.DirectorySeparatorChar));
                }
                return Path.Combine("assets", "modernvehicles", "entities");
            }
        }

        public static SimTuning Make(string name)
        {
            var t = new SimTuning();
            if (name == "dirtbike") return t;
            string path = Path.Combine(EntitiesDir, name + ".json");
            if (!File.Exists(path)) throw new FileNotFoundException("no vehicle " + name, path);
            string text = Regex.Replace(File.ReadAllText(path), @"//[^\n]*", "");
            int v = Regex.Match(text, @"\bvehicle\s*:\s*\{").Index;
            if (v <= 0) return t;
            foreach (var (f, x) in Fields(Block(text, v, "scale"))) f.SetValue(t, (float)f.GetValue(t) * x);
            foreach (var (f, x) in Fields(Block(text, v, "set"))) f.SetValue(t, x);
            t.Surfaces = Surfaces(Block(text, v, "surfaces"));
            if (t.JumpMaxVelocity < t.JumpMinVelocity) t.JumpMaxVelocity = t.JumpMinVelocity;
            if (t.MomentumStepHeight < t.StepHeight) t.MomentumStepHeight = t.StepHeight;
            return t;
        }

        static SurfaceProps?[] Surfaces(string block)
        {
            if (block.Length == 0) return null;
            var rows = new SurfaceProps?[Enum.GetValues(typeof(SurfaceKind)).Length];
            foreach (Match m in Regex.Matches(block, @"(\w+)\s*:\s*\{([^}]*)\}"))
            {
                var kind = (SurfaceKind)Enum.Parse(typeof(SurfaceKind), m.Groups[1].Value);
                SurfaceProps p = Mat.All.First(a => a.Kind == kind);
                foreach (Match f in Regex.Matches(m.Groups[2].Value, @"(\w+)\s*:\s*(\d+(?:\.\d+)?)"))
                {
                    float x = float.Parse(f.Groups[2].Value, CultureInfo.InvariantCulture);
                    switch (f.Groups[1].Value)
                    {
                        case "grip": p.Grip = x; break;
                        case "drag": p.Drag = x; break;
                        case "sink": p.Sink = x; break;
                        case "roughness": p.Roughness = x; break;
                        default: throw new Exception("surface key '" + f.Groups[1].Value + "'");
                    }
                }
                rows[(int)kind] = p;
            }
            return rows;
        }

        /// <summary>One number of a block such as tow or trailer.</summary>
        public static double Number(string name, string block, string key)
        {
            string text = Regex.Replace(File.ReadAllText(Path.Combine(EntitiesDir, name + ".json")), @"//[^\n]*", "");
            var m = Regex.Match(Block(text, 0, block), @"\b" + key + @"\s*:\s*(-?\d+(?:\.\d+)?)");
            if (!m.Success) throw new Exception($"{name}: no {block}.{key}");
            return double.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
        }

        static string Block(string text, int from, string key)
        {
            var m = new Regex(@"\b" + key + @"\s*:\s*\{").Match(text, from);
            if (!m.Success) return "";
            int start = m.Index + m.Length, depth = 1, i = start;
            for (; i < text.Length && depth > 0; i++) depth += text[i] == '{' ? 1 : text[i] == '}' ? -1 : 0;
            return text.Substring(start, i - 1 - start);
        }

        static IEnumerable<(System.Reflection.FieldInfo, float)> Fields(string block)
        {
            foreach (Match m in Regex.Matches(block, @"(\w+)\s*:\s*(-?\d+(?:\.\d+)?)"))
            {
                var f = typeof(SimTuning).GetField(m.Groups[1].Value);
                if (f == null || f.FieldType != typeof(float)) throw new Exception("vehicle key '" + m.Groups[1].Value + "' is not a SimTuning float");
                yield return (f, float.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture));
            }
        }

        static string F(double v, int d = 2) => double.IsNaN(v) ? "-" : v.ToString("F" + d, CultureInfo.InvariantCulture);

        /// <summary>Side slope: the ground rises 1 block every 2 blocks to the left (+z), riding east along it.</summary>
        static TestTerrain SideSlope(SurfaceProps m) => new FnTerrain("sideslope", (x, z) => (int)Math.Floor(z / 2.0), (x, z) => m);

        /// <summary>One steady turn: full lock at a held speed (or flat out).</summary>
        public struct Turn { public double Speed, Radius, RearRadius, Slip, Rate; }

        /// <summary>Holds this speed with the wheel turned over to the left and measures the circle after it has settled.</summary>
        public static Turn SteadyTurn(SimTuning t, double speed, SurfaceProps ground, bool flatOut = false)
        {
            var r = new Ride(Terrains.Flat(ground), t, 0.5, 0.5, Scenarios.East).WithSpeed(speed);
            r.Rider = (tt, s) => new BikeInput { Left = tt > 0.5, Forward = flatOut || Math.Sqrt(s.VelX * s.VelX + s.VelZ * s.VelZ) < speed };
            r.Run(5);
            double sum = 0, turned = 0, rear = 0, slip = 0; int n = 0;
            for (int i = r.S.Count - 90; i < r.S.Count; i++)
            {
                Sample a = r.S[i - 1], b = r.S[i];
                double Rx(Sample s) => s.X + Math.Sin(s.Yaw) * t.WheelRear;
                double Rz(Sample s) => s.Z + Math.Cos(s.Yaw) * t.WheelRear;
                sum += Math.Sqrt((b.X - a.X) * (b.X - a.X) + (b.Z - a.Z) * (b.Z - a.Z));
                double dx = Rx(b) - Rx(a), dz = Rz(b) - Rz(a);
                rear += Math.Sqrt(dx * dx + dz * dz);
                turned += BikeState.WrapPi(b.Yaw - a.Yaw);
                slip += BikeState.WrapPi(Math.Atan2(dx, dz) - 0.5 * (a.Yaw + b.Yaw - (Math.Abs(b.Yaw - a.Yaw) > 3 ? 2 * Math.PI : 0)));
                n++;
            }
            return new Turn { Speed = sum / n * 60, Radius = sum / Math.Abs(turned), RearRadius = rear / Math.Abs(turned), Slip = slip / n * 180 / Math.PI, Rate = turned / n * 60 };
        }

        static void Turns(SimTuning t)
        {
            foreach (double v in new[] { 2.0, 5, 10, 16, 0.95 * t.MaxSpeed })
            {
                if (v > t.MaxSpeed) continue;
                Turn a = SteadyTurn(t, v, Mat.Soil), i = SteadyTurn(t, v, Mat.Ice);
                Console.WriteLine($"  turn @{F(v, 0)}: speed {F(a.Speed, 1)} radius {F(a.Radius, 1)} (rear axle {F(a.RearRadius, 1)}, slips {F(a.Slip, 1)} deg) {F(a.Rate, 2)} rad/s | ice: speed {F(i.Speed, 1)} radius {F(i.Radius, 1)} slips {F(i.Slip, 1)} deg");
            }
            Turn f = SteadyTurn(t, 0.95 * t.MaxSpeed, Mat.Soil, true);
            Console.WriteLine($"  flat out: speed {F(f.Speed, 1)} radius {F(f.Radius, 1)} slips {F(f.Slip, 1)} deg {F(f.Rate, 2)} rad/s");
            var st = new Ride(Terrains.Flat(), t, 0.5, 0.5, Scenarios.East) { Rider = (tt, s) => new BikeInput { Left = true } };
            st.Run(2);
            var go = new Ride(Terrains.Flat(), t, 0.5, 0.5, Scenarios.East) { Rider = (tt, s) => new BikeInput { Left = true, Forward = true } };
            go.Run(2);
            var back = new Ride(Terrains.Flat(), t, 0.5, 0.5, Scenarios.East) { Rider = (tt, s) => new BikeInput { Left = true, Backward = true } };
            back.Run(2);
            double Deg(Ride r) => BikeState.WrapPi(r.S.Last().Yaw - Scenarios.East) * 180 / Math.PI;
            Console.WriteLine($"  standing with the wheel over: {F(Deg(st), 1)} deg; from rest, left + throttle 2 s: {F(Deg(go), 0)} deg, {F(go.S.Last().HSpeed, 1)} b/s; left + reverse 2 s: {F(Deg(back), 0)} deg, {F(back.S.Last().HSpeed, 1)} b/s");
        }

        /// <summary>--vehicles [name...] [--set Field=value]... [--only part,...]</summary>
        public static void Report(string[] args)
        {
            var names = new List<string>(); var sets = new List<string[]>(); var only = new HashSet<string>();
            for (int i = 1; i < args.Length; i++)
            {
                if (args[i] == "--set" && i + 1 < args.Length) sets.Add(args[++i].Split('='));
                else if (args[i] == "--only" && i + 1 < args.Length) foreach (string o in args[++i].Split(',')) only.Add(o);
                else names.Add(args[i]);
            }
            bool Want(string part) => only.Count == 0 || only.Contains(part);
            foreach (string name in names.Count > 0 ? names.ToArray() : Names)
            {
                SimTuning t = Make(name);
                foreach (var kv in sets) { var f = typeof(SimTuning).GetField(kv[0]); f.SetValue(t, Convert.ChangeType(kv[1], f.FieldType, CultureInfo.InvariantCulture)); }
                Console.WriteLine($"== {name}");
                if (Want("speed")) {
                double top = Feel.FlatTop(false, t), boost = Feel.FlatTop(true, t);
                // 0 -> 20 b/s, full throttle on flat soil
                var acc = new Ride(Terrains.Flat(Mat.Soil), t, 0.5, 0.5, Scenarios.East) { Rider = (tt, s) => new BikeInput { Forward = true } };
                acc.Run(8);
                int i20 = acc.S.FindIndex(s => s.HSpeed >= 20); double t20 = i20 < 0 ? double.NaN : acc.S[i20].T;
                int i10 = acc.S.FindIndex(s => s.HSpeed >= 10); double t10 = i10 < 0 ? double.NaN : acc.S[i10].T;
                Console.WriteLine($"  top {F(top, 1)} / boost {F(boost, 1)} b/s, 0->10 in {F(t10)} s, 0->20 in {F(t20)} s");
                }
                if (Want("turn")) Turns(t);
                if (Want("air")) {

                var l28 = Feel.Lip("ramp6", 28, t); var k28 = Feel.Lip("kicker6", 28, t); var l44 = Feel.Lip("ramp6", 44, t);
                Console.WriteLine($"  ramp6 @28 air {F(l28.Air)} s apex {F(l28.Apex - 6)} | @44 air {F(l44.Air)} apex {F(l44.Apex - 6)} | kicker6 @28 air {F(k28.Air)} apex {F(k28.Apex - 6)}");
                var b = Feel.RampBase(44, t);
                Console.WriteLine($"  ramp base @44: comp {F(100 * b.CompF, 0)}/{F(100 * b.CompR, 0)}% bottom-out {b.BottomOut} seat dip {F(b.Dip)} recover {F(b.Recover)} s");

                // standing full jump on flat
                var j = new Ride(Terrains.Flat(), t, 0.5, 0.5, Scenarios.East);
                j.Run(1.0);
                double y0 = j.S.Last().Y, js = j.T;
                j.Rider = (tt, s) => new BikeInput { Jump = tt >= js && tt < js + 0.8 };
                j.Run(3);
                var jf = Feel.FirstFlight(j.S, -100);
                Console.WriteLine($"  full jump: {F(jf.Apex - y0)} blocks, {F(jf.Air)} s");
                }

                string Steps(int h, double v)
                {
                    var r = new Ride(Terrains.Terrace(h), t, 0.5, 0.5, Scenarios.East);
                    r.WithSpeed(v); r.Rider = Feel.Hold(v); r.Run(Math.Max(3, 45.0 / Math.Max(4, v)));
                    bool up = r.S.Any(s => s.X > 33 && s.Y > h - 0.6 && !s.Airborne);
                    return up ? "climbs" : "wall";
                }
                if (Want("steps")) Console.WriteLine($"  steps: 2@6 {Steps(2, 6)}, 2@20 {Steps(2, 20)}, 3@10 {Steps(3, 10)}, 3@28 {Steps(3, 28)}, 4@44 {Steps(4, 44)}");

                // full-lock turn: slip (drift), body lean, turn radius
                string Turn(SurfaceProps m, bool sprint)
                {
                    var r = new Ride(Terrains.Flat(m), t, 0.5, 0.5, Scenarios.East);
                    r.WithSpeed(sprint ? 40 : 22);
                    r.Rider = (tt, s) => new BikeInput { Forward = true, Sprint = sprint, Left = tt > 0.5 };
                    double maxSlip = 0, sumLean = 0, sumRate = 0, sumV = 0; int n = 0; float yawPrev = r.Sim.Cur.Yaw;
                    for (int k = 0; k < 4 * 60; k++)
                    {
                        r.Run(1.0 / 60);
                        var c = r.Sim.Cur;
                        double rate = (c.Yaw - yawPrev) * 60; yawPrev = c.Yaw;
                        if (r.T < 1.5) continue;
                        maxSlip = Math.Max(maxSlip, Math.Abs(c.SlipAngle) * 180 / Math.PI);
                        sumLean += c.Lean * 180 / Math.PI; sumRate += Math.Abs(rate); sumV += Math.Sqrt(c.VelX * c.VelX + c.VelZ * c.VelZ); n++;
                    }
                    return $"slip {F(maxSlip, 1)} deg lean {F(sumLean / n, 1)} deg (left turn, heading z {F(r.Sim.Cur.Z - 0.5, 1)}) radius {F(sumV / Math.Max(1e-6, sumRate), 1)}";
                }
                if (Want("turn")) Console.WriteLine($"  turn soil@22: {Turn(Mat.Soil, false)} | sand boost: {Turn(Mat.Sand, true)} | ice@22: {Turn(Mat.Ice, false)}");

                // side slope: body roll and downhill drift riding along it
                string Side(SurfaceProps m)
                {
                    var r = new Ride(SideSlope(m), t, 0.5, 10.5, Scenarios.East);
                    r.WithSpeed(20); r.Rider = Ride.Cruise(20); r.Run(4);
                    var on = r.S.Where(s => s.T > 1).ToList();
                    return $"lean {F(on.Average(s => s.Lean * 180 / Math.PI), 1)} deg, drift {F(r.S.Last().Z - 10.5, 1)} blocks";
                }
                if (Want("side")) Console.WriteLine($"  side slope 1:2 @20 soil: {Side(Mat.Soil)} | ice: {Side(Mat.Ice)}");

                if (Want("real")) foreach (double sp in new[] { 28.0, 44.0 })
                {
                    var route = RealRides.Routes().First(r => r.Name.StartsWith("gentle-curves"));
                    var m = RealRides.RideRoute(route, sp, t);
                    Console.WriteLine($"  real {route.Name} @{sp}: {m.Line(t.Gravity)}");
                }
            }
        }
    }
}
