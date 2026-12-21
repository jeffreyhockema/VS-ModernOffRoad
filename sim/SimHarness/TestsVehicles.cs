using System;
using System.Collections.Generic;
using System.Linq;
using DirtBike.Sim;

namespace SimHarness
{
    /// <summary>
    /// The golf cart and the UTV (0.500): the shipped tuning of assets/modernvehicles/entities/&lt;name&gt;.json does what the
    /// vehicle is meant to do, and their wide, long footprints collide like it.
    /// </summary>
    static partial class Tests
    {
        static readonly string[] Wide = { "golfcart", "utv" };

        static Ride OnTerrain(TestTerrain terr, string vehicle, double x, double z, double v, double secs, Func<double, BikeState, BikeInput> rider)
        {
            var r = new Ride(terr, Vehicles.Make(vehicle), x, z, Scenarios.East).WithSpeed(v);
            r.Rider = rider;
            r.Run(secs);
            return r;
        }

        static readonly Func<double, BikeState, BikeInput> Throttle = (t, s) => new BikeInput { Forward = true };
        static readonly Func<double, BikeState, BikeInput> Boost = (t, s) => new BikeInput { Forward = true, Sprint = true };

        /// <summary>Highest point of a full standing jump above the standing height.</summary>
        static double JumpHeight(string vehicle)
        {
            var j = new Ride(Terrains.Flat(), Vehicles.Make(vehicle), 0.5, 0.5, Scenarios.East);
            j.Run(1.0);
            double y0 = j.S.Last().Y;
            j.Rider = (t, s) => new BikeInput { Jump = t >= 1 && t < 1.8 };
            j.Run(3);
            return j.S.Max(s => s.Y) - y0;
        }

        static void V1_Speeds()
        {
            double gn = Feel.FlatTop(false, Vehicles.Make("golfcart")), gb = Feel.FlatTop(true, Vehicles.Make("golfcart"));
            double un = Feel.FlatTop(false, Vehicles.Make("utv")), ub = Feel.FlatTop(true, Vehicles.Make("utv"));
            double an = Feel.FlatTop(false, Vehicles.Make("atv")), ab = Feel.FlatTop(true, Vehicles.Make("atv"));
            bool pass = gn > 10.3 && gn < 11.7 && gb > 14.2 && gb < 15.8 && un > 30 && un < 32 && ub > 46.5 && ub < 49.5 && un > an && ub > ab;
            Add("V1", "golf cart / UTV top speed and boost", pass, $"cart {F(gn, 1)} / {F(gb, 1)}, utv {F(un, 1)} / {F(ub, 1)} (atv {F(an, 1)} / {F(ab, 1)})", "11 / 15, 31 / 48, UTV the fastest four-wheeler");
        }

        static void V2_Climbing()
        {
            bool Up(string v, int h, double speed, Func<double, BikeState, BikeInput> rider)
                => OnTerrain(Terrains.Terrace(h), v, 10, 0.5, speed, 8, rider).S.Any(s => s.X > 33 && s.Y > h - 0.6 && !s.Airborne);
            // the slowest of several starts, also with the bumper against the first step (the nose overhangs the wheels)
            double Stairs(string v)
            {
                double worst = 0;
                foreach (double x0 in new[] { -8, -2.6, -2.2, -1.8, -1.4 })
                    foreach (float yaw in new[] { Scenarios.East, Scenarios.East + 0.3f })
                    {
                        var r = new Ride(Terrains.Stairs(), Vehicles.Make(v), x0, 0.5, yaw) { Rider = Throttle };
                        r.Run(12);
                        int i = r.S.FindIndex(s => s.X > 28);
                        worst = Math.Max(worst, i < 0 ? 99 : r.S[i].T);
                    }
                return worst;
            }
            bool c1 = Up("golfcart", 1, 2, Throttle), c2 = Up("golfcart", 2, 15, Boost), u2 = Up("utv", 2, 18, Throttle), u3 = Up("utv", 3, 31, Throttle), u4 = Up("utv", 4, 48, Boost);
            double cs = Stairs("golfcart"), us = Stairs("utv");
            Add("V2", "golf cart / UTV: steps, 30-block 1:1 staircase from a standstill", c1 && !c2 && u2 && u3 && !u4 && cs < 10 && us < 6,
                $"cart 1@2 {c1}, 2@15 {c2}, stairs {F(cs, 1)} s; utv 2@18 {u2}, 3@31 {u3}, 4@48 {u4}, stairs {F(us, 1)} s",
                "cart climbs 1, not 2; UTV 3, not 4; both climb the stairs");
        }

        static void V3_Jumps()
        {
            double g = JumpHeight("golfcart"), u = JumpHeight("utv"), a = JumpHeight("atv");
            // a UTV lands flat: pitch against level ground at touchdown after a flat-top jump off a 6-block ramp
            var r = OnTerrain(Scenarios.TerrainByName("ramp6"), "utv", -30, 0.5, 31, 5, Throttle);
            int i = r.S.FindIndex(s => s.X > 7 && s.Landed);
            double pitch = i < 0 ? double.NaN : Math.Abs(r.S[i].Pitch) * 180 / Math.PI;
            Add("V3", "standing jump heights; UTV lands a ramp jump flat", g > 0.4 && g < 1.2 && u > 3 && u < a && pitch < 12,
                $"cart {F(g, 2)}, utv {F(u, 2)}, atv {F(a, 2)} blocks; utv touchdown pitch {F(pitch, 1)} deg", "cart 0.4-1.2, utv 3..atv; pitch < 12 deg");
        }

        static void V4_Stability()
        {
            var bad = new List<string>(); string info = "";
            foreach (string v in Wide)
                foreach (string terr in new[] { "hills", "washboard", "stairs" })
                {
                    Ride r = new Ride(Scenarios.TerrainByName(terr), Vehicles.Make(v), terr == "hills" ? 0.5 : -20, 0.5, Scenarios.East);
                    r.Rider = Ride.Cruise(44, Ride.Weave);
                    r.Run(40);
                    double p = r.S.Max(s => Math.Abs(s.Pitch)) * 180 / Math.PI, l = r.S.Max(s => Math.Abs(s.Lean)) * 180 / Math.PI, d = WheelDepth(r);
                    info += $"{v} {terr}: pitch {F(p, 0)} lean {F(l, 0)} depth {F(d, 2)}; ";
                    if (!AllFinite(r) || p > 62 || l > 50 || d > 0.6) bad.Add(v + " " + terr);
                }
            Add("V4", "golf cart / UTV: boost and weave on hills, washboard, stairs", bad.Count == 0, info.TrimEnd(' ', ';'), "finite, never over, depth < 0.6");
        }

        static void V5_SideSlope()
        {
            var bad = new List<string>(); string info = "";
            foreach (string v in Wide)
                foreach (bool ice in new[] { false, true })
                {
                    var side = new FnTerrain("sideslope", (x, z) => (int)Math.Floor(z / 2.0), (x, z) => ice ? Mat.Ice : Mat.Soil);
                    Ride r = OnTerrain(side, v, 0.5, 10.5, 10, 6, Ride.Cruise(10));
                    double lean = r.S.Where(s => s.T > 1).Average(s => s.Lean) * 180 / Math.PI, drift = r.S.Last().Z - 10.5;
                    info += $"{v} {(ice ? "ice" : "soil")}: lean {F(lean, 1)} drift {F(drift, 2)}; ";
                    if (!AllFinite(r) || lean < 15 || lean > 30 || Math.Abs(drift) > 1 || r.S.Last().X < 45) bad.Add(v);
                }
            Add("V5", "golf cart / UTV riding along a 1:2 side slope", bad.Count == 0, info.TrimEnd(' ', ';'), "sits on the slope (15-30 deg), drift < 1 block, keeps going");
        }

        /// <summary>Blocks must not fit between the footprint's sample points, yet openings of its own width stay open.</summary>
        static void V6_Footprint()
        {
            string info = ""; bool pass = true;
            foreach (string v in Wide)
            {
                SimTuning t = Vehicles.Make(v);
                double hw = t.FootprintHalfWidth, worst = 0;
                // a single trunk (1 x 1, 5 high) met at every sideways offset the body covers
                for (double off = -hw + 0.05; off < 1 + hw - 0.05; off += 0.1)
                {
                    Ride r = OnTerrain(new FnTerrain("trunk", (x, z) => x == 30 && z == 0 ? 5 : 0), v, 15.5, off, t.MaxSpeed * 0.9, 4, Throttle);
                    // deepest overlap of the trunk with the body rectangle (the body follows its heading, so use its frame)
                    foreach (Sample s in r.S)
                    {
                        double dx = 30.5 - s.X, dz = 0.5 - s.Z, along = dx * Math.Sin(s.Yaw) + dz * Math.Cos(s.Yaw), across = dx * Math.Cos(s.Yaw) - dz * Math.Sin(s.Yaw);
                        if (Math.Abs(across) < hw - 0.05) worst = Math.Max(worst, along < t.NoseOffset && along > t.TailOffset ? Math.Min(t.NoseOffset - along, along - t.TailOffset) : 0);
                    }
                }
                // passages: 2 wide and 2 high open, 1 wide shut
                bool Through(int width, int height)
                {
                    var alley = new FnTerrain("alley", (x, z) => x >= 30 && x < 36 && (z < 0 || z >= width) ? 5 : 0);
                    var roofed = new RoofedTerrain(alley, (x, z) => x >= 30 && x < 36 ? height : double.PositiveInfinity);
                    return OnTerrain(roofed, v, 20.5, width / 2.0, 6, 8, Throttle).S.Any(s => s.X > 40);
                }
                bool w2 = Through(2, 2), w1 = Through(1, 3);
                info += $"{v}: trunk centre inside by {F(worst, 2)}, 2x2 gate {w2}, 1-wide gate {w1}; ";
                pass &= worst < 0.05 && w2 && !w1;
            }
            Add("V6", "golf cart / UTV footprint: trunks stop it, a 2 x 2 gate lets it through", pass, info.TrimEnd(' ', ';'), "no trunk centre inside the body, 2x2 open, 1 wide shut");
        }

        /// <summary>Another terrain with ceilings.</summary>
        sealed class RoofedTerrain : TestTerrain
        {
            readonly TestTerrain inner; readonly Func<int, int, double> ceiling;
            public RoofedTerrain(TestTerrain inner, Func<int, int, double> ceiling) { this.inner = inner; this.ceiling = ceiling; Name = inner.Name + "-roofed"; }
            public override double Floor(int x, int z) => inner.Floor(x, z);
            public override SurfaceProps Material(int x, int z) => inner.Material(x, z);
            public override double Ceiling(int x, int z) => ceiling(x, z);
        }
    }
}
