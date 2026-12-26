using System;
using System.Collections.Generic;

namespace DirtBike.Sim
{
    /// <summary>
    /// The strip of blocks a towed implement works while it rolls: every block whose middle passes under the working line, each once per
    /// pass. The line lies <see cref="At"/> ahead of the axle and its middle <see cref="Side"/> to the left of it.
    /// </summary>
    public sealed class Swath
    {
        public double At, Side, Width = 3;
        const double Step = 0.25, Thick = 0.3, Slack = 0.05;
        /// <summary>A jump further than this is no drive.</summary>
        const double Jump = 3;
        double px, pz, pyaw;
        bool known;
        readonly HashSet<(int x, int z)> recent = new HashSet<(int, int)>();
        readonly List<(int x, int z)> gone = new List<(int, int)>();

        public void Reset() { known = false; recent.Clear(); }

        /// <summary>The axle has moved to here; <paramref name="cells"/> gets the blocks the line has come over since the last call (nothing on the first one).</summary>
        public void Advance(double x, double z, double yaw, List<(int x, int z)> cells)
        {
            if (known)
            {
                double dx = x - px, dz = z - pz, turn = Math.IEEERemainder(yaw - pyaw, 2 * Math.PI);
                double way = Math.Sqrt(dx * dx + dz * dz);
                if (way > Jump) Reset();
                else
                {
                    // the ends of the line swing out further than the axle rolls
                    double reach = Math.Abs(At) + Math.Abs(Side) + Width / 2;
                    int n = Math.Max(1, (int)Math.Ceiling((way + Math.Abs(turn) * reach) / Step));
                    for (int i = 1; i <= n; i++) { double k = (double)i / n; At1(px + dx * k, pz + dz * k, pyaw + turn * k, cells); }
                }
            }
            known = true; px = x; pz = z; pyaw = yaw;
            Forget();
        }

        /// <summary>Middle of the working line for an axle standing here.</summary>
        public void Middle(double x, double z, double yaw, out double mx, out double mz)
        {
            double fx = Math.Sin(yaw), fz = Math.Cos(yaw);
            mx = x + fx * At + fz * Side; mz = z + fz * At - fx * Side;
        }

        void At1(double x, double z, double yaw, List<(int x, int z)> cells)
        {
            double fx = Math.Sin(yaw), fz = Math.Cos(yaw), half = Width / 2 - Slack, r = half + 1;
            Middle(x, z, yaw, out double mx, out double mz);
            for (int bx = (int)Math.Floor(mx - r); bx <= (int)Math.Floor(mx + r); bx++)
                for (int bz = (int)Math.Floor(mz - r); bz <= (int)Math.Floor(mz + r); bz++)
                {
                    double dx = bx + 0.5 - mx, dz = bz + 0.5 - mz;
                    if (Math.Abs(dx * fx + dz * fz) > Thick || Math.Abs(dx * fz - dz * fx) > half) continue;
                    if (recent.Add((bx, bz))) cells.Add((bx, bz));
                }
        }

        /// <summary>Blocks the line has left behind may be worked again on the next pass.</summary>
        void Forget()
        {
            if (recent.Count == 0) return;
            Middle(px, pz, pyaw, out double mx, out double mz);
            double far = Width / 2 + 2;
            gone.Clear();
            foreach (var c in recent) { double dx = c.x + 0.5 - mx, dz = c.z + 0.5 - mz; if (dx * dx + dz * dz > far * far) gone.Add(c); }
            foreach (var c in gone) recent.Remove(c);
        }
    }

    /// <summary>
    /// Keeps a tractor straight on the rows of blocks: along the nearest compass direction, so that the implement's strip lies exactly on whole
    /// blocks and, after a turn at the end of the field, right beside the last strip.
    /// </summary>
    public sealed class RowHold
    {
        /// <summary>Of the implement: middle of its strip to the left of the tractor, blocks, and how wide it is.</summary>
        public double Side, Width = 3;
        public bool On { get; private set; }
        /// <summary>Heading that is held: 0..3 = quarter turns.</summary>
        public int Quarter { get; private set; }
        /// <summary>The block column in the middle of the strip (its x when driving along z and the other way round).</summary>
        public int Lane { get; private set; }

        /// <summary>A key held this long takes the wheel back; shorter moves the strip over by one block.</summary>
        public const double TapTime = 0.3;
        const double Remember = 64;

        bool haveLast, lastAlongZ;
        int lastLane;
        double lastAlong, onX, onZ;
        double leftHeld, rightHeld;

        static double Yaw(int quarter) => quarter * Math.PI / 2;
        static bool AlongZ(int quarter) => (quarter & 1) == 0;
        /// <summary>Which way "left" counts on the axis across: yaw 0 looks to +z with +x on its left.</summary>
        static int LeftSign(int quarter) => quarter == 0 || quarter == 3 ? 1 : -1;

        public void Start(double x, double z, double yaw)
        {
            Quarter = ((int)Math.Round(yaw / (Math.PI / 2)) % 4 + 4) % 4;
            bool alongZ = AlongZ(Quarter);
            double across = (alongZ ? x : z) + Side * LeftSign(Quarter), along = alongZ ? z : x;
            Lane = Middle(across);
            if (haveLast && lastAlongZ == alongZ && Math.Abs(across - lastLane) < Remember && Math.Abs(along - lastAlong) < Remember)
            {
                int w = Math.Max(1, (int)Math.Round(Width));
                double strips = (across - Offset - lastLane) / w; int n = (int)Math.Round(strips);
                // the tightest turn comes out two strips away: that means the next one, not the one after it
                if (Side == 0 && Math.Abs(strips) > 0.5 && Math.Abs(strips) < 2.5) n = Math.Sign(strips);
                Lane = lastLane + n * w;
            }
            On = true; onX = x; onZ = z; leftHeld = rightHeld = 0;
        }

        /// <summary>A strip an even number of blocks wide has its middle on an edge between two.</summary>
        double Offset => ((int)Math.Round(Width) & 1) == 1 ? 0.5 : 0;
        int Middle(double across) => (int)Math.Round(across - Offset);

        public void Stop() { On = false; }
        /// <summary>Another field, another implement: the next strip starts wherever the tractor stands.</summary>
        public void ForgetLast() { haveLast = false; }

        /// <summary>How far the strip is off its rows (blocks, positive = the row is further left).</summary>
        public double Off(double x, double z) => ((Lane + Offset) - ((AlongZ(Quarter) ? x : z) + Side * LeftSign(Quarter))) * LeftSign(Quarter);

        /// <summary>One tick: turns the driver's keys into steering. The hold ends when a steering key is kept down, or when the tractor points somewhere else altogether.</summary>
        public void Tick(double dt, in BikeState s, ref BikeInput input, double length = 2.2)
        {
            if (!On) return;
            // short taps move the strip
            if (input.Left) leftHeld += dt; else { if (leftHeld > 0 && leftHeld < TapTime) Lane += LeftSign(Quarter); leftHeld = 0; }
            if (input.Right) rightHeld += dt; else { if (rightHeld > 0 && rightHeld < TapTime) Lane -= LeftSign(Quarter); rightHeld = 0; }
            if (leftHeld >= TapTime || rightHeld >= TapTime) { Stop(); return; }
            double turn = Math.IEEERemainder(Yaw(Quarter) - s.Yaw, 2 * Math.PI);
            if (Math.Abs(turn) > 1.2) { Stop(); return; }
            bool alongZ = AlongZ(Quarter);
            if (Math.Abs(s.X - onX) + Math.Abs(s.Z - onZ) > 3) { haveLast = true; lastAlongZ = alongZ; lastLane = Lane; lastAlong = alongZ ? s.Z : s.X; }
            // backing up is the driver's business
            if (input.Backward || s.Speed < -0.2f) return;
            double speed = Math.Max(0, s.Speed), ahead = 2.4 + 0.45 * speed;
            double want = Math.Atan2(Off(s.X, s.Z), ahead);
            want = Math.Max(-0.75, Math.Min(0.75, want));
            double steer = 2.6 * (turn + want);
            input.Steers = true;
            input.Steer = (float)Math.Max(-1, Math.Min(1, steer));
        }
    }
}
