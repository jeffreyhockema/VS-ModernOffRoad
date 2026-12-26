using System;
using System.Collections.Generic;

namespace DirtBike.Sim
{
    /// <summary>One world column as the bulldozer's dirt sees it.</summary>
    public struct EarthColumn
    {
        public bool Loaded;
        /// <summary>Nothing can go here at all (solid above reach, not loaded).</summary>
        public bool Wall;
        /// <summary>A Wall only for the dirt: there is no ground within reach below, so none is put there, but the blade can pass over it.</summary>
        public bool Void;
        /// <summary>Top of the solid ground, a whole or half block (or whatever height the thing there has).</summary>
        public double Top;
        /// <summary>What the uppermost half block is made of; 0 = the blade cannot dig it.</summary>
        public int Material;
    }

    /// <summary>The ground the dirt comes from and goes back to. Heights in blocks, dirt in halves of a block.</summary>
    public interface IEarth
    {
        EarthColumn Column(int x, int z, double refY);
        /// <summary>Takes the upper half block (or what there is of it) off the column. False = it stays.</summary>
        bool Dig(int x, int z, in EarthColumn at, out EarthColumn now);
        /// <summary>Puts half a block of a material on the column. <paramref name="replaced"/>: half a block of this other material came
        /// back, because a half slab of it had to become part of one full block. False = nothing can lie here.</summary>
        bool Raise(int x, int z, in EarthColumn at, int material, out EarthColumn now, out int replaced);
        /// <summary>How steep a heap of it stands: rise per block.</summary>
        double Repose(int material);
        /// <summary>How hard it is to push against soil = 1.</summary>
        double Weight(int material);
    }

    /// <summary>Where the blade is: the middle of its face at the cutting edge.</summary>
    public struct BladePose
    {
        public double X, Z, Yaw, Edge;
        /// <summary>Rise of the edge per block to the left.</summary>
        public double Tilt;
    }

    /// <summary>
    /// Loose dirt (the bulldozer's). A grid of small columns (4 x 4 per block) that belongs to the world, not to the machine: the blade
    /// loosens the ground in front of it, pushes what is above its edge ahead, the heap slumps to the slope its material
    /// stands at, runs off around the ends of the blade, and what has come to rest away from the blade turns into half
    /// blocks of ground again. Every block of dirt is accounted for: dug = in the heap + <see cref="Held"/> + put back.
    /// </summary>
    public sealed class DirtPile
    {
        public const int N = 4;
        const double Cell = 1.0 / N, Area = 1.0 / (N * N);
        const int Mats = 4;

        public sealed class Tile
        {
            public int X, Z;
            public EarthColumn Ground;
            /// <summary>Loose height of the cells above Ground.Top, index z * N + x.</summary>
            public readonly double[] H = new double[N * N];
            public readonly int[] Mat = new int[Mats];
            public readonly double[] Amount = new double[Mats];
            /// <summary>Loose dirt here, blocks (= its mean height).</summary>
            public double Volume;
            internal double Calm, Age, Checked;
            internal bool Moved;

            internal void Add(int mat, double v)
            {
                Volume += v;
                int free = -1, least = 0;
                for (int i = 0; i < Mats; i++)
                {
                    if (Mat[i] == mat && Amount[i] > 0) { Amount[i] += v; return; }
                    if (Amount[i] <= 0) { if (free < 0) free = i; }
                    else if (Amount[i] < Amount[least]) least = i;
                }
                if (free < 0) { Spare?.Invoke(Mat[least], Amount[least], mat); free = least; v += Amount[least]; }
                Mat[free] = mat; Amount[free] = v;
            }
            /// <summary>A fifth material turned up: the smallest one's share is counted as the new one (and the books corrected).</summary>
            internal Action<int, double, int> Spare;

            public int Main { get { int b = 0; for (int i = 1; i < Mats; i++) if (Amount[i] > Amount[b]) b = i; return Amount[b] > 0 ? Mat[b] : 0; } }
        }

        readonly IEarth earth;
        readonly Dictionary<long, Tile> tiles = new Dictionary<long, Tile>();
        readonly List<Tile> list = new List<Tile>();
        readonly Dictionary<int, double> held = new Dictionary<int, double>();
        readonly Action<int, double, int> spare;
        bool sweepFlip, working;
        /// <summary>Seconds for which a bank still counts as standing in front of the blade.</summary>
        double bankFor;

        /// <summary>Half the width of the blade, its height, and how far its ends stand forward.</summary>
        public double HalfWidth = 2.2, BladeHeight = 1.45, Wing = 0.6, WingFrom = 1.35;
        /// <summary>How much higher than the edge a bank may be for the blade to bring it down.</summary>
        public double MaxFace = 2.5;

        /// <summary>How far above its edge the blade can heap dirt up against a bank. It cannot lift it onto a high one.</summary>
        public double MaxHeap = 3.1;
        /// <summary>Dirt that found no room in front of the blade in the last step, blocks: it stays where it is and the blade has to go over it.</summary>
        public double Jam;

        public IReadOnlyList<Tile> Tiles => list;
        /// <summary>Dirt waiting to be put down with the next: what did not make a whole half block. Per material this can be a little below 0, in all never.</summary>
        public double Held { get { double s = 0; foreach (double v in held.Values) s += v; return s; } }
        /// <summary>All loose dirt, without <see cref="Held"/>.</summary>
        public double Loose { get { double s = 0; foreach (Tile t in list) s += t.Volume; return s; } }
        public double Dug, Placed;
        /// <summary>Dirt the blade pushes, blocks (weighted), and what it cut in the last step per block of width and travel (its depth).</summary>
        public double Heap, CutDepth;
        /// <summary>Highest ground under the blade that it cannot dig, or -infinity.</summary>
        public double HardTop = double.NegativeInfinity;
        /// <summary>Counts every change of the drawn heap.</summary>
        public int Version;

        public DirtPile(IEarth earth)
        {
            this.earth = earth;
            spare = (old, v, now) => { Hold(old, v); Hold(now, -v); };
        }

        static long Key(int x, int z) => ((long)x << 32) ^ (uint)z;
        void Hold(int mat, double v) { held.TryGetValue(mat, out double h); held[mat] = h + v; }

        Tile At(int x, int z) => tiles.TryGetValue(Key(x, z), out Tile t) ? t : null;
        Tile Make(int x, int z, double refY)
        {
            long k = Key(x, z);
            if (tiles.TryGetValue(k, out Tile t)) return t;
            t = new Tile { X = x, Z = z, Ground = earth.Column(x, z, refY), Spare = spare };
            tiles[k] = t; list.Add(t);
            return t;
        }
        static bool Shut(Tile t) => t.Ground.Wall || !t.Ground.Loaded;

        /// <summary>Loose dirt on a world column, blocks.</summary>
        public double LooseAt(int x, int z) => tiles.TryGetValue(Key(x, z), out Tile t) ? t.Volume : 0;

        /// <summary>The ground there was changed by something else.</summary>
        public void Refresh(int x, int z) { if (tiles.TryGetValue(Key(x, z), out Tile t)) Look(t); }
        /// <summary>Reads the ground of a tile again. What is Shut has no height to look from: it stays so until the tile is put away.</summary>
        void Look(Tile t) { if (!Shut(t)) t.Ground = earth.Column(t.X, t.Z, t.Ground.Top + 0.5); }

        // ------------------------------------------------------------------ the blade

        double hx, hz;
        BladePose bl;
        /// <summary>Forwards from the face of the blade (its ends stand forward), and to the left of its middle.</summary>
        double Ahead(double x, double z, out double side)
        {
            double dx = x - bl.X, dz = z - bl.Z;
            side = dx * hz - dz * hx;
            return dx * hx + dz * hz - Math.Max(0, Math.Min(Math.Abs(side), HalfWidth) - WingFrom) * Wing;
        }
        static double Half(double y) => Math.Round(y * 2, MidpointRounding.AwayFromZero) / 2;
        /// <summary>Height of the finished ground the blade leaves on a column.</summary>
        double Grade(double side) => Half(bl.Edge + bl.Tilt * side + 1e-6);

        void Aim(in BladePose b) { bl = b; hx = Math.Sin(b.Yaw); hz = Math.Cos(b.Yaw); }

        /// <summary>What the last <see cref="Hits"/> found was a bank of diggable ground, higher than can be seen from the blade.</summary>
        public bool HitsBank { get; private set; }

        /// <summary>Does something the blade can neither dig nor slide over stand in its way at this pose?</summary>
        public bool Hits(in BladePose b)
        {
            HitsBank = false;
            double sx = Math.Sin(b.Yaw), sz = Math.Cos(b.Yaw);
            for (int i = -4; i <= 4; i++)
            {
                double w = i * (HalfWidth - 0.1) / 4, u = 0.1 + Math.Max(0, Math.Abs(w) - WingFrom) * Wing;
                int x = (int)Math.Floor(b.X + sx * u + sz * w), z = (int)Math.Floor(b.Z + sz * u - sx * w);
                EarthColumn c = Column(x, z, b.Edge);
                if (c.Void) continue;
                if (!c.Loaded || c.Wall) { HitsBank = c.Loaded && c.Material != 0; return true; }
                double over = c.Top - (b.Edge + b.Tilt * w);
                if (over > (c.Material == 0 ? 0.65 : MaxFace)) return true;
            }
            return false;
        }

        EarthColumn Column(int x, int z, double refY) => tiles.TryGetValue(Key(x, z), out Tile t) ? t.Ground : earth.Column(x, z, refY);

        /// <summary>
        /// One tick. The blade goes from <paramref name="from"/> to <paramref name="to"/>; <paramref name="push"/>: it works (it does not while the
        /// machine reverses), <paramref name="attached"/>: somebody drives, so the heap in front of the blade stays loose; <paramref name="ram"/>: it is
        /// being driven against something that holds it up.
        /// </summary>
        public void Step(double dt, in BladePose from, in BladePose to, bool push, bool attached, bool ram = false)
        {
            double turned = BikeState.WrapPi(to.Yaw - from.Yaw);
            double move = Math.Sqrt((to.X - from.X) * (to.X - from.X) + (to.Z - from.Z) * (to.Z - from.Z)) + Math.Abs(turned) * HalfWidth;
            working = move > 0.2 * dt;
            if (move > 4) { Aim(to); push = false; move = 0; }   // moved from elsewhere
            int n = Math.Max(1, (int)Math.Ceiling(move / 0.1));
            double cut = 0;
            HardTop = double.NegativeInfinity; Jam = 0;
            sweepFlip = !sweepFlip;
            for (int i = 1; i <= n; i++)
            {
                double f = i / (double)n;
                Aim(new BladePose { X = from.X + (to.X - from.X) * f, Z = from.Z + (to.Z - from.Z) * f, Yaw = from.Yaw + turned * f,
                    Edge = from.Edge + (to.Edge - from.Edge) * f, Tilt = from.Tilt + (to.Tilt - from.Tilt) * f });
                if (i == 1) bankFor = push && BankAhead() ? 1 : bankFor - dt;
                if (push) { if (i == 1 && ram) cut += Cave(dt); cut += Cut(); Push(); }
                Slump(dt / n, push);
                if (push && working) Slump(dt / n, push);      // a heap that is being pushed runs quicker
            }
            double depth = move > 1e-4 ? cut / (2 * HalfWidth * move) : 0;
            CutDepth += (Math.Min(3, depth) - CutDepth) * (1 - Math.Exp(-(dt + move * 0.4) / 0.25));
            Weigh();
            Settle(dt, attached);
        }

        /// <summary>Does the ground in front of the blade rise well above its edge?</summary>
        bool BankAhead()
        {
            for (int k = 1; k <= 3; k++)
                for (int i = -2; i <= 2; i++)
                {
                    double w = i * HalfWidth / 2, u = k * 0.9 + Math.Max(0, Math.Abs(w) - WingFrom) * Wing;
                    EarthColumn c = Column((int)Math.Floor(bl.X + hx * u + hz * w), (int)Math.Floor(bl.Z + hz * u - hx * w), bl.Edge);
                    if (c.Loaded && !c.Void && (c.Wall || c.Top > bl.Edge + 1.8)) return true;
                }
            return false;
        }

        double caveTimer;
        /// <summary>A bank much higher than the blade caves in while the machine presses against it: half a block at a time comes loose
        /// from the top of the columns in front of the face, until the blade can take the rest.</summary>
        double Cave(double dt)
        {
            if ((caveTimer -= dt) > 0) return 0;
            caveTimer = 0.14;
            double cut = 0;
            int r = (int)Math.Ceiling(HalfWidth + 2), cx = (int)Math.Floor(bl.X), cz = (int)Math.Floor(bl.Z);
            for (int z = cz - r; z <= cz + r; z++)
                for (int x = cx - r; x <= cx + r; x++)
                {
                    double u = Ahead(x + 0.5, z + 0.5, out double w);
                    if (u > 1.1 || u < -0.55 || Math.Abs(w) > HalfWidth + 0.5) continue;
                    EarthColumn c = Column(x, z, bl.Edge);
                    if (!c.Loaded || c.Wall || c.Material == 0 || c.Top - (bl.Edge + bl.Tilt * w) <= MaxFace) continue;
                    int mat = c.Material; double top = c.Top;
                    if (!earth.Dig(x, z, c, out EarthColumn now)) continue;
                    Tile t = Make(x, z, bl.Edge);
                    double v = Math.Max(0, top - now.Top);
                    t.Ground = now;
                    for (int i = 0; i < t.H.Length; i++) t.H[i] += v;
                    t.Add(mat, v); t.Calm = 0;
                    Dug += v; cut += v;
                }
            return cut;
        }

        /// <summary>Loosens the solid ground the blade has reached down to its edge. Nothing moves yet: it is the same dirt in the same place.</summary>
        double Cut()
        {
            double cut = 0;
            int r = (int)Math.Ceiling(HalfWidth + 1.5), cx = (int)Math.Floor(bl.X), cz = (int)Math.Floor(bl.Z);
            for (int z = cz - r; z <= cz + r; z++)
                for (int x = cx - r; x <= cx + r; x++)
                {
                    double u = Ahead(x + 0.5, z + 0.5, out double w);
                    if (u > 0.55 || u < -0.55 || Math.Abs(w) > HalfWidth + 0.05) continue;
                    double goal = Grade(w);
                    EarthColumn c = Column(x, z, bl.Edge);
                    if (!c.Loaded || c.Wall || c.Top <= goal + 0.01) continue;
                    Tile t = null;
                    for (int k = 0; k < 8 && c.Top > goal + 0.01; k++)
                    {
                        if (c.Material == 0) { HardTop = Math.Max(HardTop, c.Top); break; }
                        if (c.Top - goal > MaxFace + 0.5) break;
                        int mat = c.Material; double top = c.Top;
                        if (!earth.Dig(x, z, c, out EarthColumn now)) { c.Material = 0; HardTop = Math.Max(HardTop, c.Top); break; }
                        t ??= Make(x, z, bl.Edge);
                        double v = Math.Max(0, top - now.Top);
                        t.Ground = c = now;
                        for (int i = 0; i < t.H.Length; i++) t.H[i] += v;
                        t.Add(mat, v); t.Calm = 0;
                        Dug += v; cut += v;
                    }
                }
            return cut;
        }

        /// <summary>Everything above the edge that the face has reached goes in front of it.</summary>
        void Push()
        {
            const double Depth = 0.6;
            double most = bl.Edge + (bankFor > 0 ? MaxHeap : 1e6);
            double r = HalfWidth + 1;
            // a column that the edge has cut is swept in its whole width, so the finished ground has clean sides
            int x0 = (int)Math.Floor((bl.X - r) * N), x1 = (int)Math.Floor((bl.X + r) * N), z0 = (int)Math.Floor((bl.Z - r) * N), z1 = (int)Math.Floor((bl.Z + r) * N);
            for (int cz = z0; cz <= z1; cz++)
                for (int cx = x0; cx <= x1; cx++)
                {
                    double px = (cx + 0.5) * Cell, pz = (cz + 0.5) * Cell, u = Ahead(px, pz, out double w);
                    if (u > 0 || u < -Depth || Math.Abs(w) > HalfWidth + 0.6) continue;
                    Tile a = At(cx >> 2, cz >> 2);
                    if (a == null || a.Volume <= 0) continue;
                    int i = (cz & 3) * N + (cx & 3);
                    // the finished height of the whole column, so that a layer comes out level
                    Ahead(a.X + 0.5, a.Z + 0.5, out double cw);
                    if (Math.Abs(w) > HalfWidth && Math.Abs(cw) > HalfWidth + 0.05) continue;
                    double over = a.Ground.Top + a.H[i] - Math.Max(a.Ground.Top, Grade(Math.Max(-HalfWidth, Math.Min(HalfWidth, cw))));
                    if (over <= 1e-6) continue;
                    over = Math.Min(over, a.H[i]);
                    for (double d = 0.13 - u; d < 1.5; d += 0.12)
                    {
                        double qx = px + hx * d, qz = pz + hz * d;
                        if (Ahead(qx, qz, out _) <= 0) continue;
                        int tx = (int)Math.Floor(qx * N), tz = (int)Math.Floor(qz * N);
                        Tile b = Make(tx >> 2, tz >> 2, bl.Edge);
                        if (Shut(b)) break;
                        int j = (tz & 3) * N + (tx & 3);
                        double fits = Math.Min(over, most - b.Ground.Top - b.H[j]);
                        if (fits < over) Jam += (over - Math.Max(0, fits)) * Area;
                        if (fits > 0) Shift(a, i, b, j, fits);
                        break;
                    }
                }
        }

        void Shift(Tile a, int i, Tile b, int j, double h)
        {
            a.H[i] = Math.Max(0, a.H[i] - h); b.H[j] += h;
            if (h > 0.008) { a.Moved = true; b.Moved = true; }
            if (a == b) return;
            double v = h * Area, share = a.Volume > 1e-9 ? Math.Min(1, v / a.Volume) : 1;
            for (int k = 0; k < Mats; k++)
            {
                if (a.Amount[k] <= 0) continue;
                double m = a.Amount[k] * share;
                a.Amount[k] -= m; a.Volume -= m;
                b.Add(a.Mat[k], m);
            }
            if (a.Volume < 0) a.Volume = 0;
        }

        // ------------------------------------------------------------------ the heap

        /// <summary>Whatever is steeper than it can stand runs down, one pass over all pairs of neighbouring cells.</summary>
        void Slump(double dt, bool push)
        {
            double k = 0.5 * (1 - Math.Exp(-dt * 26));
            double top = bl.Edge + BladeHeight;
            int count = list.Count;
            for (int n = 0; n < count; n++)
            {
                Tile a = list[sweepFlip ? n : count - 1 - n];
                if (a.Volume < 1e-6 || Shut(a)) continue;
                double bx = a.X + 0.5 - bl.X, bz = a.Z + 0.5 - bl.Z;
                double off = bx * bx + bz * bz;
                bool near = off < (HalfWidth + 2) * (HalfWidth + 2);
                double tan = earth.Repose(a.Main) * (near && push && working ? 0.8 : 1);   // dirt on the move runs further than dirt at rest
                // the ridge beside a finished lane has a firm face: it does not run back into it
                Ahead(a.X + 0.5, a.Z + 0.5, out double aw);
                bool ridge = off < (HalfWidth + 5) * (HalfWidth + 5) && push && Math.Abs(aw) > HalfWidth + 0.05;
                for (int i0 = 0; i0 < N * N; i0++)
                {
                    int i = sweepFlip ? i0 : N * N - 1 - i0, ix = i & 3, iz = i >> 2;
                    if (a.H[i] < 1e-5) continue;
                    for (int d = 0; d < 8; d++)
                    {
                        int dx = Dx[d], dz = Dz[d], jx = ix + dx, jz = iz + dz;
                        double steep = tan * (d < 4 ? Cell : Cell * 1.41421356), ha = a.Ground.Top + a.H[i];
                        Tile b = a;
                        if ((jx | jz) < 0 || jx >= N || jz >= N)
                        {
                            int tx = a.X + (jx >> 2), tz = a.Z + (jz >> 2);
                            b = At(tx, tz);
                            if (b == null)
                            {
                                EarthColumn g = earth.Column(tx, tz, ha);
                                if (!g.Loaded || g.Wall || ha - g.Top <= steep) continue;
                                b = Make(tx, tz, ha);
                            }
                            if (Shut(b)) continue;
                            if (ridge)
                            {
                                Ahead(b.X + 0.5, b.Z + 0.5, out double bw);
                                if (Math.Abs(bw) <= HalfWidth + 0.05 && Ahead(a.X + (ix + 0.5 + dx) * Cell, a.Z + (iz + 0.5 + dz) * Cell, out _) < 0.1) continue;
                            }
                        }
                        int j = (jz & 3) * N + (jx & 3);
                        double diff = ha - (b.Ground.Top + b.H[j]) - steep;
                        if (diff <= 0.012) continue;
                        double m = Math.Min(a.H[i], diff * k);
                        if (near && push)
                        {
                            // the blade stands between them, with its spill plate: only a heap far above it gets over
                            double ax = a.X + (ix + 0.5) * Cell, az = a.Z + (iz + 0.5) * Cell;
                            double ua = Ahead(ax, az, out double wa), ub = Ahead(ax + dx * Cell, az + dz * Cell, out double wb);
                            if ((ua > 0) != (ub > 0) && Math.Abs(wa) <= HalfWidth + 0.2 && Math.Abs(wb) <= HalfWidth + 0.2) { if (ha < top + 1.2) continue; m = Math.Min(m, ha - top - 1.2); }
                        }
                        if (m > 1e-6) Shift(a, i, b, j, m);
                        if (a.H[i] < 1e-5) break;
                    }
                }
            }
            Version++;
        }
        static readonly int[] Dx = { 1, 0, -1, 0, 1, -1, 1, -1 }, Dz = { 0, 1, 0, -1, 1, -1, -1, 1 };

        void Weigh()
        {
            double sum = 0;
            foreach (Tile t in list)
            {
                if (t.Volume <= 0) continue;
                double u = Ahead(t.X + 0.5, t.Z + 0.5, out double w);
                if (u < -0.3 || u > 3.5 || Math.Abs(w) > HalfWidth + 0.5) continue;
                // what lies below the edge is not pushed
                double over = Math.Max(0, Math.Min(t.Volume, t.Ground.Top + t.Volume - bl.Edge));
                sum += over * earth.Weight(t.Main);
            }
            Heap = sum;
        }

        // ------------------------------------------------------------------ back to ground

        /// <summary>Where a tile lies to the blade: 0 = in front of it, on the move; 1 = beside; 2 = behind.</summary>
        int Zone(Tile t)
        {
            double u = Ahead(t.X + 0.5, t.Z + 0.5, out double w);
            if (u < -0.62) return Math.Abs(w) <= HalfWidth + 0.05 ? 2 : 1;
            return Math.Abs(w) <= HalfWidth + 0.55 && u < 3.3 ? 0 : 1;
        }

        void Settle(double dt, bool attached)
        {
            double all = Held;
            for (int n = list.Count - 1; n >= 0; n--)
            {
                Tile t = list[n];
                t.Age += dt; t.Checked += dt;
                t.Calm = t.Moved ? 0 : t.Calm + dt;
                t.Moved = false;
                if (t.Checked > 0.5) { t.Checked = 0; Look(t); }
                if (t.Volume < 1e-3)
                {
                    if (t.Calm < 0.3) continue;
                    PutAway(t); Remove(n);
                    continue;
                }
                int zone = Zone(t);
                double wait = !attached ? 0.25 : zone == 2 ? 0.1 : zone == 1 ? 0.3 : 12;
                if (t.Calm < wait) continue;
                Rest(t, zone == 2);
                PutAway(t); Remove(n);
            }
            // what was left over goes back on the heap in front of the blade, spread thin
            all = Held;
            if (attached && all > 0.02 && Heap > 0.5)
            {
                double back = Math.Min(all, dt * 0.6);
                Tile best = null;
                foreach (Tile t in list) if (Zone(t) == 0 && !Shut(t) && (best == null || t.Volume > best.Volume)) best = t;
                if (best != null)
                {
                    int m = 0; double most = 0;
                    foreach (var kv in held) if (kv.Value > most) { most = kv.Value; m = kv.Key; }
                    back = Math.Min(back, most);
                    if (m != 0) { Hold(m, -back); best.Add(m, back); for (int i = 0; i < best.H.Length; i++) best.H[i] += back; }
                }
            }
        }

        void PutAway(Tile t)
        {
            for (int k = 0; k < Mats; k++) if (t.Amount[k] != 0) { Hold(t.Mat[k], t.Amount[k]); t.Amount[k] = 0; }
            t.Volume = 0; Array.Clear(t.H, 0, t.H.Length);
        }
        void Remove(int n) { tiles.Remove(Key(list[n].X, list[n].Z)); list[n] = list[list.Count - 1]; list.RemoveAt(list.Count - 1); Version++; }

        /// <summary>Turns a tile's loose dirt into half blocks. What does not make a half goes to <see cref="Held"/>, and what is held helps out where nearly a half lies.</summary>
        void Rest(Tile t, bool behind)
        {
            if (Shut(t)) return;      // no ground here any more to put it on
            double v = t.Volume, have = v + Held;
            int n = (int)Math.Floor(v * 2 + 1e-6);
            double part = v - n * 0.5;
            double spare = have - (n + 1) * 0.5;
            // behind the blade a thin crumb never becomes a step on the finished ground
            if (spare >= -1e-9 && (part >= 0.3 || !behind && (part >= 0.2 && spare > 0.3 || part >= 0.08 && spare > 1 || spare > 2))) n++;
            for (; n > 0; n--)
            {
                int mat = 0; double most = double.NegativeInfinity;
                for (int k = 0; k < Mats; k++)
                {
                    if (t.Amount[k] <= 0) continue;
                    held.TryGetValue(t.Mat[k], out double h);
                    if (t.Amount[k] + 0.5 * h > most) { most = t.Amount[k] + 0.5 * h; mat = t.Mat[k]; }
                }
                if (mat == 0) mat = t.Mat[0];
                if (!earth.Raise(t.X, t.Z, t.Ground, mat, out EarthColumn now, out int replaced)) break;
                t.Ground = now;
                Placed += 0.5;
                Hold(mat, -0.5);
                if (replaced != 0) { Hold(replaced, 0.5); Hold(mat, -0.5); }
                for (int k = 0; k < Mats; k++) if (t.Mat[k] == mat && t.Amount[k] > 0) { double take = Math.Min(t.Amount[k], 0.5); t.Amount[k] -= take; Hold(mat, take); break; }
            }
        }

        /// <summary>Half a block of what is held, on this column.</summary>
        bool PutHeld(Tile t)
        {
            int mat = 0; double most = 0;
            foreach (var kv in held) if (kv.Value > most) { most = kv.Value; mat = kv.Key; }
            if (mat == 0 || !earth.Raise(t.X, t.Z, t.Ground, mat, out EarthColumn now, out int replaced)) return false;
            t.Ground = now; Placed += 0.5; Hold(mat, -0.5);
            if (replaced != 0) { Hold(replaced, 0.5); Hold(mat, -0.5); }
            return true;
        }

        /// <summary>Everything comes to rest now (the machine is left, saved or taken away).</summary>
        public void SettleAll()
        {
            for (int i = 0; i < 40 && list.Count > 0; i++) { foreach (Tile t in list) t.Moved = false; Slump(0.05, false); }
            var spots = new List<Tile>(list);
            for (int n = list.Count - 1; n >= 0; n--)
            {
                Tile t = list[n];
                if (t.Volume >= 1e-3) Rest(t, false);
                PutAway(t); Remove(n);
            }
            // what could not lie where it was (somebody's land) goes beside it, on the lowest columns first
            spots.Sort((a, b) => a.Ground.Top.CompareTo(b.Ground.Top));
            for (int i = 0; i < 6; i++)
                foreach (Tile t in spots) { if (Held < 0.5 - 1e-6) return; if (!Shut(t)) PutHeld(t); }
        }

        /// <summary>Forget everything (moved to another place).</summary>
        public void Clear() { tiles.Clear(); list.Clear(); held.Clear(); Heap = CutDepth = 0; Version++; }

        public IEnumerable<KeyValuePair<int, double>> HeldByMaterial => held;
        /// <summary>Dirt that is to be put down with the rest, wherever there is room.</summary>
        public void Keep(int mat, double v) => Hold(mat, v);
        /// <summary>Loose dirt from outside: rubble of the ripper, a stored rest.</summary>
        public void Drop(int x, int z, int mat, double v, double refY)
        {
            Tile t = Make(x, z, refY);
            if (Shut(t)) { Hold(mat, v); return; }
            t.Add(mat, v); t.Calm = 0;
            for (int i = 0; i < t.H.Length; i++) t.H[i] += v;
        }
    }
}
