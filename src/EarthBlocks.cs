using System;
using System.Collections.Generic;
using DirtBike.Sim;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>One kind of dirt the bulldozer moves. Its id is the block id of its full block.</summary>
    public sealed class EarthMaterial
    {
        public int Id, SlabId;
        public Block Full, Slab;
        /// <summary>Rise per block of a heap; how hard it pushes (soil 1); how much dust it makes.</summary>
        public double Repose = 0.75, Weight = 1;
        public float Dust = 1;
        public bool Stony, Snow;
    }

    /// <summary>
    /// What each block is to the blade: dirt (of which material and how high), something it passes or sweeps along, or a thing it
    /// cannot dig. Dirt goes back down as half blocks: Real World's slabs in its worlds, this mod's own (assets blocktypes earth/) everywhere else.
    /// </summary>
    public sealed class EarthBlocks
    {
        public enum Kind : byte { Unknown, Air, Dirt, Soft, Sweep, Hard }
        const string RealWorldKey = "realworldActive";

        static readonly object gate = new object();
        static EarthBlocks server, client;

        readonly IWorldAccessor world;
        readonly Kind[] kind;
        readonly int[] material;
        readonly float[] height;
        readonly Dictionary<int, EarthMaterial> materials = new Dictionary<int, EarthMaterial>();
        /// <summary>rock-X to gravel-X for the soft rocks; the hard ones are 0 but known as rock.</summary>
        readonly Dictionary<int, int> ripped = new Dictionary<int, int>();
        readonly HashSet<int> hardRock = new HashSet<int>();
        static readonly HashSet<string> SoftRocks = new HashSet<string> { "chalk", "chert", "conglomerate", "limestone", "claystone", "sandstone", "shale", "bauxite", "halite", "kimberlite" };

        public static EarthBlocks For(IWorldAccessor world)
        {
            lock (gate)
            {
                ref EarthBlocks e = ref world.Side == EnumAppSide.Server ? ref server : ref client;
                if (e == null || e.world != world) e = new EarthBlocks(world);
                return e;
            }
        }
        public static void Reset(EnumAppSide side) { lock (gate) { if (side == EnumAppSide.Server) server = null; else client = null; } }

        EarthBlocks(IWorldAccessor world)
        {
            this.world = world;
            int n = world.Blocks.Count;
            kind = new Kind[n]; material = new int[n]; height = new float[n];
            bool rw = false;
            foreach (string k in new[] { RealWorldKey, "realworld", "realworldactive" }) rw |= world.Config?.GetBool(k, false) == true;
            string[] dom = rw ? new[] { "realworld", "modernvehicles" } : new[] { "modernvehicles" };
            foreach (Block b in world.Blocks)
            {
                if (b?.Code == null || b.Id <= 0 || b.Id >= n) continue;
                Read(b, dom);
            }
            world.Logger.Notification("[modernvehicles] Bulldozer: {0} kinds of dirt{1}.", materials.Count, rw ? " (Real World slabs)" : "");
        }

        Block Get(string domain, string path) { Block b = world.GetBlock(new AssetLocation(domain, path)); return b == null || b.Id == 0 ? null : b; }

        EarthMaterial Make(Block full, string slab, string[] domains)
        {
            if (full == null) return null;
            if (materials.TryGetValue(full.Id, out EarthMaterial m)) return m;
            Block s = null;
            if (slab == "game:snowlayer-4") s = Get("game", "snowlayer-4");
            else foreach (string d in domains) { s = Get(d, slab); if (s != null) break; }
            s ??= slab == null ? null : Get("modernvehicles", slab);
            if (s == null) return null;
            m = new EarthMaterial { Id = full.Id, Full = full, Slab = s, SlabId = s.Id };
            string p = full.Code.Path;
            if (p.StartsWith("sand")) { m.Repose = 0.62; m.Weight = 1.05; m.Dust = 1.6f; }
            else if (p.Contains("gravel")) { m.Repose = 0.72; m.Weight = 1.15; m.Stony = true; m.Dust = 1.2f; }
            else if (p.StartsWith("rawclay")) { m.Repose = 0.9; m.Weight = 1.15; m.Dust = 0.3f; }
            else if (p.StartsWith("peat")) { m.Repose = 0.85; m.Weight = 0.8; m.Dust = 0.3f; }
            else if (p.StartsWith("snow")) { m.Repose = 0.9; m.Weight = 0.3; m.Snow = true; m.Dust = 1.5f; }
            materials[m.Id] = m;
            return m;
        }

        void Read(Block b, string[] dom)
        {
            string p = b.Code.Path; string[] v = p.Split('-');
            bool game = b.Code.Domain == "game", rw = b.Code.Domain == "realworld", own = b.Code.Domain == "modernvehicles";
            if (!game && !rw && !own) return;
            EarthMaterial m = null; float h = 1;
            switch (v[0])
            {
                case "soil" when v.Length >= 3 && game: m = Soil(v[1], dom); break;
                case "soilslab" when v.Length >= 3: m = Soil(v[1], dom); h = 0.5f; break;
                case "forestfloor" when game: m = Soil("low", dom); break;
                case "forestfloorslab": m = Soil("low", dom); h = 0.5f; break;
                case "rawclay" when v.Length == 3: m = Make(Get("game", $"rawclay-{v[1]}-none"), $"dirtslab-clay{v[1]}", dom); break;
                case "peat" when v.Length == 2: m = Make(Get("game", "peat-none"), "dirtslab-peat", dom); break;
                case "sand" when v.Length == 2: case "sandwavy" when v.Length == 2: m = Make(Get("game", "sand-" + v[1]), "sandslab-" + v[1], dom); break;
                case "sand" when v.Length == 3: m = Make(Get("game", "sand-" + v[1]), "sandslab-" + v[1], dom); h = Layers(v[2]); break;
                case "sandslab" when v.Length == 2: m = Make(Get("game", "sand-" + v[1]), "sandslab-" + v[1], dom); h = 0.5f; break;
                case "wetsand" when rw: m = Make(Get("game", "sand-" + v[^1]), "sandslab-" + v[^1], dom); break;
                case "wetsandslab" when rw: m = Make(Get("game", "sand-" + v[^1]), "sandslab-" + v[^1], dom); h = 0.5f; break;
                case "gravel" when v.Length == 2: m = Make(Get("game", "gravel-" + v[1]), "gravelslab-" + v[1], dom); break;
                case "gravel" when v.Length == 4: m = Make(Get("game", "gravel-" + v[1]), "gravelslab-" + v[1], dom); h = Layers(v[3]); break;
                case "gravelslab" when v.Length == 2: m = Make(Get("game", "gravel-" + v[1]), "gravelslab-" + v[1], dom); h = 0.5f; break;
                case "regolith" when v.Length >= 2: m = Make(Get("game", "gravel-" + v[1]), "gravelslab-" + v[1], dom); break;
                case "muddygravel": case "sludgygravel": case "dirtygravel": m = Make(Get("game", "muddygravel"), "muddygravelslab", dom); break;
                case "muddygravelslab": m = Make(Get("game", "muddygravel"), "muddygravelslab", dom); h = 0.5f; break;
                case "bonysoil": m = Soil("low", dom); if (v.Length == 2) h = Layers(v[1]); break;
                case "dirtslab" when own && v.Length == 2:
                    m = v[1] == "peat" ? Make(Get("game", "peat-none"), p, dom) : Make(Get("game", $"rawclay-{v[1].Substring(4)}-none"), p, dom); h = 0.5f; break;
                case "snowblock" when game: m = Make(Get("game", "snowblock"), "game:snowlayer-4", dom); break;
                case "snowlayer" when game && v.Length == 2: m = Make(Get("game", "snowblock"), "game:snowlayer-4", dom); h = Layers(v[1]); break;
                case "rock" when game && v.Length == 2:
                    kind[b.Id] = Kind.Hard; Block g = Get("game", "gravel-" + v[1]);
                    if (SoftRocks.Contains(v[1]) && g != null) ripped[b.Id] = g.Id; else hardRock.Add(b.Id);
                    return;
                case "crackedrock" when game && v.Length == 2: { Block g2 = Get("game", "gravel-" + v[1]); kind[b.Id] = Kind.Hard; if (g2 != null) ripped[b.Id] = g2.Id; return; }
                case "rockslab" when rw: { EarthMaterial g3 = Make(Get("game", "gravel-" + v[1]), "gravelslab-" + v[1], dom); kind[b.Id] = Kind.Hard; if (SoftRocks.Contains(v[1]) && g3 != null) ripped[b.Id] = g3.SlabId; else hardRock.Add(b.Id); return; }   // half a block of rock is half a block of gravel
                case "loosestones": case "looseflints": case "looseores": case "loosestick": case "looseboulders":
                    kind[b.Id] = Kind.Sweep; return;
                case "rocktyped" when p.Contains("rubble"): kind[b.Id] = Kind.Sweep; return;
            }
            if (m == null) return;
            kind[b.Id] = Kind.Dirt; material[b.Id] = m.Id; height[b.Id] = h;
        }

        EarthMaterial Soil(string fertility, string[] dom)
            => Make(Get("game", $"soil-{fertility}-none"), $"soilslab-{fertility}-none", dom);

        static float Layers(string s) => int.TryParse(s, out int n) && n > 0 && n < 8 ? n / 8f : 1;

        public EarthMaterial Material(int id) => materials.TryGetValue(id, out EarthMaterial m) ? m : null;
        public int MaterialOf(Block b) => b.Id < material.Length ? material[b.Id] : 0;
        public float HeightOf(Block b) => b.Id < height.Length ? height[b.Id] : 0;
        /// <summary>What a rock becomes under the ripper, 0 = too hard or no rock.</summary>
        public int Ripped(Block b) => ripped.TryGetValue(b.Id, out int g) ? g : 0;
        public bool IsHardRock(Block b) => hardRock.Contains(b.Id);

        /// <summary>Dirt, air, something soft or loose on the ground, or a thing in the way. The rest is found out as blocks turn up (their boxes need a position).</summary>
        public Kind KindOf(Block b, IBlockAccessor ba, BlockPos pos)
        {
            int id = b.Id;
            if (id <= 0) return Kind.Air;
            if (id >= kind.Length) return Kind.Hard;
            Kind k = kind[id];
            if (k != Kind.Unknown) return k;
            if (b.ForFluidsLayer || b.IsLiquid()) k = Kind.Air;
            else if (ObstacleClassifier.PassThrough(b, ba, pos)) k = Kind.Soft;
            else
            {
                Cuboidf[] boxes = null;
                try { boxes = b.GetCollisionBoxes(ba, pos); } catch { }
                // crops, saplings, water plants: driven over, never dug or buried
                k = boxes == null || boxes.Length == 0 ? (ObstacleClassifier.Class(b, ba, pos) == ObstacleClass.Protected || b.Replaceable < 3000 ? Kind.Air : Kind.Soft) : Kind.Hard;
            }
            kind[id] = k;
            return k;
        }
    }

    /// <summary>
    /// The world as the dirt simulation sees and changes it (<see cref="IEarth"/>). The driver's client changes its own copy at once and reports every
    /// edit; the server does the same edits for real (<see cref="DozerServer"/>).
    /// </summary>
    public sealed class EarthGround : IEarth
    {
        readonly IWorldAccessor world;
        readonly IBlockAccessor ba;
        public readonly EarthBlocks Blocks;
        readonly BlockPos pos = new BlockPos(0, 0, 0, 0);
        /// <summary>May this player change the block? Null = yes.</summary>
        public System.Func<BlockPos, bool> Allowed;
        /// <summary>An edit was made: position of the block, true = raised, material.</summary>
        public Action<BlockPos, bool, int> Edited;
        /// <summary>Something loose lay where dirt was moved.</summary>
        public Action<BlockPos, Block> Swept;

        public EarthGround(IWorldAccessor world)
        {
            this.world = world; ba = world.BlockAccessor;
            Blocks = EarthBlocks.For(world);
        }

        public int Dimension { set => pos.SetDimension(value); }

        Block At(int x, int y, int z) { pos.Set(x, y, z); return ba.GetBlock(pos, BlockLayersAccess.Solid); }

        const int Up = 7, Down = 24;

        /// <summary>Height of what fills a block from below, 0 = nothing that counts.</summary>
        double Fill(int x, int y, int z, out Block b, out EarthBlocks.Kind k)
        {
            b = At(x, y, z);
            k = Blocks.KindOf(b, ba, pos);
            if (k == EarthBlocks.Kind.Dirt) return Blocks.HeightOf(b);
            if (k != EarthBlocks.Kind.Hard) return 0;
            Cuboidf[] boxes = null;
            try { boxes = b.GetCollisionBoxes(ba, pos); } catch { }
            double h = 0;
            if (boxes != null) foreach (Cuboidf c in boxes) h = Math.Max(h, c.Y2);
            return Math.Min(1, h);
        }

        public EarthColumn Column(int x, int z, double refY)
        {
            var c = new EarthColumn();
            int y = (int)Math.Floor(refY + 0.3);
            pos.Set(x, y, z);
            if (ba.GetChunkAtBlockPos(pos) == null) return c;
            c.Loaded = true;
            double h = Fill(x, y, z, out Block b, out var k);
            if (h > 0)
            {
                // in the ground: up to its top (also past a slab: a fence, a chest or a trunk may stand on it)
                for (int i = 0; i < Up; i++)
                {
                    double up = Fill(x, y + 1, z, out Block nb, out var nk);
                    if (up <= 0 || h < 0.99 && nk == EarthBlocks.Kind.Dirt) break;
                    if (i == Up - 1) { c.Wall = true; if (k == EarthBlocks.Kind.Dirt && nk == EarthBlocks.Kind.Dirt) c.Material = Blocks.MaterialOf(nb); return c; }
                    y++; h = up; b = nb; k = nk;
                }
            }
            else
            {
                int i = 0;
                while (h <= 0 && ++i < Down) h = Fill(x, --y, z, out b, out k);
                if (h <= 0) { c.Wall = c.Void = true; return c; }   // no bottom to be seen: nothing goes over the edge
            }
            // a thin layer of snow on a slab goes with the slab: it is no ground of its own, half a block above it
            while (k == EarthBlocks.Kind.Dirt && h < 0.99)
            {
                double low = Fill(x, y - 1, z, out Block lb, out var lk);
                if (low <= 0 || low > 0.99) break;
                y--; h = low; b = lb; k = lk;
            }
            c.Top = y + h;
            if (k == EarthBlocks.Kind.Dirt)
            {
                pos.Set(x, y, z);
                if (Allowed == null || Allowed(pos)) c.Material = Blocks.MaterialOf(b);
                // somebody's crop or plant pot stands on it
                Block over = At(x, y + 1, z);
                if (over.Id != 0 && c.Material != 0)
                {
                    var ok = Blocks.KindOf(over, ba, pos);
                    if (ok == EarthBlocks.Kind.Air && !over.ForFluidsLayer && !over.IsLiquid()) c.Material = 0;
                }
            }
            return c;
        }

        public double Repose(int m) => Blocks.Material(m)?.Repose ?? 0.75;
        public double Weight(int m) => Blocks.Material(m)?.Weight ?? 1;

        /// <summary>Clears what stands or lies in a block that is about to change (above dug ground, where dirt comes to rest).</summary>
        bool Clear(int x, int y, int z)
        {
            Block b = At(x, y, z);
            if (b.Id == 0) return true;
            var k = Blocks.KindOf(b, ba, pos);
            if (k == EarthBlocks.Kind.Air && (b.ForFluidsLayer || b.IsLiquid())) return true;
            if (k != EarthBlocks.Kind.Soft && k != EarthBlocks.Kind.Sweep) return false;
            if (Allowed != null && !Allowed(pos)) return false;
            Swept?.Invoke(pos, b);
            ba.SetBlock(0, pos);
            return true;
        }

        /// <summary>Takes the upper half of the dirt in one block. Returns its material (0 = refused) and how much it was.</summary>
        public int DigBlock(int x, int y, int z, out double amount)
        {
            amount = 0;
            Block b = At(x, y, z);
            if (Blocks.KindOf(b, ba, pos) != EarthBlocks.Kind.Dirt || Allowed != null && !Allowed(pos)) return 0;
            int m = Blocks.MaterialOf(b); double h = Blocks.HeightOf(b);
            if (!Clear(x, y + 1, z))
            {
                // snow that lies on a slab goes with it; under anything else that stands there nothing is dug away
                if (h > 0.99 || Blocks.KindOf(At(x, y + 1, z), ba, pos) != EarthBlocks.Kind.Dirt) return 0;
                ba.SetBlock(0, pos);
            }
            pos.Set(x, y, z);
            bool half = h > 0.51;
            ba.SetBlock(half ? Blocks.Material(m).SlabId : 0, pos);
            amount = half ? h - 0.5 : h;
            Edited?.Invoke(pos, false, m);
            return m;
        }

        public bool Dig(int x, int z, in EarthColumn at, out EarthColumn now)
        {
            now = at;
            int y = (int)Math.Ceiling(at.Top - 1e-6) - 1;
            if (DigBlock(x, y, z, out double v) == 0) return false;
            now = Column(x, z, at.Top - v - 0.31);
            return true;
        }

        /// <summary>Puts half a block of a material into a block that is empty or holds up to half a block of dirt.</summary>
        public bool RaiseBlock(int x, int y, int z, int material, out double top, out int replaced)
        {
            replaced = 0; top = 0;
            EarthMaterial m = Blocks.Material(material);
            if (m == null) return false;
            Block b = At(x, y, z);
            if (Allowed != null && !Allowed(pos)) return false;
            var k = Blocks.KindOf(b, ba, pos);
            if (k == EarthBlocks.Kind.Dirt)
            {
                double h = Blocks.HeightOf(b);
                if (h > 0.51) { if (h > 0.99) return false; h = 0.5; }
                bool fill = h > 0.49;
                int was = Blocks.MaterialOf(b);
                if (fill) Clear(x, y + 1, z);
                pos.Set(x, y, z);
                ba.SetBlock(fill ? m.Id : m.SlabId, pos);
                if (fill) { DropWater(); if (was != material) replaced = was; }
                top = y + (fill ? 1 : 0.5);
                Edited?.Invoke(pos, true, material);
                return true;
            }
            if (!Clear(x, y, z)) return false;
            pos.Set(x, y, z);
            ba.SetBlock(m.SlabId, pos);
            top = y + 0.5;
            Edited?.Invoke(pos, true, material);
            return true;
        }

        /// <summary>A full block takes the place of the water.</summary>
        void DropWater()
        {
            Block f = ba.GetBlock(pos, BlockLayersAccess.Fluid);
            if (f != null && f.Id != 0) ba.SetBlock(0, pos, BlockLayersAccess.Fluid);
        }

        public bool Raise(int x, int z, in EarthColumn at, int material, out EarthColumn now, out int replaced)
        {
            now = at;
            double part = at.Top - Math.Floor(at.Top + 1e-6);
            if (part > 0.01 && at.Material == 0) { replaced = 0; return false; }   // a slab of something else: nothing goes on top of half a block
            if (!RaiseBlock(x, (int)Math.Floor(at.Top + 1e-6), z, material, out double top, out replaced)) return false;
            now.Top = top; now.Material = material;
            return true;
        }
    }
}
