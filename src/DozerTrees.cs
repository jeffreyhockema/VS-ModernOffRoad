using System;
using System.Collections.Generic;
using DirtBike.Sim;
using ProtoBuf;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>Server -> everybody near: a tree has been pushed over; its blocks are gone, the clients draw how it falls.</summary>
    [ProtoContract]
    public class TreeFallMsg
    {
        [ProtoMember(1)] public long VehicleId;
        /// <summary>Middle of its foot.</summary>
        [ProtoMember(2)] public double X;
        [ProtoMember(3)] public int Y;
        [ProtoMember(4)] public double Z;
        /// <summary>The way it falls.</summary>
        [ProtoMember(5)] public float Yaw;
        /// <summary>Its blocks: x, y, z from the floor of the foot (+128 each, 8 bits each) and what they are.</summary>
        [ProtoMember(6, IsPacked = true)] public int[] At;
        [ProtoMember(7, IsPacked = true)] public int[] Id;
    }

    /// <summary>Which blocks go over together when the blade runs into a tree. The same on both sides.</summary>
    public static class DozerTrees
    {
        public const int MostLogs = 14, MostLeaves = 300;

        static string Group(Block b) => b.Attributes?["treeFellingGroupCode"].AsString();
        public static bool IsLog(Block b) => b.BlockMaterial == EnumBlockMaterial.Wood && b.Attributes?["treeFellingGroupCode"].Exists == true;
        public static bool IsCrown(Block b) => b.BlockMaterial == EnumBlockMaterial.Leaves && b.Attributes?["treeFellingGroupCode"].Exists == true;

        /// <summary>The tree that a log belongs to, if the blade can push it over.</summary>
        public static bool OfLog(IWorldAccessor world, BlockPos log, out ICollection<BlockPos> tree)
        {
            tree = null;
            ItemAxe axe = null;
            foreach (Item i in world.Items) if (i is ItemAxe a) { axe = a; break; }
            if (axe == null) return false;
            Stack<BlockPos> all = axe.FindTree(world, log.Copy(), out _, out _);
            if (all == null || all.Count == 0) return false;
            int logs = 0;
            foreach (BlockPos p in all) if (world.BlockAccessor.GetBlock(p).BlockMaterial == EnumBlockMaterial.Wood && ++logs > MostLogs) return false;
            var whole = new HashSet<BlockPos>(all);
            AddCrown(world.BlockAccessor, log, whole);
            tree = whole;
            return true;
        }

        /// <summary>
        /// The axe takes only the most common of the up to eight groups of leaves that a crown is made of; the rest would hang in the air. Here all
        /// leaves of the same kind go that hang together with the tree, and the logs that only they hold, except for those at the trunk of another one.
        /// </summary>
        static void AddCrown(IBlockAccessor ba, BlockPos foot, HashSet<BlockPos> tree)
        {
            string wood = Group(ba.GetBlock(foot));
            if (string.IsNullOrEmpty(wood)) return;
            var open = new Queue<BlockPos>(tree); var left = new HashSet<BlockPos>(); var standing = new HashSet<BlockPos>(); int more = 0;
            while (open.Count > 0 && more < MostLeaves)
            {
                BlockPos p = open.Dequeue();
                foreach (Vec3i d in Vec3i.DirectAndIndirectNeighbours)
                {
                    BlockPos q = p.AddCopy(d.X, d.Y, d.Z);
                    if (q.Y < foot.Y || Math.Abs(q.X - foot.X) > 7 || Math.Abs(q.Z - foot.Z) > 7 || tree.Contains(q) || left.Contains(q)) continue;
                    if (!OfKind(ba.GetBlock(q, BlockLayersAccess.Solid), wood, EnumBlockMaterial.Leaves)) continue;
                    bool others = false;
                    foreach (Vec3i e in Vec3i.DirectAndIndirectNeighbours)
                    {
                        BlockPos r = q.AddCopy(e.X, e.Y, e.Z);
                        if (tree.Contains(r) || !OfKind(ba.GetBlock(r, BlockLayersAccess.Solid), wood, EnumBlockMaterial.Wood)) continue;
                        if (standing.Contains(r) || Stands(ba, r, wood, tree, out HashSet<BlockPos> piece)) { standing.Add(r); others = true; break; }
                        foreach (BlockPos l in piece) { tree.Add(l); open.Enqueue(l); }
                    }
                    if (others) { left.Add(q); continue; }
                    tree.Add(q); open.Enqueue(q); more++;
                }
            }
        }

        /// <summary>Do these logs belong to a tree that stands by itself? If not: all of the piece.</summary>
        static bool Stands(IBlockAccessor ba, BlockPos log, string wood, HashSet<BlockPos> tree, out HashSet<BlockPos> piece)
        {
            piece = new HashSet<BlockPos> { log };
            var open = new Queue<BlockPos>(); open.Enqueue(log);
            while (open.Count > 0)
            {
                BlockPos p = open.Dequeue();
                Block under = ba.GetBlock(p.DownCopy(), BlockLayersAccess.Solid);
                if (under.Id != 0 && under.BlockMaterial != EnumBlockMaterial.Leaves && under.BlockMaterial != EnumBlockMaterial.Wood && under.SideSolid[BlockFacing.UP.Index]) return true;
                foreach (Vec3i d in Vec3i.DirectAndIndirectNeighbours)
                {
                    BlockPos q = p.AddCopy(d.X, d.Y, d.Z);
                    if (piece.Contains(q) || tree.Contains(q) || !OfKind(ba.GetBlock(q, BlockLayersAccess.Solid), wood, EnumBlockMaterial.Wood)) continue;
                    if (piece.Count >= MostLogs) return true;
                    piece.Add(q); open.Enqueue(q);
                }
            }
            return false;
        }

        static bool OfKind(Block b, string wood, EnumBlockMaterial material)
        {
            if (b.Id == 0 || b.BlockMaterial != material) return false;
            string g = Group(b);
            return g != null && (g == wood || g.Length == wood.Length + 1 && char.IsDigit(g[0]) && g.EndsWith(wood, StringComparison.Ordinal));
        }

        /// <summary>
        /// The tree that leaves belong to, if no trunk of it can be reached by the blade: the smallest trees have none, or only higher up.
        /// False = only these leaves are in the way (<paramref name="seen"/>: that holds for all of these).
        /// </summary>
        public static bool OfLeaves(IWorldAccessor world, BlockPos leaf, out ICollection<BlockPos> tree, out HashSet<BlockPos> seen)
        {
            tree = null; seen = new HashSet<BlockPos> { leaf.Copy() };
            IBlockAccessor ba = world.BlockAccessor;
            string code = Group(ba.GetBlock(leaf));
            if (code == null) return false;
            var open = new Queue<BlockPos>(); open.Enqueue(leaf.Copy());
            BlockPos log = null; bool stands = false;
            while (open.Count > 0)
            {
                BlockPos p = open.Dequeue();
                foreach (Vec3i d in Vec3i.DirectAndIndirectNeighbours)
                {
                    BlockPos q = p.AddCopy(d.X, d.Y, d.Z);
                    if (seen.Contains(q)) continue;
                    Block b = ba.GetBlock(q, BlockLayersAccess.Solid);
                    if (b.Id == 0) continue;
                    string g = Group(b);
                    if (b.BlockMaterial == EnumBlockMaterial.Leaves) { if (g == code) { seen.Add(q); open.Enqueue(q); } }
                    else if (b.BlockMaterial == EnumBlockMaterial.Wood) { if (g != null && code.EndsWith(g, StringComparison.Ordinal) && (log == null || q.Y < log.Y)) log = q; }
                    else if (d.X == 0 && d.Z == 0 && d.Y < 0 && b.SideSolid[BlockFacing.UP.Index]) stands = true;
                }
                if (seen.Count > MostLeaves) return false;
            }
            if (log == null) { if (stands) tree = seen; return stands; }

            // down to the foot of its trunk
            for (int n = 0; n < 30; n++)
            {
                BlockPos under = null;
                for (int dz = -1; dz <= 1 && under == null; dz++)
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        BlockPos q = log.AddCopy(dx, -1, dz);
                        Block b = ba.GetBlock(q, BlockLayersAccess.Solid);
                        if (IsLog(b) && code.EndsWith(Group(b), StringComparison.Ordinal)) { under = q; break; }
                    }
                if (under == null) break;
                log = under;
            }
            if (log.Y <= leaf.Y + 1 || !OfLog(world, log, out ICollection<BlockPos> upper)) return false;
            var both = new HashSet<BlockPos>(upper); both.UnionWith(seen);
            tree = both;
            return true;
        }

        /// <summary>What the clients need to draw it. Before the blocks are taken away.</summary>
        public static TreeFallMsg Message(IWorldAccessor world, ICollection<BlockPos> tree, long vehicle, double yaw, double vx, double vz)
        {
            // the foot: the lowest logs, or the lowest leaves of a tree without any
            int low = int.MaxValue; bool logs = false; double sx = 0, sz = 0; int n = 0, dim = 0;
            foreach (BlockPos p in tree) if (world.BlockAccessor.GetBlock(p).BlockMaterial == EnumBlockMaterial.Wood) { logs = true; break; }
            foreach (BlockPos p in tree)
            {
                if (logs && world.BlockAccessor.GetBlock(p).BlockMaterial != EnumBlockMaterial.Wood) continue;
                if (p.Y < low) { low = p.Y; sx = sz = 0; n = 0; dim = p.InternalY - p.Y; }
                if (p.Y == low) { sx += p.X + 0.5; sz += p.Z + 0.5; n++; }
            }
            if (n == 0) return null;
            sx /= n; sz /= n;
            int fx = (int)Math.Floor(sx), fz = (int)Math.Floor(sz);
            var at = new List<int>(); var id = new List<int>();
            foreach (BlockPos p in tree)
            {
                int x = p.X - fx + 128, y = p.Y - low + 128, z = p.Z - fz + 128;
                if ((x | y | z) < 0 || x > 255 || y > 255 || z > 255 || at.Count >= 1500) continue;
                Block b = world.BlockAccessor.GetBlock(p);
                if (b.Id == 0) continue;
                at.Add(x | y << 8 | z << 16); id.Add(b.Id);
            }
            // one hit by the end of the blade falls a little outwards
            double side = (sx - vx) * Math.Cos(yaw) - (sz - vz) * Math.Sin(yaw);
            return new TreeFallMsg { VehicleId = vehicle, X = sx, Y = low + dim, Z = sz, Yaw = (float)(yaw + GameMath.Clamp(side * 0.12, -0.35, 0.35)), At = at.ToArray(), Id = id.ToArray() };
        }
    }

    /// <summary>Draws the trees that bulldozers have pushed over, from the first lean until the crown has burst on the ground.</summary>
    public sealed class DozerTreeRenderer : IRenderer
    {
        public static readonly EnumRenderStage[] Stages = { EnumRenderStage.Opaque, EnumRenderStage.ShadowFar, EnumRenderStage.ShadowNear };
        public double RenderOrder => 0.38;
        public int RenderRange => 128;

        /// <summary>Seconds after the landing: the crown is gone, the trunk is gone.</summary>
        const double CrownStays = 0.45, TrunkStays = 1.8;

        sealed class Falling
        {
            public TreeFall Fall; public long Vehicle; public double X, Y, Z, Dx, Dz, Top;
            public MultiTextureMeshRef Trunk, Crown;
            public readonly List<Vec3f> Leaves = new List<Vec3f>(), Wood = new List<Vec3f>();
            public int[] LeafColours, WoodColours;
            public Block Thud;
            public readonly float[] Model = new float[16];
            public void Dispose() { Trunk?.Dispose(); Crown?.Dispose(); Trunk = Crown = null; }
        }

        readonly ICoreClientAPI capi;
        readonly List<Falling> all = new List<Falling>();
        readonly float[] shadow = new float[16];

        public DozerTreeRenderer(ICoreClientAPI capi) { this.capi = capi; }

        public void Add(TreeFallMsg m)
        {
            int n = Math.Min(m?.At?.Length ?? 0, m?.Id?.Length ?? 0);
            if (n == 0 || all.Count >= 24) return;
            var f = new Falling { Vehicle = m.VehicleId, X = m.X, Y = m.Y, Z = m.Z, Dx = Math.Sin(m.Yaw), Dz = Math.Cos(m.Yaw) };
            MeshData trunk = null, crown = null;
            var pos = new BlockPos(0, 0, 0, 0);
            int fx = (int)Math.Floor(m.X), fz = (int)Math.Floor(m.Z);
            Block leaf = null, log = null;
            double high = 1;
            for (int i = 0; i < n; i++)
            {
                Block b = m.Id[i] > 0 && m.Id[i] < capi.World.Blocks.Count ? capi.World.Blocks[m.Id[i]] : null;
                if (b == null || b.Id == 0) continue;
                int x = (m.At[i] & 255) - 128, y = (m.At[i] >> 8 & 255) - 128, z = (m.At[i] >> 16 & 255) - 128;
                bool wood = b.BlockMaterial == EnumBlockMaterial.Wood;
                float ox = (float)(fx + x - m.X), oz = (float)(fz + z - m.Z);
                (wood ? f.Wood : f.Leaves).Add(new Vec3f(ox + 0.5f, y + 0.5f, oz + 0.5f));
                if (wood) log ??= b; else leaf ??= b;
                high = Math.Max(high, y + 1);
                MeshData mesh = capi.TesselatorManager.GetDefaultBlockMesh(b)?.Clone();
                if (mesh == null || mesh.VerticesCount == 0) continue;
                pos.Set(fx + x, m.Y + y, fz + z);
                Tint(mesh, b, pos);
                mesh.Translate(ox, y, oz);
                ref MeshData to = ref wood ? ref trunk : ref crown;
                if (to == null) to = mesh; else to.AddMeshData(mesh);
            }
            if (trunk == null && crown == null) return;
            if (trunk != null) f.Trunk = capi.Render.UploadMultiTextureMesh(trunk);
            if (crown != null) f.Crown = capi.Render.UploadMultiTextureMesh(crown);
            f.Top = high; f.Thud = log ?? leaf;
            pos.Set(fx, m.Y, fz);
            f.LeafColours = Colours(leaf, pos); f.WoodColours = Colours(log, pos);
            f.Fall = new TreeFall(high, RestAngle(f, high));
            all.Add(f);
        }

        int[] Colours(Block b, BlockPos pos)
        {
            if (b == null) return null;
            var c = new int[6];
            for (int i = 0; i < c.Length; i++) c[i] = b.GetRandomColor(capi, pos, BlockFacing.UP);
            return c;
        }

        /// <summary>The colour of the climate and the season, which the game's chunk shader adds; and no waving in the wind.</summary>
        void Tint(MeshData mesh, Block b, BlockPos pos)
        {
            if (mesh.Flags != null) for (int i = 0; i < mesh.VerticesCount; i++) mesh.Flags[i] &= ~VertexFlags.WindBitsMask;
            string climate = b.ClimateColorMapForMap, season = b.SeasonColorMapForMap;
            if (climate == null && season == null || mesh.Rgba == null) return;
            int c = capi.World.ApplyColorMapOnRgba(climate, season, -1, pos.X, pos.Y, pos.Z, false);
            byte cr = (byte)c, cg = (byte)(c >> 8), cb = (byte)(c >> 16);
            byte[] ids = mesh.ClimateColorMapIds, ids2 = mesh.SeasonColorMapIds;
            bool perFace = ids != null && mesh.ColorMapIdsCount >= mesh.VerticesCount / 4;
            for (int i = 0; i < mesh.VerticesCount; i++)
            {
                if (perFace && ids[i / 4] == 0 && (ids2 == null || ids2[i / 4] == 0)) continue;
                mesh.Rgba[i * 4] = (byte)(mesh.Rgba[i * 4] * cr / 255);
                mesh.Rgba[i * 4 + 1] = (byte)(mesh.Rgba[i * 4 + 1] * cg / 255);
                mesh.Rgba[i * 4 + 2] = (byte)(mesh.Rgba[i * 4 + 2] * cb / 255);
            }
        }

        /// <summary>It lies when about a quarter of it would be in the ground, which may rise or fall that way.</summary>
        double RestAngle(Falling f, double high)
        {
            double d = Math.Max(2, high * 0.7), rise = 0;
            IBlockAccessor ba = capi.World.BlockAccessor;
            var p = new BlockPos((int)Math.Floor(f.X + f.Dx * d), 0, (int)Math.Floor(f.Z + f.Dz * d), 0);
            for (int y = (int)f.Y + 4; y >= f.Y - 5; y--)
            {
                p.Y = y;
                Block b = ba.GetBlock(p, BlockLayersAccess.Solid);
                if (b.Id == 0 || b.BlockMaterial == EnumBlockMaterial.Leaves || b.BlockMaterial == EnumBlockMaterial.Wood || !b.SideSolid[BlockFacing.DOWN.Index]) continue;
                rise = GameMath.Clamp((y + 1 - f.Y) / d, -0.6, 0.6);
                break;
            }
            for (double a = 0.7; a < 1.9; a += 0.04)
            {
                int under = 0; double s = Math.Sin(a), c = Math.Cos(a);
                void Count(List<Vec3f> l) { foreach (Vec3f v in l) { double along = v.X * f.Dx + v.Z * f.Dz; if (v.Y * c - along * s < rise * (along * c + v.Y * s) - 0.2) under++; } }
                Count(f.Leaves); Count(f.Wood);
                if (under > 0.24 * (f.Leaves.Count + f.Wood.Count)) return a;
            }
            return 1.6;
        }

        public void OnRenderFrame(float dt, EnumRenderStage stage)
        {
            if (all.Count == 0) return;
            Vec3d cam = capi.World.Player?.Entity?.CameraPos;
            if (cam == null) return;
            if (stage == EnumRenderStage.Opaque) Move(capi.IsGamePaused ? 0 : dt);
            IRenderAPI rpi = capi.Render;
            if (stage != EnumRenderStage.Opaque)
            {
                foreach (Falling f in all)
                {
                    Place(f, cam);
                    Mat4f.Mul(shadow, rpi.CurrentModelviewMatrix, f.Model);
                    Mat4f.Mul(shadow, rpi.CurrentProjectionMatrix, shadow);
                    rpi.CurrentActiveShader.UniformMatrix("mvpMatrix", shadow);
                    rpi.CurrentActiveShader.Uniform("origin", 0f, 0f, 0f);
                    if (f.Trunk != null) rpi.RenderMultiTextureMesh(f.Trunk, "tex2d");
                    if (f.Crown != null) rpi.RenderMultiTextureMesh(f.Crown, "tex2d");
                }
                return;
            }
            if (all.Count == 0) return;
            rpi.GlDisableCullFace();
            rpi.GLEnableDepthTest();
            foreach (Falling f in all)
            {
                Place(f, cam);
                // light from above it: where the trunk stood the game may still count the block as dark
                IStandardShaderProgram prog = rpi.PreparedStandardShader((int)Math.Floor(f.X), (int)(f.Y + f.Top + 1), (int)Math.Floor(f.Z));
                try
                {
                    prog.NormalShaded = 1;
                    prog.AlphaTest = 0.3f;
                    prog.ViewMatrix = rpi.CameraMatrixOriginf;
                    prog.ProjectionMatrix = rpi.CurrentProjectionMatrix;
                    prog.ModelMatrix = f.Model;
                    if (f.Trunk != null) rpi.RenderMultiTextureMesh(f.Trunk, "tex");
                    if (f.Crown != null) rpi.RenderMultiTextureMesh(f.Crown, "tex");
                }
                finally { prog.Stop(); }
            }
            rpi.GlEnableCullFace();
        }

        void Place(Falling f, Vec3d cam)
        {
            Mat4f.Identity(f.Model);
            Mat4f.Translate(f.Model, f.Model, (float)(f.X + f.Dx * f.Fall.Foot - cam.X), (float)(f.Y - cam.Y), (float)(f.Z + f.Dz * f.Fall.Foot - cam.Z));
            Mat4f.Rotate(f.Model, f.Model, (float)f.Fall.Angle, new[] { (float)f.Dz, 0f, (float)-f.Dx });
        }

        void Move(float dt)
        {
            for (int i = all.Count - 1; i >= 0; i--)
            {
                Falling f = all[i];
                double blade = double.NegativeInfinity;
                if (capi.World.GetEntityById(f.Vehicle) is EntityDirtBike v && v.DozerWork != null)
                {
                    BikePose p = v.Pose;
                    if (p != null && p.Valid && p.Speed > 0)
                    {
                        // the face of the blade, along the way it falls, while the tree is before it
                        double rx = p.X + Math.Sin(p.Yaw) * v.DozerWork.Spec.BladeAhead - f.X, rz = p.Z + Math.Cos(p.Yaw) * v.DozerWork.Spec.BladeAhead - f.Z;
                        double side = rx * f.Dz - rz * f.Dx;
                        if (Math.Abs(side) < 2.8) blade = rx * f.Dx + rz * f.Dz + 0.5;
                    }
                }
                if (f.Fall.Step(dt, blade)) Land(f);
                if (f.Fall.Down > CrownStays && f.Crown != null) { Burst(f, f.Leaves, f.LeafColours, 5, 0.9f); f.Crown.Dispose(); f.Crown = null; }
                if (f.Fall.Down > TrunkStays) { if (f.Trunk != null) Burst(f, f.Wood, f.WoodColours, 7, 0.5f); f.Dispose(); all.RemoveAt(i); }
                else if (f.Trunk == null && f.Crown == null) { f.Dispose(); all.RemoveAt(i); }
            }
        }

        void Land(Falling f)
        {
            Burst(f, f.Leaves, f.LeafColours, 3, 1.6f);
            double reach = f.Top * 0.6;
            double x = f.X + f.Dx * (f.Fall.Foot + reach), z = f.Z + f.Dz * (f.Fall.Foot + reach);
            float big = (float)GameMath.Clamp(f.Top / 8, 0.4, 1);
            capi.World.PlaySoundAt(new AssetLocation("game:sounds/block/dirt" + (1 + capi.World.Rand.Next(4))), x, f.Y + 0.5, z, null, 0.6f, 40, big);
            capi.World.PlaySoundAt(new AssetLocation("game:sounds/block/leafy-picking"), x, f.Y + 0.5, z, null, 0.7f, 40, big);
        }

        /// <summary>Bits fly from where the blocks of the lying tree are now.</summary>
        void Burst(Falling f, List<Vec3f> blocks, int[] colours, int each, float speed)
        {
            if (colours == null || blocks.Count == 0) return;
            Random rnd = capi.World.Rand;
            int step = Math.Max(1, blocks.Count / 90);
            double s = Math.Sin(f.Fall.Angle), c = Math.Cos(f.Fall.Angle);
            for (int i = 0; i < blocks.Count; i += step)
            {
                Vec3f v = blocks[i];
                double along = v.X * f.Dx + v.Z * f.Dz, side = v.X * f.Dz - v.Z * f.Dx, a = along * c + v.Y * s + f.Fall.Foot, y = Math.Max(0.1, v.Y * c - along * s);
                var at = new Vec3d(f.X + f.Dx * a + f.Dz * side - 0.5, f.Y + y - 0.3, f.Z + f.Dz * a - f.Dx * side - 0.5);
                capi.World.SpawnParticles(new SimpleParticleProperties(each, each + 2, colours[rnd.Next(colours.Length)], at, at.AddCopy(1, 0.8, 1),
                    new Vec3f(-speed, 0.2f, -speed), new Vec3f(speed, 0.6f + speed, speed), 1.4f, 0.55f, 0.35f, 0.9f, EnumParticleModel.Cube));
            }
        }

        public void Dispose() { foreach (Falling f in all) f.Dispose(); all.Clear(); }
    }
}
