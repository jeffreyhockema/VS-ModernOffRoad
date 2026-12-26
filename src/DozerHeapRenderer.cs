using System;
using System.Collections.Generic;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// Draws the loose dirt of all bulldozers near the camera as small square columns with the texture of their material, four by
    /// four to a block. Dirt that has just turned into ground is drawn a moment longer, until the game has redrawn the chunk.
    /// </summary>
    public sealed class DozerHeapRenderer : IRenderer
    {
        public static readonly EnumRenderStage[] Stages = { EnumRenderStage.Opaque };
        public double RenderOrder => 0.37;
        public int RenderRange => 128;

        const int N = 4;
        const float Step = 1f / 16;

        sealed class Batch
        {
            public int Atlas, Quads, Room;
            public float[] Xyz = new float[0], Uv; public byte[] Rgba; public int[] Flags;
            public MeshRef Mesh; public MeshData Upload; public bool Used; public int Last;
        }
        struct Fresh { public int X, Y, Z, Material; public float H; public long Until; }

        readonly ICoreClientAPI capi;
        readonly List<DozerClient> all = new List<DozerClient>();
        readonly List<Batch> batches = new List<Batch>();
        readonly List<Fresh> ghosts = new List<Fresh>();
        readonly Dictionary<long, HeapTile> map = new Dictionary<long, HeapTile>();
        readonly Dictionary<int, TextureAtlasPosition> textures = new Dictionary<int, TextureAtlasPosition>();
        readonly Matrixf model = new Matrixf();
        double ox, oy, oz;

        public DozerHeapRenderer(ICoreClientAPI capi) { this.capi = capi; }

        public void Add(DozerClient d) { if (!all.Contains(d)) all.Add(d); }
        public void Remove(DozerClient d) => all.Remove(d);

        /// <summary>A half block has just become ground: cover the time until it can be seen.</summary>
        public void Ghost(BlockPos pos, bool up, int material)
        {
            for (int i = ghosts.Count - 1; i >= 0; i--) if (ghosts[i].X == pos.X && ghosts[i].Y == pos.Y && ghosts[i].Z == pos.Z) ghosts.RemoveAt(i);
            if (!up || ghosts.Count > 400) return;
            EarthBlocks e = EarthBlocks.For(capi.World);
            float h = e.HeightOf(capi.World.BlockAccessor.GetBlock(pos, BlockLayersAccess.Solid));
            ghosts.Add(new Fresh { X = pos.X, Y = pos.Y, Z = pos.Z, Material = material, H = h, Until = capi.ElapsedMilliseconds + 450 });
        }

        static readonly string[] FaceCodes = { "up", "north", "horizontals", "all", "side" };

        TextureAtlasPosition Texture(int material)
        {
            if (!textures.TryGetValue(material, out TextureAtlasPosition t))
            {
                Block b = EarthBlocks.For(capi.World).Material(material)?.Full;
                TextureAtlasPosition p = null;
                if (b?.Textures != null)
                    foreach (string code in FaceCodes)
                    {
                        // the entry "all" is only a template for the faces: it has no place in the atlas itself (id 0, the question marks)
                        if (!b.Textures.TryGetValue(code, out CompositeTexture c) || c == null) continue;
                        if (c.Baked != null && c.Baked.TextureSubId > 0) p = capi.BlockTextureAtlas.Positions[c.Baked.TextureSubId];
                        else if (c.Base != null) capi.BlockTextureAtlas.GetOrInsertTexture(c.Base.Clone().WithPathPrefixOnce("textures/").WithPathAppendixOnce(".png"), out _, out p);
                        if (p != null) break;
                    }
                t = p ?? capi.BlockTextureAtlas.UnknownTexturePosition;
                textures[material] = t;
            }
            return t;
        }

        static long Key(int x, int z) => ((long)x << 32) ^ (uint)z;

        public void OnRenderFrame(float dt, EnumRenderStage stage)
        {
            EntityPlayer self = capi.World.Player?.Entity;
            if (self == null || all.Count == 0 && ghosts.Count == 0) return;
            Vec3d cam = self.CameraPos;
            ox = Math.Floor(cam.X); oy = Math.Floor(cam.Y); oz = Math.Floor(cam.Z);
            foreach (Batch b in batches) { b.Quads = 0; }
            double lx = 0, ly = 0, lz = 0; int n = 0;

            foreach (DozerClient d in all)
            {
                List<HeapTile> tiles = d.Heap(Math.Min(dt, 0.2f));
                if (tiles.Count == 0) continue;
                double dx = tiles[0].X - cam.X, dz = tiles[0].Z - cam.Z;
                if (dx * dx + dz * dz > RenderRange * RenderRange) continue;
                map.Clear();
                foreach (HeapTile t in tiles) map[Key(t.X, t.Z)] = t;
                foreach (HeapTile t in tiles) { Draw(t); lx += t.X + 0.5; ly = Math.Max(ly, t.Top); lz += t.Z + 0.5; n++; }
            }
            long now = capi.ElapsedMilliseconds;
            for (int i = ghosts.Count - 1; i >= 0; i--)
            {
                Fresh g = ghosts[i];
                if (now > g.Until) { ghosts.RemoveAt(i); continue; }
                Box(Texture(g.Material), g.X, g.Y, g.Z, g.H);
                if (n == 0) { lx = g.X; ly = g.Y + 1; lz = g.Z; n = 1; }
            }
            if (n == 0) return;
            Render(cam, (int)(lx / n), (int)Math.Ceiling(ly + 1), (int)(lz / n));
        }

        // ------------------------------------------------------------------ mesh

        static float Snap(double h) => (float)Math.Round(h / Step) * Step;

        void Draw(in HeapTile t)
        {
            TextureAtlasPosition p = Texture(t.Material);
            Batch b = For(p.atlasTextureId);
            for (int iz = 0; iz < N; iz++)
                for (int ix = 0; ix < N; ix++)
                {
                    float h = Snap(t.H[iz * N + ix]);
                    if (h <= 0) continue;
                    float x0 = (float)(t.X - ox) + ix / 4f, z0 = (float)(t.Z - oz) + iz / 4f, x1 = x0 + 0.25f, z1 = z0 + 0.25f;
                    float ground = (float)(t.Top - oy), top = ground + h - 0.004f;
                    byte shade = (byte)(232 + ((t.X * 7 + ix) * 73 ^ (t.Z * 5 + iz) * 151) % 24);
                    float u0 = ix / 4f, v0 = iz / 4f;
                    Quad(b, p, BlockFacing.UP, shade, x0, top, z0, x0, top, z1, x1, top, z1, x1, top, z0, u0, v0, u0, v0 + 0.25f, u0 + 0.25f, v0 + 0.25f, u0 + 0.25f, v0);
                    Side(b, p, BlockFacing.NORTH, shade, x1, z0, x0, z0, ground, top, Beside(t, ix, iz - 1), u0);
                    Side(b, p, BlockFacing.SOUTH, shade, x0, z1, x1, z1, ground, top, Beside(t, ix, iz + 1), u0);
                    Side(b, p, BlockFacing.WEST, shade, x0, z0, x0, z1, ground, top, Beside(t, ix - 1, iz), v0);
                    Side(b, p, BlockFacing.EAST, shade, x1, z1, x1, z0, ground, top, Beside(t, ix + 1, iz), v0);
                }
        }

        /// <summary>Drawn height of the cell beside, in mesh coordinates; far below where no loose dirt lies.</summary>
        float Beside(in HeapTile t, int ix, int iz)
        {
            HeapTile o = t;
            if ((ix | iz) < 0 || ix >= N || iz >= N)
            {
                if (!map.TryGetValue(Key(t.X + (ix >> 2), t.Z + (iz >> 2)), out o)) return float.NegativeInfinity;
                ix &= 3; iz &= 3;
            }
            float h = Snap(o.H[iz * N + ix]);
            return (float)(o.Top - oy) + (h <= 0 ? 0 : h - 0.004f);
        }

        void Side(Batch b, TextureAtlasPosition p, BlockFacing f, byte shade, float xa, float za, float xb, float zb, float ground, float top, float beside, float u)
        {
            float low = Math.Max(ground, beside);
            while (top - low > 0.001f)
            {
                float next = Math.Max(low, (float)Math.Ceiling(top - 1.0001f));     // the texture starts again with every block of height
                float v0 = GameMath.Clamp((float)Math.Ceiling(top - 0.0001f) - top, 0, 1), v1 = GameMath.Clamp(v0 + top - next, 0, 1);
                Quad(b, p, f, shade, xa, top, za, xa, next, za, xb, next, zb, xb, top, zb, u, v0, u, v1, u + 0.25f, v1, u + 0.25f, v0);
                top = next;
            }
        }

        void Box(TextureAtlasPosition p, int x, int y, int z, float h)
        {
            const float e = 0.004f;
            Batch b = For(p.atlasTextureId);
            float x0 = (float)(x - ox) + e, z0 = (float)(z - oz) + e, x1 = x0 + 1 - 2 * e, z1 = z0 + 1 - 2 * e, low = (float)(y - oy), top = low + h - e;
            Quad(b, p, BlockFacing.UP, 255, x0, top, z0, x0, top, z1, x1, top, z1, x1, top, z0, 0, 0, 0, 1, 1, 1, 1, 0);
            void Wall(BlockFacing f, float xa, float za, float xb, float zb) => Quad(b, p, f, 255, xa, top, za, xa, low, za, xb, low, zb, xb, top, zb, 0, 1 - h, 0, 1, 1, 1, 1, 1 - h);
            Wall(BlockFacing.NORTH, x1, z0, x0, z0); Wall(BlockFacing.SOUTH, x0, z1, x1, z1); Wall(BlockFacing.WEST, x0, z0, x0, z1); Wall(BlockFacing.EAST, x1, z1, x1, z0);
        }

        Batch For(int atlas)
        {
            foreach (Batch b in batches) if (b.Atlas == atlas) return b;
            var n = new Batch { Atlas = atlas };
            batches.Add(n);
            return n;
        }

        void Quad(Batch b, TextureAtlasPosition p, BlockFacing f, byte shade,
            float ax, float ay, float az, float bx, float by, float bz, float cx, float cy, float cz, float dx, float dy, float dz,
            float au, float av, float bu, float bv, float cu, float cv, float du, float dv)
        {
            if (b.Quads * 12 + 12 > b.Xyz.Length)
            {
                int q = Math.Max(1024, b.Xyz.Length / 12 * 2);
                Array.Resize(ref b.Xyz, q * 12); Array.Resize(ref b.Uv, q * 8); Array.Resize(ref b.Rgba, q * 16); Array.Resize(ref b.Flags, q * 4);
            }
            int i = b.Quads * 12;
            float[] v = b.Xyz;
            v[i] = ax; v[i + 1] = ay; v[i + 2] = az; v[i + 3] = bx; v[i + 4] = by; v[i + 5] = bz; v[i + 6] = cx; v[i + 7] = cy; v[i + 8] = cz; v[i + 9] = dx; v[i + 10] = dy; v[i + 11] = dz;
            i = b.Quads * 8;
            float w = p.x2 - p.x1, h = p.y2 - p.y1;
            v = b.Uv;
            v[i] = p.x1 + au * w; v[i + 1] = p.y1 + av * h; v[i + 2] = p.x1 + bu * w; v[i + 3] = p.y1 + bv * h; v[i + 4] = p.x1 + cu * w; v[i + 5] = p.y1 + cv * h; v[i + 6] = p.x1 + du * w; v[i + 7] = p.y1 + dv * h;
            i = b.Quads * 16;
            for (int k = 0; k < 4; k++) { b.Rgba[i + k * 4] = b.Rgba[i + k * 4 + 1] = b.Rgba[i + k * 4 + 2] = shade; b.Rgba[i + k * 4 + 3] = 255; }
            i = b.Quads * 4;
            b.Flags[i] = b.Flags[i + 1] = b.Flags[i + 2] = b.Flags[i + 3] = f.NormalPackedFlags;
            b.Quads++;
        }

        // ------------------------------------------------------------------ drawing

        bool Upload(Batch b)
        {
            if (b.Quads == 0) return false;
            if (b.Mesh == null || b.Quads > b.Room)
            {
                b.Mesh?.Dispose();
                b.Room = b.Xyz.Length / 12;
                // UploadMesh, not AllocateEmptyMesh (see TyreTracks)
                var m = new MeshData(b.Room * 4, b.Room * 6, false, true, true, true);
                for (int q = 0; q < b.Room; q++)
                {
                    int i = q * 6, v = q * 4;
                    m.Indices[i] = v; m.Indices[i + 1] = v + 1; m.Indices[i + 2] = v + 2; m.Indices[i + 3] = v; m.Indices[i + 4] = v + 2; m.Indices[i + 5] = v + 3;
                }
                m.VerticesCount = b.Room * 4; m.IndicesCount = b.Room * 6;
                m.XyzStatic = m.UvStatic = m.RgbaStatic = m.FlagsStatic = false;
                b.Mesh = capi.Render.UploadMesh(m);
                b.Upload = new MeshData(false);
            }
            MeshData u = b.Upload;
            u.xyz = b.Xyz; u.Uv = b.Uv; u.Rgba = b.Rgba; u.Flags = b.Flags;
            // quads that are not in use collapse to a point
            int all = Math.Min(b.Room, Math.Max(b.Quads, b.Last));
            Array.Clear(b.Xyz, b.Quads * 12, (all - b.Quads) * 12);
            b.Last = b.Quads;
            u.VerticesCount = all * 4;
            capi.Render.UpdateMesh(b.Mesh, u);
            return true;
        }

        void Render(Vec3d cam, int lx, int ly, int lz)
        {
            IRenderAPI rpi = capi.Render;
            bool any = false;
            foreach (Batch b in batches) { b.Used = Upload(b); any |= b.Used; }
            if (!any) return;
            rpi.GlDisableCullFace();
            rpi.GLEnableDepthTest();
            rpi.GlToggleBlend(false);
            IStandardShaderProgram prog = rpi.PreparedStandardShader(lx, ly, lz);
            try
            {
                prog.NormalShaded = 1;
                prog.AlphaTest = 0.01f;
                prog.ViewMatrix = rpi.CameraMatrixOriginf;
                prog.ProjectionMatrix = rpi.CurrentProjectionMatrix;
                prog.ModelMatrix = model.Identity().Translate((float)(ox - cam.X), (float)(oy - cam.Y), (float)(oz - cam.Z)).Values;
                foreach (Batch b in batches)
                {
                    if (!b.Used) continue;
                    prog.Tex2D = b.Atlas;
                    rpi.RenderMesh(b.Mesh);
                }
            }
            finally
            {
                prog.Stop();
                rpi.GlEnableCullFace();
            }
        }

        public void Dispose()
        {
            foreach (Batch b in batches) b.Mesh?.Dispose();
            batches.Clear(); all.Clear(); ghosts.Clear();
        }
    }
}
