using System;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// The tyre tracks of one vehicle: a ring of flat quads lying on the block tops, one draw call. This class only knows
    /// geometry and drawing; VehicleEffects decides where the ground is, where a strip has to break and how strong it is.
    ///
    /// Drawing: standard shader, Opaque stage, order 0.38: right after the terrain (0.37) and before entities (0.4) and
    /// water, alpha blended with depth test on and depth writes off. So the ground is already there to be tinted, and wheels,
    /// plants drawn as entities and water go over the tracks by themselves. The colour is mostly a darker version of
    /// the ground's own colour laid over the lit, shadowed, fogged ground, which is why one light value for the whole mesh is enough.
    /// Z-fighting: the quads lie LIFT above the block top, plus a clip-space offset (as vanilla's decals.vsh does it)
    /// that grows with the distance where depth precision runs out.
    ///
    /// Precision: vertices are floats relative to a local origin near the vehicle (moved along when it gets far away); the
    /// origin minus the camera is taken in double.
    ///
    /// Cost: a moving wheel rewrites one quad per frame (BufferSubData of a few hundred bytes); the fade rewrites the
    /// colours of the ring (about 25 KB) four times a second while the tracks are near enough to be drawn.
    /// </summary>
    public sealed class TyreTracks : IRenderer
    {
        public double RenderOrder => 0.38;
        public int RenderRange => 160;

        const int QuadsPerWheel = 420;        // x 0.42 blocks = about 175 blocks of track behind every wheel
        const float SegLength = 0.42f;
        const float TilePerBlock = 2f;        // the texture is half a block long
        const float Lift = 0.012f;
        const float ZOffset = 0.0004f;
        public const double DrawDistance = 140;
        const double RebaseDistance = 400;
        const int MaxDirty = 64;

        static readonly AssetLocation TextureLoc = new AssetLocation("modernvehicles", "textures/fx/tyretracks.png");
        static LoadedTexture texture;         // shared by all vehicles
        static int textureUsers;
        static bool textureFailed;

        /// <summary>The growing end of one wheel's strip.</summary>
        struct Strip
        {
            public int Slot;                  // quad being stretched, -1 = none
            public bool Active;
            public double Lx, Lz, Rx, Rz;     // last finished edge (world)
            public double Y;
            public float V, Alpha;
        }

        readonly ICoreClientAPI capi;
        readonly Strip[] strips;
        readonly int cap;

        // ring of quads (CPU copy: the source of every upload)
        readonly float[] xyz, uv;
        readonly byte[] rgba;
        readonly float[] born, life;
        readonly byte[] alpha0, alpha1;       // strength at the start / end edge, before fading
        int head;                             // next slot to write
        double ox, oy, oz;
        bool hasOrigin;

        readonly int[] dirty = new int[MaxDirty];
        int dirtyCount;
        bool dirtyAll;

        float time, lastDeath, fadeTimer;
        double minX, minZ, maxX, maxZ;        // box of the living quads (world)
        bool near;
        double lightX, lightY, lightZ;

        MeshRef mesh;
        readonly MeshData upload, colors;
        readonly Matrixf modelMat = new Matrixf();
        bool disposed, broken;

        public TyreTracks(ICoreClientAPI capi, int wheels)
        {
            this.capi = capi;
            cap = QuadsPerWheel * wheels;
            strips = new Strip[wheels];
            for (int i = 0; i < wheels; i++) strips[i].Slot = -1;
            xyz = new float[cap * 12];
            uv = new float[cap * 8];
            rgba = new byte[cap * 16];
            born = new float[cap];
            life = new float[cap];
            alpha0 = new byte[cap];
            alpha1 = new byte[cap];
            // partial updates: only the arrays that are set are written (ClientPlatformWindows.UpdateMesh)
            upload = new MeshData(false) { xyz = new float[cap * 12], Uv = new float[cap * 8], Rgba = new byte[cap * 16] };
            colors = new MeshData(false) { Rgba = rgba };
            textureUsers++;
            capi.Event.RegisterRenderer(this, EnumRenderStage.Opaque, "dirtbike-tracks");
        }

        // ================================================================== building

        public bool IsActive(int wheel) => strips[wheel].Active;

        /// <summary>Starts a strip with its first edge (left and right end, on the ground).</summary>
        public void Begin(int wheel, double lx, double lz, double rx, double rz, double y, float strength)
        {
            ref Strip s = ref strips[wheel];
            s.Active = true;
            s.Slot = -1;
            s.Lx = lx; s.Lz = lz; s.Rx = rx; s.Rz = rz;
            s.Y = y;
            s.Alpha = strength;
        }

        public void End(int wheel)
        {
            ref Strip s = ref strips[wheel];
            s.Active = false;
            s.Slot = -1;
        }

        /// <summary>
        /// Stretches the strip to a new edge at the same height. <paramref name="length"/> = distance from the last finished
        /// edge. Edges are shared by neighbouring quads, so bends have no gaps.
        /// </summary>
        /// <param name="rgb">0xRRGGBB, multiplied with the texture.</param>
        /// <param name="smear">The streaky half of the texture (rubber, water) instead of the tread.</param>
        /// <returns>True when the quad is complete: lengths count from this edge now.</returns>
        public bool Extend(int wheel, double lx, double lz, double rx, double rz, float length, int rgb, float strength, float lifetime, bool smear)
        {
            ref Strip s = ref strips[wheel];
            if (!s.Active || broken) return false;
            if (!hasOrigin || Math.Abs(lx - ox) > RebaseDistance || Math.Abs(lz - oz) > RebaseDistance || Math.Abs(s.Y - oy) > RebaseDistance)
                Rebase(lx, s.Y, lz);

            if (s.Slot < 0)
            {
                s.Slot = head;
                head = (head + 1) % cap;
                int q0 = s.Slot;
                for (int i = 0; i < strips.Length; i++)     // a wheel that stood still for a whole lap of the ring
                    if (i != wheel && strips[i].Slot == q0) strips[i].Slot = -1;
            }
            int q = s.Slot;
            float v1 = s.V + length * TilePerBlock;
            float u0 = smear ? 0.5f : 0f, u1 = smear ? 1f : 0.5f;
            float y = (float)(s.Y - oy) + Lift;
            // start left, start right, end right, end left
            Vertex(q, 0, s.Lx, y, s.Lz, u0, s.V);
            Vertex(q, 1, s.Rx, y, s.Rz, u1, s.V);
            Vertex(q, 2, rx, y, rz, u1, v1);
            Vertex(q, 3, lx, y, lz, u0, v1);
            born[q] = time;
            life[q] = lifetime;
            alpha0[q] = Alpha(s.Alpha);
            alpha1[q] = Alpha(strength);
            for (int k = 0, c = q * 16; k < 4; k++, c += 4)
            {
                rgba[c] = (byte)(rgb >> 16);
                rgba[c + 1] = (byte)(rgb >> 8);
                rgba[c + 2] = (byte)rgb;
                rgba[c + 3] = k < 2 ? alpha0[q] : alpha1[q];
            }
            if (time + lifetime > lastDeath) lastDeath = time + lifetime;
            if (dirtyCount < MaxDirty) dirty[dirtyCount++] = q; else dirtyAll = true;
            GrowBox(lx, lz);
            GrowBox(s.Lx, s.Lz);

            if (length < SegLength) return false;
            // finished: the next quad starts at this edge
            s.Slot = -1;
            s.Lx = lx; s.Lz = lz; s.Rx = rx; s.Rz = rz;
            s.V = v1 - (float)Math.Floor(v1);
            s.Alpha = strength;
            return true;
        }

        /// <summary>Where the light for the whole mesh is sampled (the vehicle's position).</summary>
        public void SetLightPos(double x, double y, double z) { lightX = x; lightY = y; lightZ = z; }

        static byte Alpha(float v) => (byte)(v <= 0 ? 0 : v >= 1 ? 255 : v * 255f);

        void Vertex(int q, int k, double x, float y, double z, float u, float v)
        {
            int p = q * 12 + k * 3, t = q * 8 + k * 2;
            xyz[p] = (float)(x - ox);
            xyz[p + 1] = y;
            xyz[p + 2] = (float)(z - oz);
            uv[t] = u;
            uv[t + 1] = v;
        }

        void GrowBox(double x, double z)
        {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;
        }

        void Rebase(double x, double y, double z)
        {
            double nx = Math.Floor(x), ny = Math.Floor(y), nz = Math.Floor(z);
            if (!hasOrigin)
            {
                hasOrigin = true;
                minX = maxX = x; minZ = maxZ = z;
            }
            else
            {
                float dx = (float)(ox - nx), dy = (float)(oy - ny), dz = (float)(oz - nz);
                for (int i = 0; i < xyz.Length; i += 3) { xyz[i] += dx; xyz[i + 1] += dy; xyz[i + 2] += dz; }
                dirtyAll = true;
            }
            ox = nx; oy = ny; oz = nz;
        }

        // ================================================================== drawing

        public void OnRenderFrame(float dt, EnumRenderStage stage)
        {
            if (disposed || broken || !hasOrigin) return;
            if (!capi.IsGamePaused) { time += dt; fadeTimer -= dt; }
            if (time > lastDeath) return;                   // everything faded; the ring is reused later
            Vec3d cam = capi.World.Player?.Entity?.CameraPos;
            if (cam == null) return;

            if (fadeTimer <= 0)
            {
                fadeTimer = 0.25f;
                double ddx = Math.Max(0, Math.Max(minX - cam.X, cam.X - maxX)), ddz = Math.Max(0, Math.Max(minZ - cam.Z, cam.Z - maxZ));
                near = ddx * ddx + ddz * ddz < DrawDistance * DrawDistance;
                if (near) Fade();
            }
            if (!near) return;

            try
            {
                if (!Prepare()) return;
                Upload();
                Draw(cam);
            }
            catch (Exception e)
            {
                broken = true;                              // decoration: never worth a crash or a log line per frame
                capi.Logger.Error("[modernvehicles] tyre tracks switched off: {0}", e);
            }
        }

        /// <summary>Ageing: full strength for the first 40 % of a quad's life, then smoothly to nothing; the oldest tenth of
        /// the ring fades out too, so a long ride never shows the tail of the track being cut off.</summary>
        void Fade()
        {
            bool any = false;
            double x0 = double.MaxValue, x1 = double.MinValue, z0 = double.MaxValue, z1 = double.MinValue;
            float tail = cap * 0.1f;
            for (int q = 0; q < cap; q++)
            {
                float f = 0;
                if (life[q] > 0)
                {
                    float a = (time - born[q]) / life[q];
                    if (a >= 1) life[q] = 0;
                    else
                    {
                        f = a < 0.4f ? 1f : GameMath.SmoothStep((1f - a) / 0.6f);
                        int ahead = q - head;
                        if (ahead < 0) ahead += cap;
                        if (ahead < tail) f *= ahead / tail;
                        double x = ox + xyz[q * 12], z = oz + xyz[q * 12 + 2];
                        if (x < x0) x0 = x;
                        if (x > x1) x1 = x;
                        if (z < z0) z0 = z;
                        if (z > z1) z1 = z;
                        any = true;
                    }
                }
                byte s0 = (byte)(alpha0[q] * f), s1 = (byte)(alpha1[q] * f);
                int c = q * 16 + 3;
                rgba[c] = s0; rgba[c + 4] = s0; rgba[c + 8] = s1; rgba[c + 12] = s1;
            }
            if (any) { minX = x0 - 1; maxX = x1 + 1; minZ = z0 - 1; maxZ = z1 + 1; }
            if (mesh != null)
            {
                colors.VerticesCount = cap * 4;
                capi.Render.UpdateMesh(mesh, colors);
            }
        }

        bool Prepare()
        {
            if (textureFailed) return false;
            if (texture == null || texture.Disposed || texture.TextureId == 0)
            {
                using BitmapRef bmp = capi.Assets.TryGet(TextureLoc)?.ToBitmap(capi);
                if (bmp == null)
                {
                    textureFailed = true;
                    capi.Logger.Warning("[modernvehicles] {0} is missing, no tyre tracks.", TextureLoc);
                    return false;
                }
                texture = new LoadedTexture(capi);
                capi.Render.LoadTexture(bmp, ref texture, false, 2, true);    // nearest, repeat, mipmaps
            }
            if (mesh == null)
            {
                // UploadMesh, not AllocateEmptyMesh: with SSBOs on, that one makes a chunk-style mesh the standard shader cannot read
                var m = new MeshData(cap * 4, cap * 6, false, true, true, true);
                Array.Copy(xyz, m.xyz, xyz.Length);
                Array.Copy(uv, m.Uv, uv.Length);
                Array.Copy(rgba, m.Rgba, rgba.Length);
                int up = BlockFacing.UP.NormalPackedFlags;
                for (int i = 0; i < cap * 4; i++) m.Flags[i] = up;
                for (int q = 0; q < cap; q++)
                {
                    int i = q * 6, v = q * 4;
                    m.Indices[i] = v; m.Indices[i + 1] = v + 1; m.Indices[i + 2] = v + 2;
                    m.Indices[i + 3] = v; m.Indices[i + 4] = v + 2; m.Indices[i + 5] = v + 3;
                }
                m.VerticesCount = cap * 4;
                m.IndicesCount = cap * 6;
                m.XyzStatic = m.UvStatic = m.RgbaStatic = false;
                mesh = capi.Render.UploadMesh(m);
                dirtyAll = false;
                dirtyCount = 0;
            }
            return true;
        }

        void Upload()
        {
            if (!dirtyAll && dirtyCount == 0) return;
            int a = cap, b = -1;
            if (!dirtyAll)
            {
                for (int i = 0; i < dirtyCount; i++)
                {
                    if (dirty[i] < a) a = dirty[i];
                    if (dirty[i] > b) b = dirty[i];
                }
            }
            // the quads in work lie next to each other in the ring, except when it wraps: then write everything once
            if (dirtyAll || b - a > 4 * MaxDirty) { a = 0; b = cap - 1; }
            int n = b - a + 1;
            Array.Copy(xyz, a * 12, upload.xyz, 0, n * 12);
            Array.Copy(uv, a * 8, upload.Uv, 0, n * 8);
            Array.Copy(rgba, a * 16, upload.Rgba, 0, n * 16);
            upload.VerticesCount = n * 4;
            upload.XyzOffset = a * 12 * 4;        // bytes
            upload.UvOffset = a * 8 * 4;
            upload.RgbaOffset = a * 16;
            capi.Render.UpdateMesh(mesh, upload);
            dirtyAll = false;
            dirtyCount = 0;
        }

        void Draw(Vec3d cam)
        {
            IRenderAPI rpi = capi.Render;
            rpi.GlDisableCullFace();
            rpi.GLEnableDepthTest();
            rpi.GLDepthMask(false);
            rpi.GlToggleBlend(true);
            IStandardShaderProgram prog = rpi.PreparedStandardShader((int)lightX, (int)lightY, (int)lightZ);
            try
            {
                prog.Tex2D = texture.TextureId;
                prog.NormalShaded = 0;                      // top faces are fully lit on the terrain as well
                prog.AlphaTest = 0.01f;
                prog.ExtraZOffset = ZOffset;
                prog.SsaoAttn = 0f;
                prog.ViewMatrix = rpi.CameraMatrixOriginf;
                prog.ModelMatrix = modelMat.Identity().Translate((float)(ox - cam.X), (float)(oy - cam.Y), (float)(oz - cam.Z)).Values;
                rpi.RenderMesh(mesh);
                prog.ExtraZOffset = 0f;
            }
            finally
            {
                prog.Stop();
                rpi.GLDepthMask(true);
                rpi.GlToggleBlend(false);
                rpi.GlEnableCullFace();
            }
        }

        public void Dispose()
        {
            if (disposed) return;
            disposed = true;
            capi.Event.UnregisterRenderer(this, EnumRenderStage.Opaque);
            mesh?.Dispose();
            mesh = null;
            if (--textureUsers <= 0)
            {
                textureUsers = 0;
                texture?.Dispose();
                texture = null;
                textureFailed = false;
            }
        }
    }
}
