using System;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// What a bulldozer's work sounds and looks like: the tracks' clatter, dirt rolling before the blade, the pump of the rams
    /// (loops made by tools/gen_dozer_sounds.py), clods tumbling down the heap and the dust over it. For the own
    /// one and for everybody else's: it reads only <see cref="DozerClient"/> and the pose.
    /// </summary>
    public sealed class DozerEffects : IDisposable
    {
        sealed class Loop
        {
            public string File; public ILoadedSound Sound; public float Volume, Silent; public bool Failed;
        }

        readonly ICoreClientAPI capi;
        readonly DozerClient work;
        readonly Loop track = new Loop { File = "track" }, earth = new Loop { File = "earth" }, ram = new Loop { File = "ram" };
        readonly FxEmitter clods = new FxEmitter(EnumParticleModel.Cube) { Gravity = 14f, Bounciness = 0.15f, FadeOut = false, DieInLiquid = true, SizeMin = 0.8f, SizeMax = 2.6f, Life = 0.7f, LifeAdd = 0.9f, SpreadH = 0.5f, SpreadV = 0.4f };
        readonly FxEmitter dust = new FxEmitter(EnumParticleModel.Quad) { Gravity = 0.15f, SizeMin = 0.8f, SizeMax = 1.7f, Wind = 1.6f, VelocityEvolve = FxEmitter.Drag(4f), Life = 1.1f, LifeAdd = 1.4f, Grow = 3.2f, Alpha = 60, SpreadH = 0.4f, SpreadV = 0.25f };
        readonly int[] palette = new int[6];
        int paletteOf = -1;
        float clodAcc, dustAcc, ripAcc, armBefore = float.NaN, ripBefore, moving;

        public DozerEffects(ICoreClientAPI capi, DozerClient work) { this.capi = capi; this.work = work; }

        static float Clamp01(float v) => v < 0 ? 0 : v > 1 ? 1 : v;

        // ------------------------------------------------------------------ sound

        /// <summary>Every frame, also while the machine is not drawn. trackSpeed: of the faster track, blocks/s.</summary>
        public void Sound(BikePose pose, float dt, float trackSpeed, float volume)
        {
            if (!(dt > 0)) return;
            float v = Math.Abs(trackSpeed), pushes = Clamp01(Math.Abs(pose.Speed) / 1.2f);
            Play(track, pose, dt, pose.Airborne ? 0 : Clamp01(v / 2.5f) * (0.55f + 0.09f * Math.Min(v, 8)), 0.55f + 0.115f * Math.Min(v, 8), volume);
            Play(earth, pose, dt, pushes * Clamp01(1.3f * work.Load + 2.5f * work.Cutting), 0.8f + 0.08f * Math.Min(Math.Abs(pose.Speed), 5), volume);

            float arm = float.IsNaN(armBefore) ? 0 : (Math.Abs(work.Arm - armBefore) + 0.6f * Math.Abs(work.Rip - ripBefore)) / dt;
            armBefore = work.Arm; ripBefore = work.Rip;
            moving += (Clamp01((arm - 0.15f) / 0.6f) - moving) * (1 - (float)Math.Exp(-dt * 9));
            Play(ram, pose, dt, 0.7f * moving, 0.95f + 0.12f * moving - 0.1f * work.Load, volume);
        }

        void Play(Loop l, BikePose pose, float dt, float want, float pitch, float master)
        {
            l.Volume += (want - l.Volume) * (1 - (float)Math.Exp(-dt * 8));
            float vol = Math.Min(1f, 1.4f * l.Volume * master);
            if (vol < 0.004f)
            {
                l.Silent += dt;
                if (l.Sound == null) return;
                l.Sound.SetVolume(0);
                if (l.Silent > 0.5f && l.Sound.IsPlaying) l.Sound.Stop();
                if (l.Silent > 6) { l.Sound.Dispose(); l.Sound = null; }   // a stopped sound still counts against the game's 250
                return;
            }
            l.Silent = 0;
            if (l.Sound == null)
            {
                if (l.Failed) return;
                l.Sound = capi.World.LoadSound(new SoundParams
                {
                    Location = new AssetLocation("modernvehicles:sounds/dozer/" + l.File + ".ogg"), ShouldLoop = true, DisposeOnFinish = false,
                    Position = new Vec3f((float)pose.X, (float)pose.BaseY + 0.5f, (float)pose.Z), Range = 60, ReferenceDistance = 4, Volume = 0, SoundType = EnumSoundType.Entity,
                });
                if (l.Sound == null) { l.Failed = true; return; }
            }
            l.Sound.SetPosition((float)pose.X, (float)pose.BaseY + 0.5f, (float)pose.Z);
            l.Sound.SetPitch(pitch);
            l.Sound.SetVolume(vol);
            if (!l.Sound.IsPlaying) l.Sound.Start();
        }

        // ------------------------------------------------------------------ particles

        void Colours(int material, Vec3d at)
        {
            if (material == paletteOf) return;
            Block b = EarthBlocks.For(capi.World).Material(material)?.Full;
            if (b == null) return;
            var pos = new BlockPos((int)at.X, (int)at.Y, (int)at.Z, 0);
            // the side shows the bare soil where the top is grass
            for (int i = 0; i < palette.Length; i++) palette[i] = b.GetRandomColor(capi, pos, BlockFacing.NORTH);
            paletteOf = material;
        }

        public void Particles(BikePose pose, float dt, DirtBikeConfig cfg, double dimY)
        {
            if (!cfg.Particles || capi.World.Player?.Entity == null) return;
            Vec3d cam = capi.World.Player.Entity.CameraPos;
            double dx = pose.X - cam.X, dz = pose.Z - cam.Z, dist = Math.Sqrt(dx * dx + dz * dz);
            if (dist > 60) return;
            float q = (cfg.EffectsLevel <= 0 ? 0.4f : cfg.EffectsLevel == 1 ? 1f : 1.6f) * (dist < 20 ? 1f : 20f / (float)dist);
            float speed = pose.Speed;
            double fx = Math.Sin(pose.Yaw), fz = Math.Cos(pose.Yaw), lx = fz, lz = -fx;
            float[] view = capi.Render.CameraMatrixOriginf;
            if (view != null) { dust.CamRightX = view[0]; dust.CamRightZ = view[8]; }

            float busy = speed > 0.2f ? Clamp01(speed / 1.5f) * Clamp01(work.Load * 1.4f + work.Cutting * 2) : 0;
            if (busy > 0.03f && work.FaceMaterial != 0)
            {
                double ahead = work.Spec.BladeAhead + 0.35, top = pose.BaseY + dimY + work.Arm + 0.4 + 1.3 * Clamp01(work.Load * 1.6f);
                var at = new Vec3d(pose.X + fx * ahead, top, pose.Z + fz * ahead);
                Colours(work.FaceMaterial, at);
                EarthMaterial m = EarthBlocks.For(capi.World).Material(work.FaceMaterial);
                Line(clods, at, lx, lz, 1.7);
                clods.JitterH = 0.35f; clods.JitterV = 0.15f;
                clods.Palette = dust.Palette = palette;
                // over the crest and down the front of the heap
                clods.Throw((float)fx * (speed + 0.9f), 0.7f, (float)fz * (speed + 0.9f));
                clods.SpeedMin = 0.8f; clods.SpeedMax = 1.3f;
                clods.Emit(capi, Take(ref clodAcc, 34 * busy * q, dt));
                Line(dust, at, lx, lz, 2.0);
                dust.JitterH = 0.5f; dust.JitterV = 0.3f;
                dust.Throw((float)fx * speed * 0.6f, 0.35f, (float)fz * speed * 0.6f);
                dust.Emit(capi, Take(ref dustAcc, 7 * busy * q * (m?.Dust ?? 1), dt));
            }
            if (work.Ripping)
            {
                var at = new Vec3d(pose.X - fx * work.Spec.RipperBehind, pose.BaseY + dimY + 0.05, pose.Z - fz * work.Spec.RipperBehind);
                if (work.FaceMaterial != 0) Colours(work.FaceMaterial, at);
                if (paletteOf < 0) for (int i = 0; i < palette.Length; i++) palette[i] = 0x77726B + 0x080808 * i;
                Line(clods, at, lx, lz, 0.6);
                clods.JitterH = 0.2f; clods.JitterV = 0.1f; clods.Palette = palette;
                clods.Throw((float)-fx * 0.8f, 2.4f, (float)-fz * 0.8f);
                clods.SpeedMin = 0.5f; clods.SpeedMax = 1.3f;
                clods.Emit(capi, Take(ref ripAcc, 30 * q, dt));
            }
        }

        static void Line(FxEmitter e, Vec3d at, double lx, double lz, double half)
        {
            e.Ax = at.X - lx * half; e.Ay = e.By = at.Y; e.Az = at.Z - lz * half;
            e.Bx = at.X + lx * half; e.Bz = at.Z + lz * half;
        }

        static int Take(ref float acc, float rate, float dt)
        {
            acc += rate * dt;
            int n = (int)acc;
            acc -= n;
            return Math.Min(n, 12);
        }

        public void Dispose()
        {
            foreach (Loop l in new[] { track, earth, ram }) { l.Sound?.Stop(); l.Sound?.Dispose(); l.Sound = null; }
        }
    }
}
