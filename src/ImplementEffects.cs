using System;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// What an implement at work sounds and looks like (loops made by tools/gen_field_sounds.py, clods, chaff, fertiliser, water). For everybody near
    /// it: it reads only what the server sends along with the implement and the drawn pose.
    /// </summary>
    public sealed class ImplementEffects : IDisposable
    {
        sealed class Loop { public string File; public ILoadedSound Sound; public float Volume, Silent; public bool Failed; }

        readonly ICoreClientAPI capi;
        readonly EntityTrailer trailer;
        readonly ImplementSpec spec;
        readonly Loop ground, shaft, ram = new Loop { File = "dozer/ram" };
        readonly FxEmitter bits = new FxEmitter(EnumParticleModel.Cube) { Gravity = 13f, Bounciness = 0.1f, FadeOut = false, DieInLiquid = true, SizeMin = 0.4f, SizeMax = 1.4f, Life = 0.5f, LifeAdd = 0.6f, SpreadH = 0.6f, SpreadV = 0.5f };
        readonly FxEmitter dust = new FxEmitter(EnumParticleModel.Quad) { Gravity = 0.1f, SizeMin = 0.6f, SizeMax = 1.4f, Wind = 1.6f, VelocityEvolve = FxEmitter.Drag(4f), Life = 0.9f, LifeAdd = 1.0f, Grow = 2.6f, Alpha = 45, SpreadH = 0.4f, SpreadV = 0.25f };
        static readonly int[] Straw = { unchecked((int)0xFFD8C070), unchecked((int)0xFFC9AE5B), unchecked((int)0xFFE3D08C), unchecked((int)0xFFB79E50) };
        static readonly int[] Grass = { unchecked((int)0xFF6F9A45), unchecked((int)0xFF82A850), unchecked((int)0xFF5E8A3C), unchecked((int)0xFF9AAF5C) };
        static readonly int[] Grains = { unchecked((int)0xFFE6E0CF), unchecked((int)0xFFCFC3A6), unchecked((int)0xFFB9A27C) };
        static readonly int[] Drops = { unchecked((int)0xFFA9CBE0), unchecked((int)0xFFC4DFEE), unchecked((int)0xFF93BBD6) };
        readonly int[] soil = new int[5];
        long soilUntil;
        float bitAcc, dustAcc, lowered = float.NaN, moving;

        public ImplementEffects(ICoreClientAPI capi, EntityTrailer trailer)
        {
            this.capi = capi; this.trailer = trailer; spec = trailer.Profile.Implement;
            ground = new Loop { File = spec.Kind == ImplementKind.Plough ? "field/plough" : spec.Kind == ImplementKind.Seeder ? "field/discs" : null };
            shaft = new Loop { File = spec.Kind switch { ImplementKind.Harvester => "field/thresh", ImplementKind.Mower => "field/mower", ImplementKind.Spreader => "field/spinner", ImplementKind.Sprayer => "field/spray", _ => null } };
        }

        static float Clamp01(float v) => v < 0 ? 0 : v > 1 ? 1 : v;
        static bool Driven(EntityTrailer t) => t.LoweredNow && t.Tow?.EngineRuns == true;
        WorkState State => (WorkState)trailer.WatchedAttributes.GetInt(FieldWorker.StateKey);
        /// <summary>It throws or sprays something: only while there is something left and it is rolling.</summary>
        bool Spreads(BikePose pose) => pose.Speed > 0.2f && State == WorkState.Working;

        /// <summary>How fast its drawn reel, discs or knives turn, radians per second.</summary>
        internal static float ReelSpeed(EntityTrailer t)
        {
            float v = Math.Max(0, t.Pose.Speed);
            return t.Profile.Implement.Kind switch
            {
                ImplementKind.Seeder => t.LoweredNow ? v / 0.2f : 0,
                ImplementKind.Harvester => Driven(t) ? 2.5f + 0.8f * v : 0,
                ImplementKind.Mower => Driven(t) ? 13f : 0,
                ImplementKind.Spreader => Driven(t) ? 15f : 0,
                _ => 0,
            };
        }

        // ------------------------------------------------------------------ sound

        /// <summary>Every client tick, also while it is not drawn.</summary>
        public void Sound(BikePose pose, float dt, float volume)
        {
            if (!(dt > 0) || capi.IsGamePaused) return;
            float v = Math.Abs(pose.Speed), down = trailer.LoweredNow ? 1 : 0;
            bool driven = Driven(trailer), working = State == WorkState.Working;
            lowered = float.IsNaN(lowered) ? down : GameMath.Clamp(lowered + Math.Sign(down - lowered) * Math.Min(dt, Math.Abs(down - lowered)), 0, 1);
            moving += ((lowered != down ? 1 : 0) - moving) * (1 - (float)Math.Exp(-dt * 9));
            Play(ram, pose, dt, 0.45f * moving, 1.1f, volume);
            Play(ground, pose, dt, down * Clamp01(v / 1.5f) * (working || spec.Kind == ImplementKind.Seeder ? 1f : 0.45f), 0.8f + 0.06f * Math.Min(v, 5), volume);
            float want = !driven ? 0 : spec.Kind == ImplementKind.Sprayer ? (Spreads(pose) ? 0.8f : 0) : working ? 1f : 0.62f;
            Play(shaft, pose, dt, want, spec.Kind == ImplementKind.Sprayer ? 1 : working ? 0.97f : 1f, volume);
        }

        void Play(Loop l, BikePose pose, float dt, float want, float pitch, float master)
        {
            if (l.File == null) return;
            l.Volume += (want - l.Volume) * (1 - (float)Math.Exp(-dt * 6));
            float vol = Math.Min(1f, l.Volume * master);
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
            pose.BodyPoint(0, 0.6f, spec.Side, out double x, out double y, out double z);
            if (l.Sound == null)
            {
                if (l.Failed) return;
                l.Sound = capi.World.LoadSound(new SoundParams
                {
                    Location = new AssetLocation("modernvehicles:sounds/" + l.File + ".ogg"), ShouldLoop = true, DisposeOnFinish = false,
                    Position = new Vec3f((float)x, (float)y, (float)z), Range = 48, ReferenceDistance = 3, Volume = 0, SoundType = EnumSoundType.Entity,
                });
                if (l.Sound == null) { l.Failed = true; return; }
            }
            l.Sound.SetPosition((float)x, (float)y, (float)z);
            l.Sound.SetPitch(pitch);
            l.Sound.SetVolume(vol);
            if (!l.Sound.IsPlaying) l.Sound.Start();
        }

        // ------------------------------------------------------------------ particles

        void Soil(double x, double y, double z)
        {
            long now = capi.ElapsedMilliseconds;
            if (now < soilUntil) return;
            soilUntil = now + 700;
            var pos = new BlockPos((int)Math.Floor(x), (int)Math.Floor(y - 0.4), (int)Math.Floor(z), trailer.Pos.Dimension);
            Block b = capi.World.BlockAccessor.GetBlock(pos);
            // the side shows the bare soil where the top is grass
            for (int i = 0; i < soil.Length; i++) soil[i] = b.Id == 0 ? 0x5A4632 : b.GetRandomColor(capi, pos, BlockFacing.NORTH);
        }

        public void Particles(BikePose pose, float dt, DirtBikeConfig cfg, double dimY)
        {
            if (!cfg.Particles || !trailer.LoweredNow || pose.Speed < 0.2f || capi.World.Player?.Entity == null) return;
            bool working = State == WorkState.Working;
            if (!working && spec.Kind != ImplementKind.Plough) return;
            Vec3d cam = capi.World.Player.Entity.CameraPos;
            double dx = pose.X - cam.X, dz = pose.Z - cam.Z, dist = Math.Sqrt(dx * dx + dz * dz);
            if (dist > 60) return;
            float q = (cfg.EffectsLevel <= 0 ? 0.4f : cfg.EffectsLevel == 1 ? 1f : 1.6f) * (dist < 20 ? 1f : 20f / (float)dist) * Clamp01(pose.Speed / 2f);
            double fx = Math.Sin(pose.Yaw), fz = Math.Cos(pose.Yaw), lx = fz, lz = -fx;
            float[] view = capi.Render.CameraMatrixOriginf;
            if (view != null) { dust.CamRightX = view[0]; dust.CamRightZ = view[8]; }

            double half = 0.5 * spec.Width - 0.1, up = 0.1, at = spec.At;
            float throwUp = 0.8f, back = 0.6f, rate = 30, dusty = 5;
            bits.Gravity = 13f; bits.SpreadH = 0.6f; bits.SpreadV = 0.5f; bits.SizeMin = 0.4f; bits.SizeMax = 1.4f;
            switch (spec.Kind)
            {
                case ImplementKind.Plough:
                    if (!working) { q *= 0.35f; }
                    throwUp = 1.6f; rate = 46; bits.SizeMax = 2.2f; dusty = 6;
                    break;
                case ImplementKind.Seeder: rate = 16; throwUp = 0.6f; dusty = 4; break;
                // chaff out of the back
                case ImplementKind.Harvester: at = -1.5; up = 1.0; half = 0.5; back = 2.4f; throwUp = 0.9f; rate = 60; bits.Gravity = 5f; bits.SizeMin = 0.3f; bits.SizeMax = 0.9f; dusty = 7; break;
                case ImplementKind.Mower: up = 0.25; back = 0.4f; throwUp = 1.2f; rate = 45; bits.Gravity = 7f; bits.SizeMin = 0.3f; bits.SizeMax = 0.9f; dusty = 1; break;
                case ImplementKind.Spreader: at = -1.0; up = 0.55; half = 0.4; back = 1.2f; throwUp = 0.8f; rate = 70; bits.SpreadH = 3.2f; bits.SizeMin = 0.25f; bits.SizeMax = 0.6f; dusty = 3; break;
                case ImplementKind.Sprayer: up = 0.62; back = 0.5f; throwUp = -1.5f; rate = 110; bits.SpreadH = 0.5f; bits.SizeMin = 0.25f; bits.SizeMax = 0.55f; dusty = 0; break;
            }
            double mx = pose.X + fx * at + lx * spec.Side, mz = pose.Z + fz * at + lz * spec.Side, y = pose.BaseY + dimY + up;
            if (spec.Kind == ImplementKind.Plough || spec.Kind == ImplementKind.Seeder || spec.Kind == ImplementKind.Harvester || dusty > 0) Soil(mx, pose.BaseY, mz);
            bits.Palette = spec.Kind switch { ImplementKind.Harvester => Straw, ImplementKind.Mower => Grass, ImplementKind.Spreader => Grains, ImplementKind.Sprayer => Drops, _ => soil };
            dust.Palette = spec.Kind == ImplementKind.Harvester ? Straw : spec.Kind == ImplementKind.Spreader ? Grains : soil;
            Line(bits, mx, y, mz, lx, lz, half);
            bits.JitterH = 0.12f; bits.JitterV = 0.05f; bits.SpeedMin = 0.6f; bits.SpeedMax = 1.3f;
            bits.Throw((float)-fx * back, throwUp, (float)-fz * back);
            bits.Emit(capi, Take(ref bitAcc, rate * q, dt));
            if (dusty <= 0) return;
            Line(dust, mx, y + 0.1, mz, lx, lz, half);
            dust.JitterH = 0.3f; dust.JitterV = 0.1f;
            dust.Throw((float)-fx * back * 0.5f, 0.3f, (float)-fz * back * 0.5f);
            dust.Emit(capi, Take(ref dustAcc, dusty * q, dt));
        }

        static void Line(FxEmitter e, double x, double y, double z, double lx, double lz, double half)
        {
            e.Ax = x - lx * half; e.Ay = e.By = y; e.Az = z - lz * half;
            e.Bx = x + lx * half; e.Bz = z + lz * half;
        }

        static int Take(ref float acc, float rate, float dt)
        {
            acc += rate * dt;
            int n = (int)acc;
            acc -= n;
            return Math.Min(n, 14);
        }

        public void Dispose()
        {
            foreach (Loop l in new[] { ground, shaft, ram }) { l.Sound?.Stop(); l.Sound?.Dispose(); l.Sound = null; }
        }
    }
}
