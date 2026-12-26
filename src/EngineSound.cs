using System;
using DirtBike.Sim;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// Plays one vehicle's engine (0.303): the start / stop one-shots, a stack of fixed-rpm loops mixed by
    /// <see cref="EngineAudio"/> (gearbox, on-load against overrun, rev limiter), gear-change clunks and overrun pops,
    /// and a Doppler shift for vehicles going past the listener. One instance per occupied vehicle, client side.
    ///
    /// A loop that has been silent for a while is stopped (not unloaded) so idle layers cost no voices.
    /// </summary>
    public sealed class EngineSound : IDisposable
    {
        const float SpeedOfSound = 343f;  // blocks are metres
        const float MasterGain = 1.5f;    // the layers are mastered with headroom; EngineVolume 0.55 is the old level
        const float DisposeAfter = 4f;    // seconds of silence after which a layer's sound is let go
        const int LoopRange = 48;          // the loops' range (Load)
        const double OutOfEarshot = LoopRange + 8;   // beyond this the loops are let go; the model runs on

        /// <summary>Moments of the engine that also show (VehicleEffects): the pops of a closed throttle, gear changes.</summary>
        public enum EngineCue { Shift, Pop }

        /// <summary>Raised together with the sound: entity id (as given to the constructor), cue, loudness 0..1.</summary>
        public static event Action<int, EngineCue, float> Cue;

        readonly int id;
        readonly ICoreClientAPI capi;
        readonly EngineSpec spec;
        readonly EngineAudio model;
        readonly ILoadedSound[] layers;
        readonly bool[] failed;
        readonly float[] silentFor;
        float sinceStart;
        double lastDist = double.NaN;
        float doppler = 1f;
        float lastSpeed = float.NaN, accel, estThrottle, missLeft, untilMiss, missing;
        readonly Random misses = new Random();

        public EngineSound(ICoreClientAPI capi, EngineSpec spec, int seed)
        {
            this.capi = capi;
            this.spec = spec;
            id = seed;
            model = new EngineAudio(spec, seed);
            layers = new ILoadedSound[spec.LayerCount];
            failed = new bool[spec.LayerCount];
            silentFor = new float[spec.LayerCount];
        }

        AssetLocation Loc(string name) => new AssetLocation(spec.Sounds + name + ".ogg");

        void OneShot(string name, double x, double y, double z, float pitch, float range, float volume)
        {
            if (volume <= 0.001f) return;
            capi.World.PlaySoundAt(Loc(name), x, y, z, null, pitch, range, Math.Min(1f, volume));
        }

        /// <summary>The rider got on: the starter (or kick) and the catch; the loops fade in under its tail.</summary>
        public void Start(double x, double y, double z, float volume)
        {
            model.Reset();
            sinceStart = 0;
            lastDist = double.NaN;
            lastSpeed = float.NaN;
            OneShot(model.PickStart(), x, y, z, 1f, 40, volume * MasterGain);
        }

        /// <summary>The rider got off: the engine dies.</summary>
        public void Stop(double x, double y, double z, float volume)
        {
            OneShot("stop", x, y, z, 1f, 32, volume * MasterGain);
            StopLoops();
        }

        public struct Frame
        {
            public BikePose Pose;
            public float Dt, Volume, PitchScale, TopSpeed;
            /// <summary>Throttle not simulated here (someone else's bike): estimate it from the speed change.</summary>
            public bool EstimateThrottle;
            /// <summary>How hard a bulldozer's blade works, 0..1 (known for everybody's).</summary>
            public float WorkLoad;
            /// <summary>The listener rides this vehicle (no Doppler).</summary>
            public bool ListenerOnBoard;
            /// <summary>The engine misses and catches again (the vehicle holds back, see RoadAhead).</summary>
            public bool Sputter;
            public Vec3d Listener;
        }

        public void Update(in Frame f)
        {
            BikePose pose = f.Pose;
            float dt = f.Dt;
            if (!(dt > 0)) return;
            sinceStart += dt;

            float throttle = pose.Throttle;
            if (f.EstimateThrottle)
            {
                // a remote rider: on the gas while the bike gains speed or holds a good speed, off when it slows
                if (!float.IsNaN(lastSpeed)) accel += ((pose.Speed - lastSpeed) / dt - accel) * (1f - (float)Math.Exp(-dt * 6f));
                lastSpeed = pose.Speed;
                if (!pose.Airborne)
                {
                    float a = Math.Abs(pose.Speed) > 0.5f ? accel * Math.Sign(pose.Speed) : 0f;
                    estThrottle = a > 1.2f || (Math.Abs(pose.Speed) > 3f && a > -2.5f) ? 1f : 0f;
                }
                throttle = f.WorkLoad > 0.05f ? 1f : estThrottle;
            }
            else if (pose.Speed < -0.3f && !pose.Airborne) throttle = Math.Max(throttle, 0.6f); // reversing under power

            // sputtering: it drops out for a tenth of a second now and then
            if (missLeft > 0) missLeft -= dt;
            else if (!f.Sputter) untilMiss = 0;
            else if ((untilMiss -= dt) <= 0) { missLeft = 0.07f + 0.1f * (float)misses.NextDouble(); untilMiss = 0.1f + 0.35f * (float)misses.NextDouble(); }
            missing += ((missLeft > 0 ? 1f : 0f) - missing) * (1f - (float)Math.Exp(-dt * 45f));
            if (missLeft > 0) throttle = 0f;

            var inp = new EngineInput
            {
                Speed = pose.Speed, Throttle = throttle, RearSlip = f.EstimateThrottle ? 0 : pose.RearSlip,
                EngineLoad = Math.Max(pose.EngineLoad, f.WorkLoad), Airborne = pose.Airborne, Boosting = pose.Boosting && !f.EstimateThrottle,
                Skimming = pose.Skimming, TopSpeed = f.TopSpeed,
            };
            model.Update(dt, inp);

            // Doppler for a vehicle passing the listener (range rate, smoothed against position jitter)
            float dopTarget = 1f;
            if (!f.ListenerOnBoard && f.Listener != null)
            {
                double dx = pose.X - f.Listener.X, dy = pose.BaseY - f.Listener.Y, dz = pose.Z - f.Listener.Z;
                double dist = Math.Sqrt(dx * dx + dy * dy + dz * dz);
                if (!double.IsNaN(lastDist))
                {
                    float vr = (float)((dist - lastDist) / dt);
                    dopTarget = GameMath.Clamp(SpeedOfSound / (SpeedOfSound + GameMath.Clamp(vr, -80f, 80f)), 0.8f, 1.25f);
                }
                lastDist = dist;
                // nobody hears it: let go of the loops (they count against the game's 250 sounds); Load brings them back
                if (dist > OutOfEarshot)
                {
                    StopLoops();
                    doppler = 1f;
                    return;
                }
            }
            else lastDist = double.NaN;
            doppler += (dopTarget - doppler) * (1f - (float)Math.Exp(-dt * 5f));

            float master = f.Volume * MasterGain * spec.StartFade(sinceStart) * (1f - 0.7f * missing);
            float sx = (float)pose.X, sy = (float)pose.BaseY + 0.5f, sz = (float)pose.Z;
            for (int i = 0; i < layers.Length; i++)
            {
                float vol = master * model.Weight[i];
                if (vol < 0.002f)
                {
                    silentFor[i] += dt;
                    if (layers[i] != null && layers[i].IsPlaying)
                    {
                        layers[i].SetVolume(0f);
                        if (silentFor[i] > 0.4f) layers[i].Stop();
                    }
                    // A stopped sound still counts against the game's 250 active sounds until it is disposed (past that
                    // the game skips every one-shot). Let go of a layer that stayed silent; reloading it is cheap, the
                    // audio data stays cached.
                    if (silentFor[i] > DisposeAfter && layers[i] != null)
                    {
                        layers[i].Stop();
                        layers[i].Dispose();
                        layers[i] = null;
                    }
                    continue;
                }
                silentFor[i] = 0;
                ILoadedSound s = layers[i] ?? Load(i, sx, sy, sz);
                if (s == null) continue;
                s.SetPosition(sx, sy, sz);
                s.SetPitch(GameMath.Clamp(model.Pitch[i] * doppler * f.PitchScale * (1f - 0.08f * missing), 0.3f, 2.5f));
                s.SetVolume(Math.Min(1f, vol));
                if (!s.IsPlaying)
                {
                    s.Start();
                    if (i != layers.Length - 1) AlignPhase(i);   // the limiter loop bounces: it has no fixed cycle count
                }
            }

            if (model.ShiftedBy != 0)
            {
                OneShot("shift", pose.X, pose.BaseY, pose.Z, 0.95f + 0.1f * (float)capi.World.Rand.NextDouble(), 20,
                        f.Volume * MasterGain * (model.ShiftedBy > 0 ? 0.35f : 0.22f));   // a muted thunk under the engine: the revs falling carry the shift
                Cue?.Invoke(id, EngineCue.Shift, 1f);
            }
            if (model.PopVariant >= 0)
            {
                OneShot("pop" + (model.PopVariant + 1), pose.X, pose.BaseY, pose.Z, model.PopPitch * doppler, 48,
                        f.Volume * MasterGain * model.PopVolume);
                Cue?.Invoke(id, EngineCue.Pop, model.PopVolume);
            }
            if (model.BlowOffVolume > 0)
                OneShot("blowoff", pose.X, pose.BaseY, pose.Z, (0.94f + 0.12f * (float)capi.World.Rand.NextDouble()) * doppler, 24,
                        f.Volume * MasterGain * model.BlowOffVolume);
        }

        /// <summary>Engine cycles in loop i (every loop is a whole number of cycles at its rpm, starting at the same crank angle).</summary>
        double Cycles(int i, ILoadedSound s)
        {
            double c = Math.Round(s.SoundLengthSeconds * spec.SoundRpm(spec.LayerRpm(i)) / 60.0 / (spec.Stroke / 2));
            return c >= 1 ? c : 1;
        }

        /// <summary>
        /// Starts a (re)started loop at the crank phase of the loops already playing, so the layers stay in step
        /// (crossfading two loops out of phase would comb-filter the combustion pulses). They then stay locked: each is
        /// pitched by rpm / its own rpm, so every loop turns through its cycles at the engine's rate.
        /// </summary>
        void AlignPhase(int i)
        {
            ILoadedSound s = layers[i];
            try
            {
                double phase = model.Phase;
                for (int j = 0; j < layers.Length; j++)
                {
                    ILoadedSound o = layers[j];
                    if (j == i || j == layers.Length - 1 || o == null || !o.IsPlaying || !(o.SoundLengthSeconds > 0)) continue;
                    phase = o.PlaybackPosition / o.SoundLengthSeconds * Cycles(j, o);
                    break;
                }
                double cyc = Cycles(i, s);
                double whole = Math.Floor(model.Phase) % cyc;
                double frac = phase - Math.Floor(phase);
                s.PlaybackPosition = (float)((whole + frac) / cyc * s.SoundLengthSeconds);
            }
            catch (Exception) { /* a sound that cannot seek keeps playing from its start */ }
        }

        ILoadedSound Load(int i, float x, float y, float z)
        {
            if (failed[i]) return null;
            ILoadedSound s = capi.World.LoadSound(new SoundParams
            {
                Location = Loc(spec.LayerName(i)),
                ShouldLoop = true,
                DisposeOnFinish = false,
                Position = new Vec3f(x, y, z),
                Range = LoopRange,
                ReferenceDistance = 4,
                Volume = 0f,
                SoundType = EnumSoundType.Entity,
            });
            if (s == null)
            {
                failed[i] = true;
                capi.Logger.Warning("[modernvehicles] engine sound layer {0} not found", Loc(spec.LayerName(i)));
                return null;
            }
            layers[i] = s;
            return s;
        }

        /// <summary>Keeps the playing loops at the vehicle while it is not rendered.</summary>
        public void SetPosition(double x, double y, double z)
        {
            foreach (ILoadedSound s in layers) s?.SetPosition((float)x, (float)y + 0.5f, (float)z);
        }

        void StopLoops()
        {
            for (int i = 0; i < layers.Length; i++)
            {
                ILoadedSound s = layers[i];
                if (s == null) continue;
                s.Stop();
                s.Dispose();
                layers[i] = null;
            }
        }

        public void Dispose() => StopLoops();
    }
}
