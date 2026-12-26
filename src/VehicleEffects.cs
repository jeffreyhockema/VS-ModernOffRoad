using System;
using DirtBike.Sim;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// Wheel, water and engine effects of one vehicle (client only): dust trails, roost, snow powder, spray, tyre smoke,
    /// sparks, exhaust, drips and steam after a ford, and the tyre tracks (<see cref="TyreTracks"/>).
    ///
    /// Every wheel looks at the block it stands on, so a vehicle with two wheels on a path and two in the grass shows both.
    /// The inputs a remote vehicle does not have (wheelspin, braking) are estimated from its motion.
    ///
    /// Amounts are rates (particles per second) collected in accumulators, so they do not depend on the frame rate. All
    /// rates are scaled by the effects level, the game's particle level and the distance to the camera, and all vehicles
    /// together draw from one budget (<see cref="Budget"/>); the engine itself only stops spawning once its pools (8000
    /// quads, 4000 cubes) are full to the particle level. Nothing is allocated per frame; block colours are cached per
    /// block type and region.
    /// </summary>
    public sealed class VehicleEffects : IDisposable
    {
        // ================================================================== state

        sealed class Wheel
        {
            public int Index;                    // EntityDirtBike.WheelContact index
            public bool Rear, Seen, Down, Ski;
            public float Half;                   // half width of its track
            public int Side;                     // +1 left, -1 right, 0 centre
            public double X, Y, Z, PX, PY, PZ;   // contact now / last frame (y without the dimension offset)
            public float VX, VZ;                 // world velocity
            public Look Look;                    // ground under the wheel, null = none
            public double Top;                   // its surface
            public bool Water;
            public double WaterY;
            public float Slide, Skid;            // sideways speed; 0..1 how much the tyre scrubs
            public float MudCarry, WetCarry;     // what the tyre drags along onto hard ground
            // accumulators
            public float Dust, Clods, Grit, Powder, Bits, Smoke, Spray, Mist, Tail, TailMist, Wake;
            // tyre track
            public bool Tracking;
            public double TX, TY, TZ, TrackY, EdgeX, EdgeZ;
        }

        /// <summary>Colours and behaviour of one ground block type in one region (tints change with the climate).</summary>
        sealed class Look
        {
            public int BlockId, RX, RZ;
            public SurfaceKind Kind;
            public bool Grassy, Sparks;
            public int[] Dust, Earth, Mud, Bits;
            public int Average;
            public long Used;
        }

        struct Hit
        {
            public Block Block;
            public int X, Y, Z;
            public double Top;
        }

        readonly ICoreClientAPI capi;
        readonly IGroundVehicle bike;
        readonly BlockPos tmpPos = new BlockPos(0, 0, 0, 0);
        readonly Random rnd = new Random();
        readonly Look[] looks = new Look[12];
        long lookClock;

        Wheel[] wheels;
        TyreTracks tracks;
        float camDist;
        VehicleRig contactsOf;
        bool four, crawler;                      // stands on its own (no bike); driven by a track
        float tyreHalf = 0.085f;                 // half width of the wheel that is being worked on

        float q;                                 // quantity factor of this frame
        bool local;
        double dimY;
        float fx, fz, lx, lz;                    // heading and left (xz)
        float slip, throttle, abs;
        float accel, lastAbs;
        bool hasLastAbs;
        float levelTimer, particleLevel = 1f;
        float weatherTimer, wet, temperature = 10f;
        bool weatherKnown, raining;
        float soak, dripAcc, steamAcc, exhaustAcc, startBurst, press, backfire;
        bool occupied, riderKnown;

        // particle budget shared by all vehicles
        static float tokens = 600;
        static long tokensAt;

        // ================================================================== particle kinds (0xRRGGBB)

        static readonly int[] White = { 0xF2F6F8, 0xE6EEF2, 0xD8E4EC, 0xFFFFFF };
        static readonly int[] WaterDrops = { 0xC9DCE6, 0xDCE9F0, 0xB4CDDB, 0xEFF6FA };
        static readonly int[] SmokeGrey = { 0xC4C4C6, 0xB2B2B5, 0xD2D2D2 };
        static readonly int[] ExhaustGrey = { 0x7C7B7A, 0x8A8988, 0x6E6D6C };
        static readonly int[] ExhaustOil = { 0x3A3835, 0x524F4B, 0x6A6762, 0x474440 };
        static readonly int[] ExhaustDark = { 0x2E2C2A, 0x3A3836, 0x242322 };
        static readonly int[] SparkOrange = { 0xFFC86A, 0xFFA63C, 0xFFE2A0 };
        static readonly int[] FlameOrange = { 0xFFB347, 0xFF8A2A, 0xFFD98A };

        readonly FxEmitter dust = new FxEmitter(EnumParticleModel.Quad) { Gravity = 0.15f, SizeMin = 0.7f, SizeMax = 1.5f, Wind = 1.6f, VelocityEvolve = FxEmitter.Drag(5f) };
        readonly FxEmitter powder = new FxEmitter(EnumParticleModel.Quad) { Gravity = 2.5f, SizeMin = 0.6f, SizeMax = 1.3f, Wind = 1.2f, VelocityEvolve = FxEmitter.Drag(4f) };
        readonly FxEmitter smoke = new FxEmitter(EnumParticleModel.Quad) { Gravity = -0.5f, SizeMin = 0.8f, SizeMax = 1.6f, Wind = 1.8f, VelocityEvolve = FxEmitter.Drag(4f) };
        readonly FxEmitter clods = new FxEmitter(EnumParticleModel.Cube) { Gravity = 15f, Bounciness = 0.25f, FadeOut = false, DieInLiquid = true };
        readonly FxEmitter bits = new FxEmitter(EnumParticleModel.Cube) { Gravity = 4f, Wind = 1f, SizeMin = 0.35f, SizeMax = 0.9f, FadeOut = false, VelocityEvolve = FxEmitter.Drag(2.5f) };
        readonly FxEmitter drops = new FxEmitter(EnumParticleModel.Cube) { Gravity = 13f, DieInLiquid = true };
        readonly FxEmitter mist = new FxEmitter(EnumParticleModel.Quad) { Gravity = 3.5f, SizeMin = 0.5f, SizeMax = 1.2f, Wind = 1f, VelocityEvolve = FxEmitter.Drag(2.5f) };
        readonly FxEmitter sparks = new FxEmitter(EnumParticleModel.Cube) { Gravity = 12f, SizeMin = 0.15f, SizeMax = 0.4f, Bounciness = 0.5f, VertexFlags = 200, LightEmission = int.MaxValue, DieInLiquid = true };
        readonly FxEmitter exhaust = new FxEmitter(EnumParticleModel.Quad) { Gravity = -0.35f, SizeMin = 0.3f, SizeMax = 0.6f, Wind = 1.5f, VelocityEvolve = FxEmitter.Drag(4f) };
        readonly FxEmitter flame = new FxEmitter(EnumParticleModel.Quad) { Life = 0.07f, LifeAdd = 0.05f, SizeMin = 0.35f, SizeMax = 0.8f, VertexFlags = 255, LightEmission = int.MaxValue, Collide = false };
        readonly FxEmitter[] quads;

        public VehicleEffects(ICoreClientAPI capi, IGroundVehicle bike)
        {
            this.capi = capi;
            this.bike = bike;
            quads = new[] { dust, powder, smoke, mist, exhaust, flame };
            EngineSound.Cue += OnEngineCue;
        }

        public void Dispose()
        {
            EngineSound.Cue -= OnEngineCue;
            tracks?.Dispose();
            tracks = null;
        }

        static float Clamp01(float v) => v < 0 ? 0 : v > 1 ? 1 : v;
        static float Exp1(float dt, float rate) => 1f - (float)Math.Exp(-dt * rate);
        float Rand() => (float)rnd.NextDouble();

        // ================================================================== per frame

        public void Update(BikePose pose, float dt, DirtBikeConfig cfg)
        {
            if (!(dt > 0) || capi.World.Player?.Entity == null) return;
            dt = Math.Min(dt, 0.25f);
            Frame(pose, dt, cfg);
            if (!RefreshWheels(dt)) return;
            UpdateInputs(pose, dt);

            // tracks (a few hundred kB and a mesh each) only for a vehicle that has moved within sight: not for every parked one
            if (cfg.TyreTracks && tracks == null && Math.Abs(pose.Speed) > 0.3f && camDist < TyreTracks.DrawDistance) tracks = new TyreTracks(capi, wheels.Length);
            else if (!cfg.TyreTracks && tracks != null) { tracks.Dispose(); tracks = null; }
            tracks?.SetLightPos(pose.X, pose.BaseY + dimY + 0.5, pose.Z);

            bool anyWater = false;
            if (q > 0 || tracks != null)
            {
                for (int i = 0; i < wheels.Length; i++)
                {
                    Wheel w = wheels[i];
                    tyreHalf = w.Half;
                    Probe(w, pose);
                    anyWater |= w.Water;
                    Scrub(w, pose);
                    if (w.Water) { w.MudCarry = 0; w.WetCarry = 1; }
                    if (q > 0) WheelParticles(w, pose, dt);
                    if (tracks != null) Track(w, i);
                }
            }
            press = Math.Max(0, press - dt * 3f);

            if (anyWater) soak = Math.Min(1f, soak + dt * 0.8f);
            else
            {
                if (q > 0 && soak > 0.03f) Drips(pose, dt);
                soak = Math.Max(0f, soak - dt / 5f);
            }
            if (q > 0) EngineParticles(pose, dt);
        }

        /// <summary>Quantity factor, heading, camera and weather of this frame.</summary>
        void Frame(BikePose pose, float dt, DirtBikeConfig cfg)
        {
            levelTimer -= dt;
            if (levelTimer <= 0)
            {
                levelTimer = 1f;
                particleLevel = Clamp01(capi.Settings.Int.Get("particleLevel", 100) / 100f);
            }
            local = bike.Simulated;
            dimY = bike.Body.Pos.InternalY - bike.Body.Pos.Y;

            Vec3d cam = capi.World.Player.Entity.CameraPos;
            double dx = pose.X - cam.X, dy = pose.BaseY + dimY - cam.Y, dz = pose.Z - cam.Z;
            float dist = (float)Math.Sqrt(dx * dx + dy * dy + dz * dz);
            camDist = dist;
            float far = local || dist < 20 ? 1f : dist > 100 ? 0f : 20f / dist;
            float level = cfg.EffectsLevel <= 0 ? 0.4f : cfg.EffectsLevel == 1 ? 1f : 1.7f;
            q = cfg.Particles ? level * particleLevel * far : 0f;

            fx = (float)Math.Sin(pose.Yaw); fz = (float)Math.Cos(pose.Yaw);
            lx = fz; lz = -fx;

            float[] view = capi.Render.CameraMatrixOriginf;
            if (view != null)
                foreach (FxEmitter e in quads) { e.CamRightX = view[0]; e.CamRightZ = view[8]; }

            UpdateWeather(pose, dt);
        }

        /// <summary>How wet the open ground is here, once a second.</summary>
        void UpdateWeather(BikePose pose, float dt)
        {
            weatherTimer -= dt;
            if (weatherTimer > 0) return;
            weatherTimer = 1f;
            IBlockAccessor ba = capi.World.BlockAccessor;
            tmpPos.SetDimension(bike.Body.Pos.Dimension);
            tmpPos.Set((int)Math.Floor(pose.X), (int)Math.Floor(pose.BaseY + 0.5), (int)Math.Floor(pose.Z));
            // NowValues: the weather system replaces Rainfall by the precipitation falling at this moment
            ClimateCondition c = ba.GetClimateAt(tmpPos, EnumGetClimateMode.NowValues);
            float rain = c?.Rainfall ?? 0f;
            temperature = c?.Temperature ?? 10f;
            bool open = ba.GetRainMapHeightAt(tmpPos.X, tmpPos.Z) <= pose.BaseY + 2.0;
            raining = open && temperature > 0 && rain > 0.04f;
            float target = open && temperature > 0 ? Math.Max(Clamp01(rain * 8f), WeatherSystemClient.CurrentEnvironmentWetness4h) : 0f;
            wet = weatherKnown ? wet + (target - wet) * 0.3f : target;
            weatherKnown = true;
        }

        void UpdateInputs(BikePose pose, float dt)
        {
            abs = Math.Abs(pose.Speed);
            float raw = hasLastAbs ? (abs - lastAbs) / dt : 0f;
            lastAbs = abs;
            hasLastAbs = true;
            if (Math.Abs(raw) > 90f) raw = 0f;   // a wall, a teleport or a hand-over, not the engine or the brakes
            accel += (raw - accel) * Exp1(dt, 8f);

            if (local)
            {
                slip = Clamp01(pose.RearSlip);
                throttle = Clamp01(pose.Throttle);
            }
            else
            {
                // someone else's vehicle: hard acceleration from low speed means the rear wheel digs
                bool drives = bike.Driven && !pose.Airborne;
                slip = drives ? Clamp01((accel - 5f) / 14f) * Clamp01(1.4f - abs / 22f) : 0f;
                throttle = drives && abs > 0.5f && accel > -2.5f ? 0.6f : 0f;
            }
        }

        // ================================================================== wheels

        /// <summary>Contact points and velocities. False until the vehicle's shape is loaded.</summary>
        bool RefreshWheels(float dt)
        {
            VehicleRig rig = bike.Rig;
            if (rig == null) return false;
            int n = rig.Contacts.Length;
            if (wheels == null || contactsOf != rig)
            {
                tracks?.Dispose();
                tracks = null;
                contactsOf = rig;
                wheels = new Wheel[n];
                for (int i = 0; i < n; i++)
                {
                    VehicleRig.Contact c = rig.Contacts[i];
                    wheels[i] = new Wheel { Index = c.Index, Rear = c.Index >= 2, Side = c.Side, Half = c.Half, Ski = c.Ski };
                }
                four = rig.WheelCount == 4;
                crawler = bike.Profile.CrawlerPitch > 0;
                tyreHalf = wheels[0].Half;
            }
            for (int i = 0; i < n; i++)
            {
                Wheel w = wheels[i];
                w.PX = w.X; w.PY = w.Y; w.PZ = w.Z;
                bike.WheelContact(w.Index, out w.X, out w.Y, out w.Z, out w.Down);
                double dx = w.X - w.PX, dy = w.Y - w.PY, dz = w.Z - w.PZ;
                if (!w.Seen || dx * dx + dy * dy + dz * dz > 64)
                {
                    // first frame, or the vehicle was not drawn for a while: no trail across the gap
                    w.Seen = true;
                    w.PX = w.X; w.PY = w.Y; w.PZ = w.Z;
                    w.VX = w.VZ = 0;
                    w.Tracking = false;
                    tracks?.End(i);
                }
                else if (dt > 0)
                {
                    float k = Exp1(dt, 20f);
                    w.VX += ((float)(dx / dt) - w.VX) * k;
                    w.VZ += ((float)(dz / dt) - w.VZ) * k;
                }
            }
            return true;
        }

        /// <summary>What the wheel stands on or in.</summary>
        void Probe(Wheel w, BikePose pose)
        {
            w.Look = null;
            w.Water = false;
            if (pose.Airborne && !w.Down && !pose.OnWater) return;
            w.Water = WaterSurface(w.X, w.Y, w.Z, out w.WaterY) && w.WaterY > w.Y - 0.15;
            if (Ground(w.X, w.Z, w.Y, out Hit h) && w.Y - h.Top < 0.6)
            {
                w.Look = LookOf(h);
                w.Top = h.Top;
            }
        }

        /// <summary>
        /// Topmost surface a tyre can stand on at or just under height y: the drawn one, i.e. the top of a snow layer (its
        /// collision box is lower, the thinnest has none).
        /// </summary>
        bool Ground(double x, double z, double y, out Hit hit)
        {
            hit = default;
            IBlockAccessor ba = capi.World.BlockAccessor;
            tmpPos.SetDimension(bike.Body.Pos.Dimension);
            int bx = (int)Math.Floor(x), bz = (int)Math.Floor(z);
            float px = (float)(x - bx), pz = (float)(z - bz);
            int top = (int)Math.Floor(y + 0.6), bottom = (int)Math.Floor(y - 1.2);
            for (int by = top; by >= bottom; by--)
            {
                tmpPos.Set(bx, by, bz);
                Block b = ba.GetBlock(tmpPos, BlockLayersAccess.MostSolid);
                if (b == null || b.Id == 0) continue;
                bool snow = b.BlockMaterial == EnumBlockMaterial.Snow;
                if (!snow && ObstacleClassifier.PassThrough(b, ba, tmpPos)) continue;
                Cuboidf[] boxes = snow ? b.GetSelectionBoxes(ba, tmpPos) : b.GetCollisionBoxes(ba, tmpPos);
                if (boxes == null) continue;
                float h = float.MinValue;
                for (int i = 0; i < boxes.Length; i++)
                {
                    Cuboidf c = boxes[i];
                    if (c != null && c.Y2 > h && px >= c.X1 && px <= c.X2 && pz >= c.Z1 && pz <= c.Z2) h = c.Y2;
                }
                if (h == float.MinValue) continue;
                hit.Block = b; hit.X = bx; hit.Y = by; hit.Z = bz;
                hit.Top = by + h;
                return true;
            }
            return false;
        }

        bool WaterSurface(double x, double y, double z, out double surface)
        {
            surface = 0;
            IBlockAccessor ba = capi.World.BlockAccessor;
            tmpPos.SetDimension(bike.Body.Pos.Dimension);
            tmpPos.Set((int)Math.Floor(x), (int)Math.Floor(y - 0.1), (int)Math.Floor(z));
            bool found = false;
            for (int i = 0; i < 5; i++, tmpPos.Y++)
            {
                Block f = ba.GetBlock(tmpPos, BlockLayersAccess.Fluid);
                if (f == null || f.Id == 0 || !f.IsLiquid() || f.LiquidCode == "lava")
                {
                    if (i == 0) continue;                  // on the bed: the contact point may lie just under the water block
                    break;
                }
                surface = tmpPos.Y + Math.Max(1, f.LiquidLevel) / 8.0;
                found = true;
            }
            return found;
        }

        // ================================================================== ground colours

        Look LookOf(in Hit h)
        {
            int rx = h.X >> 4, rz = h.Z >> 4, slot = 0;
            lookClock++;
            for (int i = 0; i < looks.Length; i++)
            {
                Look l = looks[i];
                if (l == null) { slot = i; break; }
                if (l.BlockId == h.Block.Id && l.RX == rx && l.RZ == rz) { l.Used = lookClock; return l; }
                if (l.Used < looks[slot].Used) slot = i;
            }
            return looks[slot] = MakeLook(h, rx, rz);
        }

        Look MakeLook(in Hit h, int rx, int rz)
        {
            Block b = h.Block;
            var l = new Look { BlockId = b.Id, RX = rx, RZ = rz, Used = lookClock, Kind = SurfaceMaterials.KindOf(b) };
            string cover = b.Variant?["grasscoverage"];
            l.Grassy = (cover != null && cover != "none") || b.Code?.Path.StartsWith("forestfloor", StringComparison.Ordinal) == true;
            l.Sparks = l.Kind == SurfaceKind.Hard && (b.BlockMaterial == EnumBlockMaterial.Stone || b.BlockMaterial == EnumBlockMaterial.Ore ||
                b.BlockMaterial == EnumBlockMaterial.Metal || b.BlockMaterial == EnumBlockMaterial.Brick || b.BlockMaterial == EnumBlockMaterial.Ceramic);

            const int n = 8;
            l.Dust = new int[n]; l.Earth = new int[n]; l.Mud = new int[n]; l.Bits = new int[n];
            // thrown earth has the colour of the soil, not of the grass on it: the underside texture, untinted
            int under = -1;
            if (b.BlockMaterial == EnumBlockMaterial.Soil && b.Textures != null && b.Textures.TryGetValue("down", out CompositeTexture t) && t?.Baked != null)
                under = t.Baked.TextureSubId;
            tmpPos.SetDimension(bike.Body.Pos.Dimension);
            tmpPos.Set(h.X, h.Y, h.Z);
            int r = 0, g = 0, bl = 0;
            for (int i = 0; i < n; i++)
            {
                int top = 0, earth = 0;
                try
                {
                    top = b.GetRandomColor(capi, tmpPos, BlockFacing.UP);
                    earth = under >= 0 ? capi.BlockTextureAtlas.GetRandomColor(under) : top;
                }
                catch (Exception) { /* a modded block without usable textures: the fallback colour below */ }
                if ((top & 0xffffff) == 0) top = 0x8A7F70;
                if ((earth & 0xffffff) == 0) earth = top;
                l.Earth[i] = earth & 0xffffff;
                l.Bits[i] = top & 0xffffff;
                l.Mud[i] = Mix(earth, 0x1C140C, 0.38f);
                l.Dust[i] = l.Kind == SurfaceKind.Snow ? Mix(earth, 0xFFFFFF, 0.5f)
                    : l.Kind == SurfaceKind.Hard || l.Kind == SurfaceKind.Wood ? Mix(earth, 0xCFCBC4, 0.4f)
                    : Mix(earth, 0xE6D9C2, 0.25f);           // airborne dust is paler than the ground it comes from
                // the track lies on what is drawn on top (the grass), not on the soil under it
                r += (top >> 16) & 255; g += (top >> 8) & 255; bl += top & 255;
            }
            l.Average = (r / n << 16) | (g / n << 8) | (bl / n);
            if (l.Grassy) l.Average = Mix(l.Average, l.Earth[0], 0.5f);     // pressed grass lets the earth through
            return l;
        }

        static int Mix(int a, int b, float t)
        {
            int r = (int)(((a >> 16) & 255) * (1 - t) + ((b >> 16) & 255) * t);
            int g = (int)(((a >> 8) & 255) * (1 - t) + ((b >> 8) & 255) * t);
            int bl = (int)((a & 255) * (1 - t) + (b & 255) * t);
            return (r << 16) | (g << 8) | bl;
        }

        // ================================================================== amounts

        /// <summary>Adds rate x dt (scaled) to an accumulator and takes the whole particles out of it, as far as the budget goes.</summary>
        int Take(ref float acc, float rate, float dt, int max)
        {
            acc += rate * dt * q;
            if (acc < 1f) return 0;
            int n = (int)acc;
            acc -= n;
            return Budget(Math.Min(n, max));
        }

        /// <summary>A one-off amount, scaled.</summary>
        int Burst(float n)
        {
            float v = n * q;
            int k = (int)v;
            if (Rand() < v - k) k++;
            return Budget(k);
        }

        /// <summary>1800 particles per second for all vehicles together, bursts up to 600; the own vehicle goes first.</summary>
        int Budget(int n)
        {
            if (n <= 0) return 0;
            long now = capi.ElapsedMilliseconds;
            if (now < tokensAt) tokensAt = now;              // new session
            tokens = Math.Min(600f, tokens + (now - tokensAt) * 1.8f);
            tokensAt = now;
            float avail = local ? tokens + 200f : tokens - 150f;
            if (avail < 1) return 0;
            n = Math.Min(n, (int)avail);
            tokens -= n;
            return n;
        }

        // ================================================================== wheel effects

        static float DustOf(SurfaceKind k)
        {
            switch (k)
            {
                case SurfaceKind.Sand: return 1.35f;
                case SurfaceKind.Soil: return 1f;
                case SurfaceKind.Gravel: return 0.75f;
                case SurfaceKind.Snow: return 0.7f;
                case SurfaceKind.Foliage: return 0.25f;
                case SurfaceKind.Mud: return 0.1f;
                case SurfaceKind.Hard: return 0.14f;
                case SurfaceKind.Wood: return 0.1f;
                default: return 0f;                           // ice, water
            }
        }

        static float ClodsOf(SurfaceKind k)
        {
            switch (k)
            {
                case SurfaceKind.Sand: return 1.2f;
                case SurfaceKind.Mud: return 1.1f;
                case SurfaceKind.Soil: return 1f;
                case SurfaceKind.Gravel: return 0.9f;
                case SurfaceKind.Snow: return 0.9f;
                case SurfaceKind.Foliage: return 0.4f;
                case SurfaceKind.Ice: return 0.15f;
                default: return 0f;
            }
        }

        /// <summary>How much the tyre scrubs over the ground instead of rolling: locked brake, sideways slide, wheelspin.</summary>
        void Scrub(Wheel w, BikePose pose)
        {
            // a steered front wheel rolls where it points, only the rear shows the slide; a bit of it is the turn itself
            float side = Math.Abs(w.VX * lx + w.VZ * lz);
            w.Slide = w.Rear ? Math.Max(0f, side - 1.3f) : 0f;
            float brake = (pose.Braking || !local) && abs > 2.5f ? Clamp01((-accel - 11f) / 14f) : 0f;
            float spin = w.Rear && throttle > 0.1f ? Clamp01((slip - 0.15f) / 0.6f) : 0f;
            w.Skid = w.Look == null || !w.Down ? 0f : Clamp01(Math.Max(Math.Max(brake, spin), w.Slide / 5f));
        }

        void WheelParticles(Wheel w, BikePose pose, float dt)
        {
            if (w.Water)
            {
                if (!pose.InDeepWater && (w.Down || pose.OnWater)) Spray(w, pose, dt);
                return;
            }
            if (w.Look == null || !w.Down) return;
            if (abs < 0.8f && w.Skid < 0.1f) return;

            Look g = w.Look;
            // the share of one wheel: four wheels together make about 1.5 times the dust of two
            float share = four ? 0.75f : 1f;
            bool snow = g.Kind == SurfaceKind.Snow;
            float groundWet = g.Kind == SurfaceKind.Mud ? 1f : snow ? (raining ? 0.6f : 0f) : wet;
            float dry = (1f - groundWet) * (1f - groundWet);
            float fast = Clamp01(abs / 24f);
            double y = w.Top + dimY + 0.04;

            // ---- rolling dust: born small at the tyre, pulled along a little by the wake, then it hangs, grows and drifts
            float density = DustOf(g.Kind) * dry * (g.Grassy ? 0.55f : 1f) * share;
            float rate = density * (Math.Max(0f, abs - 2f) * (w.Rear ? 1.35f : 0.6f) * (1f + 0.6f * pose.Load)
                + (w.Rear ? throttle * 4f * Clamp01(abs / 4f) + slip * 26f : 0f) + w.Slide * 5f);
            int n = Take(ref w.Dust, rate, dt, 24);
            if (n > 0)
            {
                Path(dust, w, y);
                dust.JitterH = tyreHalf; dust.JitterV = 0.1f;
                dust.Throw(w.VX * 0.14f - fx * slip * 2.2f, 0.45f + 0.6f * slip + 0.5f * fast, w.VZ * 0.14f - fz * slip * 2.2f);
                Plain(dust, 0.4f, 1.4f, 0.45f + 0.7f * fast, 0.2f);
                dust.Grow = 1.6f + 4.2f * fast + 1.5f * slip;
                dust.Life = 0.9f + 0.9f * fast; dust.LifeAdd = (g.Kind == SurfaceKind.Sand ? 2.2f : 1.6f) * (0.5f + fast);
                dust.Alpha = (int)((snow ? 95 : 70) + 40 * fast + 25 * slip);
                dust.Palette = g.Dust;
                dust.Emit(capi, n);
            }

            if (g.Kind == SurfaceKind.Hard || g.Kind == SurfaceKind.Wood) TyreSmoke(w, dt, y);
            else Roost(w, pose, g, groundWet, dt, y, share, fast);

            // ---- water thrown up from wet ground
            if (groundWet > 0.3f && !snow && abs > 5f)
            {
                n = Take(ref w.Wake, (abs - 4f) * 0.8f * groundWet * share, dt, 10);
                if (n > 0)
                {
                    Path(mist, w, y);
                    mist.JitterH = tyreHalf; mist.JitterV = 0.1f;
                    mist.Throw(w.VX * 0.35f, 0.8f + 1.6f * fast, w.VZ * 0.35f);
                    Plain(mist, 0.5f, 1.3f, 0.5f, 0.4f);
                    mist.Grow = 1.2f + 2f * fast; mist.Life = 0.35f; mist.LifeAdd = 0.35f;
                    mist.Alpha = 45; mist.Palette = White;
                    mist.Emit(capi, n);
                }
            }
        }

        /// <summary>What the driven wheel digs out: clods and grit thrown backwards-up, stones, powder fans, torn grass.</summary>
        void Roost(Wheel w, BikePose pose, Look g, float groundWet, float dt, double y, float share, float fast)
        {
            float loose = ClodsOf(g.Kind);
            if (loose <= 0) return;
            // wheelspin, the punch out of a standstill, boost, and what a sliding tyre ploughs up
            float dig = w.Rear ? slip + throttle * 0.45f * Clamp01(1f - abs / 9f) + (pose.Boosting ? 0.3f : 0f) : 0f;
            float plough = Math.Max(w.Slide / 7f, w.Skid * 0.5f);
            float r = Math.Min(1.4f, dig + plough);
            float roll = abs > 6f ? (abs - 6f) * 0.012f : 0f;      // every knobby flicks some grit at speed
            if (crawler && w.Rear)
            {
                // a track carries its own roost: every lug throws a shovelful up behind the flap
                roll *= 2.5f;
                dig = Math.Max(dig, throttle * (0.25f + 0.35f * fast));
                r = Math.Min(1.4f, dig + plough);
            }
            // a bulldozer's shoes grip: they scratch the ground, they do not throw it behind them
            if (bike.Profile.Dozer != null) { dig *= 0.25f; r *= 0.3f; }
            if (r < 0.04f && roll <= 0) return;
            if (!w.Rear) { r *= 0.6f; roll *= 0.5f; }
            loose *= share;

            // backwards from the tread, plus the way a sliding tyre shoves the ground (its own sideways motion)
            float side = w.VX * lx + w.VZ * lz;
            float back = (2.2f + 7.5f * Math.Min(1.2f, dig)) * Clamp01(dig * 3f);
            float vx = -fx * back + lx * side * 0.45f + w.VX * 0.12f;
            float vz = -fz * back + lz * side * 0.45f + w.VZ * 0.12f;
            float up = 2f + 4.2f * Math.Min(1.2f, r) + 1.2f * fast;
            bool snow = g.Kind == SurfaceKind.Snow, sand = g.Kind == SurfaceKind.Sand, stones = g.Kind == SurfaceKind.Gravel;
            bool muddy = groundWet > 0.45f && !snow;

            Path(clods, w, y);
            clods.JitterH = tyreHalf; clods.JitterV = 0.08f;
            clods.Throw(vx, up, vz);
            Plain(clods, 0.45f, 1.2f, 0.5f + 0.9f * r, 0.5f);
            clods.Palette = muddy ? g.Mud : g.Earth;

            int n = snow || sand ? 0 : Take(ref w.Clods, 24f * r * loose, dt, 16);
            if (n > 0)
            {
                clods.SizeMin = stones ? 0.7f : 1f; clods.SizeMax = muddy ? 3f : stones ? 1.7f : 2.5f;
                clods.Gravity = 16f;
                clods.Bounciness = muddy ? 0f : stones ? 0.45f : 0.22f;
                clods.Life = 0.9f; clods.LifeAdd = muddy ? 2.2f : 1.3f;
                clods.Emit(capi, n);
            }
            n = Take(ref w.Grit, (46f * r + 60f * roll) * loose, dt, 30);
            if (n > 0)
            {
                clods.SizeMin = 0.25f; clods.SizeMax = snow ? 1f : 0.8f;
                clods.Gravity = snow ? 8f : 14f;
                clods.Bounciness = stones ? 0.4f : 0.1f;
                clods.SpeedMin = 0.6f; clods.SpeedMax = 1.45f;
                clods.Life = 0.5f; clods.LifeAdd = 0.8f;
                clods.Emit(capi, n);
            }

            // fans of powder: snow always, sand and dry earth when the wheel really digs
            float fan = snow ? 30f * r + 26f * roll : sand ? 26f * r : 13f * r;
            n = Take(ref w.Powder, fan * loose * (1f - groundWet) * (g.Grassy ? 0.5f : 1f), dt, 16);
            if (n > 0)
            {
                Path(powder, w, y);
                powder.JitterH = tyreHalf; powder.JitterV = 0.1f;
                powder.Throw(vx * 1.1f, up * 0.8f, vz * 1.1f);
                Plain(powder, 0.5f, 1.3f, 0.5f + 0.8f * r, 0.4f);
                powder.Grow = 2.2f + 2.4f * r;
                powder.Life = 0.5f; powder.LifeAdd = snow ? 1.2f : 0.8f;
                powder.Alpha = snow ? 150 : 115;
                powder.Palette = g.Dust;
                powder.Emit(capi, n);
            }

            if (g.Grassy || g.Kind == SurfaceKind.Foliage)
            {
                n = Take(ref w.Bits, 14f * r + abs * (g.Kind == SurfaceKind.Foliage ? 0.5f : 0.08f), dt, 8);
                if (n > 0)
                {
                    Path(bits, w, y);
                    bits.JitterH = tyreHalf * 1.5f; bits.JitterV = 0.15f;
                    bits.Throw(vx * 0.7f, up * 0.75f, vz * 0.7f);
                    Plain(bits, 0.4f, 1.2f, 0.9f, 0.5f);
                    bits.Life = 1f; bits.LifeAdd = 1.2f;
                    bits.Palette = g.Bits;
                    bits.Emit(capi, n);
                }
            }
        }

        void TyreSmoke(Wheel w, float dt, double y)
        {
            float s = w.Skid * (1f - 0.85f * wet);
            if (s < 0.12f) return;
            int n = Take(ref w.Smoke, 30f * s, dt, 14);
            if (n <= 0) return;
            Path(smoke, w, y);
            smoke.JitterH = tyreHalf; smoke.JitterV = 0.06f;
            smoke.Throw(w.VX * 0.25f - fx * slip * 1.6f, 0.5f, w.VZ * 0.25f - fz * slip * 1.6f);
            Plain(smoke, 0.4f, 1.3f, 0.4f, 0.2f);
            smoke.Grow = 3f + 2.5f * s;
            smoke.Life = 0.7f; smoke.LifeAdd = 1f;
            smoke.Alpha = (int)(45 + 45 * s);
            smoke.Palette = SmokeGrey;
            smoke.Emit(capi, n);
        }

        /// <summary>Bow fans to both sides of the tyre and the rooster tail of the driven wheel.</summary>
        void Spray(Wheel w, BikePose pose, float dt)
        {
            if (abs < 1.2f && slip < 0.15f) return;
            double y = w.WaterY + dimY + 0.08;
            float fast = Clamp01(abs / 24f), skim = pose.Skimming ? 1.6f : 1f;
            float share = four ? 0.7f : 1f;

            for (int s = -1; s <= 1; s += 2)
            {
                // between the wheels of a car the two fans hit each other: most of it goes outwards
                float part = w.Side == 0 ? 1f : w.Side == s ? 1.3f : 0.35f;
                float o = s * (1.2f + 4.2f * fast);
                float vx = lx * o + w.VX * 0.3f, vz = lz * o + w.VZ * 0.3f, up = 1.6f + 3.4f * fast;
                int n = Take(ref w.Spray, abs * 1.7f * part * share, dt, 24);
                if (n > 0)
                {
                    PathSide(drops, w, y, s * (tyreHalf + 0.05f));
                    drops.JitterH = 0.08f; drops.JitterV = 0.05f;
                    drops.Throw(vx, up, vz);
                    Plain(drops, 0.45f, 1.25f, 0.5f, 0.4f);
                    Drops(0.95f, 0.95f, 205);
                    drops.Emit(capi, n);
                }
                n = Take(ref w.Mist, abs * 0.8f * part * share, dt, 12);
                if (n > 0)
                {
                    PathSide(mist, w, y, s * (tyreHalf + 0.1f));
                    mist.JitterH = 0.1f; mist.JitterV = 0.05f;
                    mist.Throw(vx * 0.9f, up * 0.75f, vz * 0.9f);
                    Plain(mist, 0.5f, 1.2f, 0.4f, 0.3f);
                    mist.Grow = 1.6f + 3f * fast; mist.Life = 0.4f; mist.LifeAdd = 0.5f;
                    mist.Alpha = (int)(70 + 50 * fast); mist.Palette = White;
                    mist.Emit(capi, n);
                }
            }

            if (!w.Rear) return;
            float tailBack = 0.8f + 4.5f * slip, tailUp = 2.4f + 4.2f * fast + 3.5f * slip;
            float tx = -fx * tailBack + w.VX * 0.15f, tz = -fz * tailBack + w.VZ * 0.15f;
            int k = Take(ref w.Tail, (abs * 1.5f + slip * 45f + throttle * 4f) * skim * share, dt, 30);
            if (k > 0)
            {
                Path(drops, w, y);
                drops.JitterH = tyreHalf; drops.JitterV = 0.1f;
                drops.Throw(tx, tailUp, tz);
                Plain(drops, 0.5f, 1.2f, 0.45f, 0.5f);
                Drops(1.1f, 1f, 220);
                drops.Emit(capi, k);
            }
            k = Take(ref w.TailMist, (abs * 0.7f + slip * 16f) * skim * share, dt, 14);
            if (k > 0)
            {
                Path(mist, w, y);
                mist.JitterH = tyreHalf; mist.JitterV = 0.1f;
                mist.Throw(tx, tailUp * 0.85f, tz);
                Plain(mist, 0.5f, 1.2f, 0.4f, 0.4f);
                mist.Grow = 2f + 3f * fast; mist.Life = 0.5f; mist.LifeAdd = 0.6f;
                mist.Alpha = 105; mist.Palette = White;
                mist.Emit(capi, k);
            }
        }

        void Drops(float life, float size, int alpha)
        {
            drops.Life = 0.5f * life; drops.LifeAdd = 0.7f * life;
            drops.SizeMin = 0.3f; drops.SizeMax = size;
            drops.Alpha = alpha;
            drops.Palette = WaterDrops;
        }

        /// <summary>Spread of the throw; takes back what a ring-shaped burst may have set.</summary>
        static void Plain(FxEmitter e, float speedMin, float speedMax, float spreadH, float spreadV)
        {
            e.SpeedMin = speedMin; e.SpeedMax = speedMax;
            e.SpreadH = spreadH; e.SpreadV = spreadV;
            e.RadialMin = e.RadialMax = e.RingRadius = 0;
        }

        /// <summary>Spreads the particles along the way the wheel made this frame.</summary>
        static void Path(FxEmitter e, Wheel w, double y)
        {
            e.Ax = w.PX; e.Ay = y; e.Az = w.PZ;
            e.Bx = w.X; e.By = y; e.Bz = w.Z;
        }

        void PathSide(FxEmitter e, Wheel w, double y, float off)
        {
            Path(e, w, y);
            e.Ax += lx * off; e.Bx += lx * off;
            e.Az += lz * off; e.Bz += lz * off;
        }

        // ================================================================== engine, drips

        /// <summary>Water running off the vehicle after a ford.</summary>
        void Drips(BikePose pose, float dt)
        {
            int n = Take(ref dripAcc, 22f * soak, dt, 6);
            float half = four ? 0.45f : 0.12f;
            for (int i = 0; i < n; i++)
            {
                pose.BodyPoint((Rand() - 0.5f) * 1.3f, 0.2f + 0.35f * Rand(), (2 * Rand() - 1) * half, out double x, out double y, out double z);
                drops.At(x, y + dimY, z);
                drops.JitterH = 0.02f; drops.JitterV = 0;
                drops.Throw(fx * pose.Speed * 0.9f, 0f, fz * pose.Speed * 0.9f);
                Plain(drops, 1f, 1f, 0.15f, 0.1f);
                Drops(0.8f, 0.6f, 190);
                drops.Emit(capi, 1);
            }
        }

        void OnEngineCue(int entityId, EngineSound.EngineCue cue, float volume)
        {
            if (entityId != (int)bike.Body.EntityId) return;
            if (cue == EngineSound.EngineCue.Pop) backfire = Math.Max(backfire, volume);
            else startBurst = Math.Max(startBurst, 0.12f);           // a gear change: one short dark puff as the load comes back
        }

        void EngineParticles(BikePose pose, float dt)
        {
            bool now = bike.EngineRuns;
            if (riderKnown && now && !occupied) startBurst = 0.55f;  // the engine catches
            occupied = now;
            riderKnown = true;
            VehicleProfile vp = bike.Profile;
            if (!now || vp.Electric || pose.InDeepWater)
            {
                startBurst = backfire = 0;
                return;
            }

            pose.BodyPoint((vp.ExhaustX - 8) / 16f, vp.ExhaustY / 16f, (vp.ExhaustZ - 8) / 16f, out double x, out double y, out double z);
            y += dimY;
            float vx = fx * pose.Speed, vz = fz * pose.Speed;
            bool burst = startBurst > 0;
            startBurst = Math.Max(0, startBurst - dt);
            bool cold = temperature < 4f;                            // the breath of the engine shows in the cold

            float rate = 4f + 12f * throttle + 8f * Clamp01(pose.EngineLoad) * throttle + (burst ? 34f : 0f) + (cold ? 6f : 0f);
            bool dirty = vp.Smoke > 1;                               // a worn engine burns its oil: thick dark clouds that hang behind it
            int n = Take(ref exhaustAcc, rate * vp.Smoke * (dirty ? 1.6f : 1f), dt, dirty ? 24 : 12);
            if (n > 0)
            {
                float blow = 0.8f + 1.8f * throttle;
                exhaust.At(x, y, z);
                exhaust.JitterH = 0.03f; exhaust.JitterV = 0.03f;
                exhaust.Throw(vx * 0.55f - fx * blow, 0.35f, vz * 0.55f - fz * blow);
                Plain(exhaust, 0.7f, 1.3f, 0.15f, 0.15f);
                exhaust.Grow = burst ? 2.6f : 1.5f + throttle;
                exhaust.Life = 0.5f; exhaust.LifeAdd = burst ? 1f : 0.6f;
                exhaust.Alpha = burst ? 105 : (int)(38 + 34 * throttle + (cold ? 25 : 0));
                exhaust.Palette = burst || dirty ? ExhaustDark : cold ? White : ExhaustGrey;
                if (dirty)
                {
                    float thick = Math.Min(3f, vp.Smoke) - 1f;
                    // (many small puffs that drift apart, not one block of soot)
                    exhaust.Palette = ExhaustOil;
                    exhaust.JitterH = 0.05f; exhaust.JitterV = 0.05f;
                    exhaust.SpreadH = 0.3f; exhaust.SpreadV = 0.28f;
                    exhaust.Grow = burst ? 1.7f : exhaust.Grow + 0.35f * thick;
                    exhaust.Life += 0.45f * thick; exhaust.LifeAdd += 0.7f * thick;
                    exhaust.Alpha = Math.Min(130, exhaust.Alpha + (int)(20 * thick));
                }
                exhaust.Emit(capi, n);
            }

            if (backfire > 0)
            {
                // the crackle of a closed throttle: one tongue of flame with the sound, a wisp of soot after it
                if (backfire > 0.15f && !pose.OnWater)
                {
                    flame.At(x, y, z);
                    flame.JitterH = 0.04f;
                    flame.Throw(vx - fx * 2.5f, 0.2f, vz - fz * 2.5f);
                    Plain(flame, 1f, 1f, 0.6f, 0.4f);
                    flame.Grow = 0.8f; flame.Alpha = 230; flame.Palette = FlameOrange;
                    flame.Emit(capi, Burst(2f + 3f * Clamp01(backfire)));
                }
                startBurst = Math.Max(startBurst, 0.08f);
                backfire = 0;
            }

            // steam off the hot engine while and after it was in the water
            if (soak > 0.08f)
            {
                n = Take(ref steamAcc, 13f * soak, dt, 5);
                if (n > 0)
                {
                    pose.BodyPoint(0f, 0.45f, 0f, out double ex, out double ey, out double ez);
                    smoke.Ax = ex; smoke.Ay = ey + dimY; smoke.Az = ez;
                    smoke.Bx = x; smoke.By = y; smoke.Bz = z;
                    smoke.JitterH = 0.12f; smoke.JitterV = 0.1f;
                    smoke.Throw(vx * 0.5f, 0.6f, vz * 0.5f);
                    Plain(smoke, 0.8f, 1.2f, 0.2f, 0.2f);
                    smoke.Grow = 2.6f; smoke.Life = 0.7f; smoke.LifeAdd = 0.9f;
                    smoke.Alpha = (int)(35 + 45 * soak); smoke.Palette = White;
                    smoke.Emit(capi, n);
                }
            }
        }

        // ================================================================== events

        /// <summary>A landing or a bottoming-out; impact in blocks/s (about 6 = noticeable, 20 = a big jump).</summary>
        public void OnLanded(BikePose pose, float impact, DirtBikeConfig cfg)
        {
            if (impact < 4 || capi.World.Player?.Entity == null) return;
            Frame(pose, 0, cfg);
            if (wheels == null && !RefreshWheels(0)) return;         // otherwise the contacts of the last frame are good enough
            press = 1f;
            if (q <= 0) return;
            float k = GameMath.Clamp((impact - 3f) / 14f, 0.12f, 1.2f);
            float share = four ? 0.65f : 1f;
            bool scrape = false;
            foreach (Wheel w in wheels)
            {
                tyreHalf = w.Half;
                Probe(w, pose);
                if (w.Water || w.Look == null) continue;
                Look g = w.Look;
                scrape |= g.Sparks;
                float groundWet = g.Kind == SurfaceKind.Mud ? 1f : g.Kind == SurfaceKind.Snow ? 0f : wet;
                double y = w.Top + dimY + 0.05;

                // the ring: thrown flat outwards, quickly slowed down by the air
                dust.At(w.X, y, w.Z);
                dust.JitterH = 0.04f; dust.JitterV = 0.08f;
                dust.Throw(w.VX * 0.12f, 0.5f + 0.6f * k, w.VZ * 0.12f);
                Plain(dust, 0.5f, 1.5f, 0.2f, 0.2f);
                dust.RingRadius = tyreHalf + 0.08f;
                dust.RadialMin = 1.8f + 2.5f * k; dust.RadialMax = 3f + 5f * k;
                dust.Grow = 2.5f + 3.5f * k;
                dust.Life = 0.8f; dust.LifeAdd = 1f + 0.8f * k;
                dust.Alpha = (int)(85 + 55 * Math.Min(1f, k));
                dust.Palette = g.Dust;
                float amount = Math.Min(1.2f, DustOf(g.Kind) * 1.1f + (g.Kind == SurfaceKind.Hard ? 0.12f : 0f));
                dust.Emit(capi, Burst((8 + 30 * k) * amount * (1f - 0.9f * groundWet) * share));

                float loose = ClodsOf(g.Kind);
                if (loose < 0.2f) continue;
                bool muddy = groundWet > 0.45f;
                clods.At(w.X, y, w.Z);
                clods.JitterH = 0.04f; clods.JitterV = 0.05f;
                clods.Throw(w.VX * 0.15f, 1.6f + 3f * k, w.VZ * 0.15f);
                Plain(clods, 0.4f, 1.2f, 0.3f, 0.3f);
                clods.RingRadius = tyreHalf + 0.05f;
                clods.RadialMin = 0.8f; clods.RadialMax = 1.5f + 3f * k;
                clods.SizeMin = 0.4f; clods.SizeMax = muddy ? 2.4f : 1.8f;
                clods.Gravity = g.Kind == SurfaceKind.Snow ? 9f : 15f;
                clods.Bounciness = muddy ? 0f : 0.25f;
                clods.Life = 0.7f; clods.LifeAdd = 1f;
                clods.Palette = muddy ? g.Mud : g.Earth;
                clods.Emit(capi, Burst((4 + 16 * k) * loose * share));
            }

            // the skid plate on rock
            if (scrape && impact > 11f)
            {
                pose.BodyPoint(0.15f, 0.06f, 0f, out double bx, out double by, out double bz);
                sparks.At(bx, by + dimY, bz);
                sparks.JitterH = 0.12f; sparks.JitterV = 0.03f;
                sparks.Throw(fx * pose.Speed * 0.55f, 1.4f, fz * pose.Speed * 0.55f);
                Plain(sparks, 0.5f, 1.2f, 1.2f, 1f);
                sparks.RadialMax = 2.5f;
                sparks.Life = 0.25f; sparks.LifeAdd = 0.45f;
                sparks.Palette = SparkOrange;
                sparks.Emit(capi, Burst(6 + 22 * Clamp01((impact - 11f) / 10f)));
            }
        }

        /// <summary>Into the water: a crown of drops, a wall of mist. Strength in blocks/s (see BikeEvents.SplashStrength).</summary>
        public void OnSplash(BikePose pose, float strength, DirtBikeConfig cfg)
        {
            if (capi.World.Player?.Entity == null) return;
            Frame(pose, 0, cfg);
            soak = Math.Min(1f, soak + 0.5f);
            if (q <= 0) return;
            float k = GameMath.Clamp(strength / 11f, 0.25f, 2f);
            double y = WaterSurface(pose.X, pose.BaseY, pose.Z, out double top) ? top : pose.BaseY + 0.1;
            y += dimY + 0.1;
            float radius = four ? 0.85f : 0.55f;
            float vx = fx * pose.Speed, vz = fz * pose.Speed;

            drops.At(pose.X, y, pose.Z);
            drops.JitterH = 0.15f; drops.JitterV = 0.1f;
            drops.Throw(vx * 0.3f, 3f + 3.4f * k, vz * 0.3f);
            Plain(drops, 0.45f, 1.15f, 0.5f, 0.5f);
            drops.RingRadius = radius;
            drops.RadialMin = 1f + 0.8f * k; drops.RadialMax = 2.2f + 2.2f * k;
            Drops(1.2f, 0.9f + 0.35f * k, 225);
            drops.Emit(capi, Burst(24 + 62 * k));

            mist.At(pose.X, y, pose.Z);
            mist.JitterH = 0.2f; mist.JitterV = 0.1f;
            mist.Throw(vx * 0.3f, 2.2f + 2.2f * k, vz * 0.3f);
            Plain(mist, 0.4f, 1.1f, 0.4f, 0.3f);
            mist.RingRadius = radius * 0.8f;
            mist.RadialMin = 0.8f; mist.RadialMax = 1.6f + 1.6f * k;
            mist.Grow = 2.5f + 2.5f * k; mist.Life = 0.5f; mist.LifeAdd = 0.7f;
            mist.Alpha = 125; mist.Palette = White;
            mist.Emit(capi, Burst(10 + 24 * k));
        }

        // ================================================================== tyre tracks

        const double TrackStep = 0.35;

        /// <summary>
        /// Lays the track along the way the wheel went since the last call, sampled every 0.35 blocks. The ground under every
        /// sample decides height, colour and strength; a strip ends exactly at a block edge where the height changes (found by
        /// bisection) and is cut off sideways where the tyre hangs over an edge.
        /// </summary>
        void Track(Wheel w, int i)
        {
            if (!w.Down || w.Water || w.Look == null)
            {
                tracks.End(i);
                w.Tracking = false;
                return;
            }
            if (!w.Tracking)
            {
                w.Tracking = true;
                w.TX = w.X; w.TY = w.Y; w.TZ = w.Z;
                return;
            }
            double dx = w.X - w.TX, dz = w.Z - w.TZ, d = Math.Sqrt(dx * dx + dz * dz);
            if (d < 0.06) return;
            double dirX = dx / d, dirZ = dz / d;
            // a tyre sliding sideways leaves a trace as wide as its contact patch is long
            double along = Math.Min(1, Math.Abs(dirX * fx + dirZ * fz));
            double half = tyreHalf * 1.3 * along + 0.13 * Math.Sqrt(1 - along * along);
            double sx = dirZ, sz = -dirX;                       // left of the direction of travel

            int n = Math.Min(24, (int)Math.Ceiling(d / TrackStep));
            float step = (float)(d / n);
            double px = w.TX, py = w.TY, pz = w.TZ;             // last sample
            for (int k = 1; k <= n; k++)
            {
                double t = (double)k / n;
                double x = w.TX + dx * t, z = w.TZ + dz * t, y = w.TY + (w.Y - w.TY) * t;
                float strength = 0, life = 0;
                int rgb = 0;
                bool smear = false;
                if (Ground(x, z, y, out Hit h) && y - h.Top < 0.6) strength = TrackStyle(w, LookOf(h), step, out rgb, out life, out smear);
                if (strength < 0.04f)
                {
                    tracks.End(i);
                    px = x; py = y; pz = z;
                    continue;
                }

                if (tracks.IsActive(i) && Math.Abs(h.Top - w.TrackY) > 0.01)
                {
                    double lo = 0, hi = 1;
                    for (int it = 0; it < 5; it++)
                    {
                        double m = (lo + hi) / 2;
                        if (Ground(px + (x - px) * m, pz + (z - pz) * m, py + (y - py) * m, out Hit hm) && Math.Abs(hm.Top - w.TrackY) < 0.01) lo = m;
                        else hi = m;
                    }
                    Edge(w, i, px + (x - px) * lo, pz + (z - pz) * lo, sx, sz, half, rgb, strength, life, smear);
                    tracks.End(i);
                    StartStrip(w, i, px + (x - px) * hi, pz + (z - pz) * hi, h.Top, sx, sz, half, strength);
                }
                if (!tracks.IsActive(i)) StartStrip(w, i, x, z, h.Top, sx, sz, half, strength);
                else Edge(w, i, x, z, sx, sz, half, rgb, strength, life, smear);
                px = x; py = y; pz = z;
            }
            w.TX = w.X; w.TY = w.Y; w.TZ = w.Z;
        }

        void StartStrip(Wheel w, int i, double x, double z, double top, double sx, double sz, double half, float strength)
        {
            w.TrackY = top;
            double a = Reach(x, z, sx, sz, half, top), b = Reach(x, z, -sx, -sz, half, top);
            tracks.Begin(i, x + sx * a, z + sz * a, x - sx * b, z - sz * b, top + dimY, strength);
            w.EdgeX = x; w.EdgeZ = z;
        }

        void Edge(Wheel w, int i, double x, double z, double sx, double sz, double half, int rgb, float strength, float life, bool smear)
        {
            double ex = x - w.EdgeX, ez = z - w.EdgeZ;
            float len = (float)Math.Sqrt(ex * ex + ez * ez);
            if (len < 0.005f) return;
            double a = Reach(x, z, sx, sz, half, w.TrackY), b = Reach(x, z, -sx, -sz, half, w.TrackY);
            if (tracks.Extend(i, x + sx * a, z + sz * a, x - sx * b, z - sz * b, len, rgb, strength, life, smear))
            {
                w.EdgeX = x; w.EdgeZ = z;
            }
        }

        /// <summary>How far the track may reach sideways: the full width, or up to the block edge when the next block is higher or lower.</summary>
        double Reach(double x, double z, double sx, double sz, double half, double top)
        {
            double ex = x + sx * half, ez = z + sz * half;
            double bx = Math.Floor(x), bz = Math.Floor(z);
            if (Math.Floor(ex) == bx && Math.Floor(ez) == bz) return half;
            if (Ground(ex, ez, top, out Hit h) && Math.Abs(h.Top - top) < 0.01) return half;
            double r = half;
            if (Math.Floor(ex) != bx && Math.Abs(sx) > 1e-6) r = Math.Min(r, ((sx > 0 ? bx + 1 : bx) - x) / sx);
            if (Math.Floor(ez) != bz && Math.Abs(sz) > 1e-6) r = Math.Min(r, ((sz > 0 ? bz + 1 : bz) - z) / sz);
            return Math.Max(0, r - 0.004);
        }

        /// <summary>Strength (0 = none), colour and lifetime of the track on this ground; also what the tyre picks up and drops.</summary>
        float TrackStyle(Wheel w, Look g, float step, out int rgb, out float life, out bool smear)
        {
            smear = false;
            rgb = g.Average;
            life = 0;
            bool muddy = g.Kind == SurfaceKind.Mud || (g.Kind == SurfaceKind.Soil && wet > 0.5f);
            w.MudCarry = muddy ? Math.Min(1f, w.MudCarry + step * 0.35f) : Math.Max(0f, w.MudCarry - step / 14f);
            w.WetCarry = Math.Max(0f, w.WetCarry - step / 18f);

            float s;
            switch (g.Kind)
            {
                case SurfaceKind.Soil: s = (g.Grassy ? 0.38f : 0.52f) + 0.25f * wet; life = 30; break;
                case SurfaceKind.Sand: s = 0.6f; life = 22; break;
                case SurfaceKind.Snow: s = 0.62f; life = 40; rgb = Mix(rgb, 0xAFC4E0, 0.5f); smear = w.Ski; break;     // pressed snow is blue in the shade
                case SurfaceKind.Mud: s = 0.85f; life = 40; break;
                case SurfaceKind.Gravel: s = 0.36f; life = 20; break;
                case SurfaceKind.Hard:
                case SurfaceKind.Wood:
                    if (w.Skid > 0.15f && wet < 0.6f)
                    {
                        smear = true;
                        rgb = 0x1B1A1A;
                        life = 35;
                        return 0.15f + 0.6f * w.Skid;
                    }
                    if (w.MudCarry > 0.08f)
                    {
                        rgb = 0x4A3826;
                        life = 20;
                        return 0.6f * w.MudCarry;
                    }
                    if (w.WetCarry > 0.08f && wet < 0.4f)
                    {
                        smear = true;
                        rgb = 0x101214;
                        life = 7;
                        return 0.34f * w.WetCarry;
                    }
                    return 0;
                default: return 0;                               // foliage, ice, water
            }
            if (wet > 0.3f && g.Kind != SurfaceKind.Snow) rgb = Mix(rgb, 0, 0.2f);
            if (raining) life *= 0.7f;
            return Math.Min(1f, s * (1f + 0.5f * w.Skid + 0.35f * press));
        }
    }
}
