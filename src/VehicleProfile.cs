using System;
using System.Collections.Generic;
using System.Reflection;
using DirtBike.Sim;
using Newtonsoft.Json.Linq;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Datastructures;

namespace DirtBike
{
    /// <summary>
    /// What makes one vehicle type different from the dirt bike (0.302: enduro, ATV). Read once per entity type from
    /// the type's attributes:
    /// <code>
    /// vehicle: {
    ///     scale: { MaxSpeed: 1.25, ... },      // multipliers on the server's modernvehicles.json values (SimTuning field names)
    ///     set:   { WheelFront: 0.92, ... },    // absolute SimTuning values (geometry, suspension, model constants)
    ///     wheelRadius: 0.4,                    // drawn tyre radius, blocks (wheel spin, lean pivot)
    ///     suspension: { front: 4.5, rear: 5 }, // travel of the model's wheels each way from ride height, model pixels (the
    ///                                          // number the shape's susp* animations were made with); missing = rigid wheels
    ///     surfaces: { Snow: { grip: 1.15, drag: 0.3, sink: 0.04 }, ... },  // SurfaceKind rows of SurfaceMaterials this vehicle replaces
    ///     track: { front: 12, rear: 12 },      // wheel centre to centre line, model pixels (default: read from the model)
    ///     tread: { front: 1.5, rear: 3.8 },    // half width of the tyre tracks, model pixels (default: from the wheel radius)
    ///     crawler: { pitch: 2 },               // driven track: lug distance in model pixels (the "track" animation), see VehicleProfile.CrawlerPitch
    ///     dozer: { bladeAhead, ripperBehind, trackPitch, bladeLow, bladeHigh },  // a bulldozer: blade, ripper, two tracks, see DozerSpec
    ///     tow: { x: 36, y: 6, class: 2 },      // tow ball in model pixels and the largest trailer class it takes, see TowSpec
    ///     trailer: { class, length, couplerHeight, speed, power, jump, halfWidth, tail, height, parks },  // this is a trailer, see TrailerSpec
    ///     tractor: true,                       // pulls and works implements: row hold, hydraulics, see TractorClient
    ///     wheelRadiusFront: 0.4,               // front tyres of another size than the rear ones
    ///     implement: { kind, at, side, width, speed, draft, tank },  // a farm implement (trailers), see ImplementSpec
    ///     lights: { ... },                     // headlights, see LightSpec
    ///     electric: true,                      // no exhaust (default: the engine block's electric flag)
    ///     camera: { distance: 1.2, height: 0.5, lookUp: 0.3, lookAhead: 0, minDistance: 3.4 },  // chase camera, see CameraSpec
    ///     bunk: { efficiency, lie: { x, y, z }, eye: { forward, up }, box: { ... } },  // a bed to sleep in (trailers), see BunkSpec
    ///     rack: [ { name, box, fits: [ ... ] }, ... ],   // places for tools (trailers), see RackSpec
    ///     storage: { slots: 16, title: "modernvehicles:storage-utv", box: { x1, y1, z1, x2, y2, z2 } },  // see StorageSpec
    ///     exhaust: { x: 22.8, y: 14.3, z: 4.4 },  // muffler tip in model pixels (exhaust puffs)
    ///     smoke: 2.5,                          // times the exhaust smoke of a healthy engine; above 1 it is dark and hangs in the air
    ///     fuel: { tank, per100km, climb, idle } or { metresPerPoint },  // see FuelSpec
    ///     engine: { sounds: "modernvehicles:sounds/engine/dirtbike/", idle: 1750, redline: 11800,
    ///               on: [...], off: [...], gears: [...], shiftTime, popRate, pops, starts, startTime, crossfade, xfadeOn, xfadeOff,
    ///               xfadeOnRatio, xfadeOffRatio, xfadeLoad, xfadeLoadRatio, cvt, lug, electric, blowOff }   (see EngineSpec)
    /// }
    /// </code>
    /// Scaling (not replacing) the config values means a server that makes the dirt bike faster makes every vehicle
    /// faster in proportion. Unknown field names are logged once and ignored; values are applied after
    /// DirtBikeConfig.ApplyTo, so they are not clamped by it (the entity assets are trusted content, like the shape).
    /// </summary>
    public sealed class VehicleProfile
    {
        public static readonly VehicleProfile Default = new VehicleProfile();

        readonly List<(FieldInfo f, float v)> scale = new List<(FieldInfo, float)>();
        readonly List<(FieldInfo f, float v)> set = new List<(FieldInfo, float)>();

        public float WheelRadius = 0.35f;
        /// <summary>The front wheels' own radius; as the rear ones unless the profile says otherwise.</summary>
        public float WheelRadiusFront = 0.35f;
        /// <summary>Has the hydraulics and the power take-off for implements.</summary>
        public bool Tractor;
        /// <summary>Set when this trailer works the field.</summary>
        public ImplementSpec Implement;
        /// <summary>Wheel travel each way from ride height, model pixels (0 = rigid wheels).</summary>
        public float SuspensionFront, SuspensionRear;
        /// <summary>Wheel centre to centre line, model pixels (NaN = from the model).</summary>
        public float TrackFront = float.NaN, TrackRear = float.NaN;
        /// <summary>Half width of the tracks left on the ground, model pixels (0 = from the wheel radius).</summary>
        public float TreadFront, TreadRear;
        /// <summary>Lug distance of a crawler track in model pixels; 0 = the vehicle has wheels. With one the front runs on skis.</summary>
        public float CrawlerPitch;
        /// <summary>Surfaces that this vehicle rides differently, by SurfaceKind (null = none).</summary>
        public SurfaceProps?[] Surfaces;
        /// <summary>Blade and ripper; null = no bulldozer.</summary>
        public DozerSpec Dozer;
        /// <summary>The tow ball, null when it cannot pull anything.</summary>
        public TowSpec Tow;
        /// <summary>Set when this is a trailer itself.</summary>
        public TrailerSpec Trailer;
        /// <summary>The bed of a sleeper trailer; null = none.</summary>
        public BunkSpec Bunk;
        /// <summary>The places for tools on a trailer; null = none.</summary>
        public RackSpec Rack;
        public LightSpec Lights = new LightSpec();
        /// <summary>Battery electric: no exhaust smoke, no fuel smell.</summary>
        public bool Electric;
        /// <summary>How the chase camera frames this vehicle, on top of the player's camera settings.</summary>
        public CameraSpec Camera = new CameraSpec();
        /// <summary>The cargo space, null when the vehicle has none.</summary>
        public StorageSpec Storage;
        /// <summary>Muffler tip, model pixels (x towards the rear, y up, z towards the left; the model centre is 8, 0, 8).</summary>
        public float ExhaustX = 22.8f, ExhaustY = 14.3f, ExhaustZ = 4.4f;
        /// <summary>Times the smoke of a healthy engine.</summary>
        public float Smoke = 1;
        public FuelSpec Fuel = new FuelSpec();
        /// <summary>Engine sound set (0.303). The defaults are the first (synthesised two-stroke) dirt bike's; every vehicle file sets its own.</summary>
        public EngineSpec Engine = new EngineSpec();

        static readonly Dictionary<string, VehicleProfile> cache = new Dictionary<string, VehicleProfile>();
        static readonly object cacheLock = new object();

        /// <summary>The profile of an entity type (cached by its code; the default for a type without "vehicle").</summary>
        public static VehicleProfile For(EntityProperties props, ILogger log = null)
        {
            if (props == null) return Default;
            string key = props.Code?.ToString() ?? "";
            lock (cacheLock)
            {
                if (cache.TryGetValue(key, out VehicleProfile p)) return p;
                p = Parse(props.Attributes?["vehicle"], key, log);
                cache[key] = p;
                return p;
            }
        }

        static VehicleProfile Parse(JsonObject v, string code, ILogger log)
        {
            if (v == null || !v.Exists) return Default;
            var p = new VehicleProfile();
            ReadFields(v["scale"], p.scale, code, log);
            ReadFields(v["set"], p.set, code, log);
            p.WheelRadius = v["wheelRadius"].AsFloat(p.WheelRadius);
            p.WheelRadiusFront = v["wheelRadiusFront"].AsFloat(p.WheelRadius);
            p.Tractor = v["tractor"].AsBool(false);
            p.Implement = ImplementSpec.Read(v["implement"], code, log);
            JsonObject su = v["suspension"];
            p.SuspensionFront = su["front"].AsFloat(0); p.SuspensionRear = su["rear"].AsFloat(0);
            JsonObject tr = v["track"];
            p.TrackFront = tr["front"].AsFloat(float.NaN); p.TrackRear = tr["rear"].AsFloat(float.NaN);
            p.TreadFront = v["tread"]["front"].AsFloat(0); p.TreadRear = v["tread"]["rear"].AsFloat(0);
            p.CrawlerPitch = Math.Max(0, v["crawler"]["pitch"].AsFloat(0));
            p.Surfaces = ReadSurfaces(v["surfaces"], code, log);
            p.Dozer = DozerSpec.Read(v["dozer"]);
            p.Tow = TowSpec.Read(v["tow"]);
            p.Trailer = TrailerSpec.Read(v["trailer"]);
            p.Bunk = BunkSpec.Read(v["bunk"]);
            p.Rack = RackSpec.Read(v["rack"], code, log);
            p.Lights = LightSpec.Read(v["lights"], code, log);
            JsonObject ex = v["exhaust"];
            if (ex.Exists)
            {
                p.ExhaustX = ex["x"].AsFloat(p.ExhaustX);
                p.ExhaustY = ex["y"].AsFloat(p.ExhaustY);
                p.ExhaustZ = ex["z"].AsFloat(p.ExhaustZ);
            }
            p.Engine = ReadEngine(v["engine"], code, log);
            p.Smoke = Math.Max(0, v["smoke"].AsFloat(1));
            p.Fuel = FuelSpec.Read(v["fuel"]);
            p.Electric = v["electric"].AsBool(p.Engine.Electric);
            p.Camera = CameraSpec.Read(v["camera"]);
            p.Storage = StorageSpec.Read(v["storage"], code, log);
            return p;
        }

        static SurfaceProps?[] ReadSurfaces(JsonObject o, string code, ILogger log)
        {
            if (o == null || !o.Exists || !(o.Token is JObject jo)) return null;
            var rows = new SurfaceProps?[Enum.GetValues(typeof(SurfaceKind)).Length];
            foreach (KeyValuePair<string, JToken> kv in jo)
            {
                if (!Enum.TryParse(kv.Key, true, out SurfaceKind kind) || !Enum.IsDefined(typeof(SurfaceKind), kind))
                {
                    log?.Warning("[modernvehicles] {0}: vehicle.surfaces has no surface '{1}'; ignored.", code, kv.Key);
                    continue;
                }
                JsonObject r = o[kv.Key];
                SurfaceProps s = SurfaceMaterials.RowOf(kind);
                s.Grip = r["grip"].AsFloat(s.Grip); s.Drag = r["drag"].AsFloat(s.Drag);
                s.Sink = r["sink"].AsFloat(s.Sink); s.Roughness = r["roughness"].AsFloat(s.Roughness);
                rows[(int)kind] = s;
            }
            return rows;
        }

        static EngineSpec ReadEngine(JsonObject e, string code, ILogger log)
        {
            var s = new EngineSpec();
            if (e == null || !e.Exists) return s;
            try
            {
                s.Sounds = e["sounds"].AsString(s.Sounds);
                if (!s.Sounds.EndsWith("/")) s.Sounds += "/";
                s.IdleRpm = e["idle"].AsFloat(s.IdleRpm);
                s.Stroke = e["stroke"].AsInt(s.Stroke);
                s.RedlineRpm = e["redline"].AsFloat(s.RedlineRpm);
                s.OnRpm = e["on"].AsArray<float>(s.OnRpm);
                s.OffRpm = e["off"].AsArray<float>(s.OffRpm);
                s.Gears = e["gears"].AsArray<float>(s.Gears);
                s.ShiftTime = e["shiftTime"].AsFloat(s.ShiftTime);
                s.PopRate = e["popRate"].AsFloat(s.PopRate);
                s.Pops = e["pops"].AsInt(s.Pops);
                s.StartTime = e["startTime"].AsFloat(s.StartTime);
                s.SoundRedline = e["soundRedline"].AsFloat(s.SoundRedline);
                s.Crossfade = e["crossfade"].AsFloat(s.Crossfade);
                s.XfadeOn = e["xfadeOn"].AsArray<float>(s.XfadeOn);
                s.XfadeOff = e["xfadeOff"].AsArray<float>(s.XfadeOff);
                s.XfadeOnRatio = e["xfadeOnRatio"].AsArray<float>(s.XfadeOnRatio);
                s.XfadeOffRatio = e["xfadeOffRatio"].AsArray<float>(s.XfadeOffRatio);
                s.XfadeLoad = e["xfadeLoad"].AsArray<float>(s.XfadeLoad);
                s.XfadeLoadRatio = e["xfadeLoadRatio"].AsArray<float>(s.XfadeLoadRatio);
                s.Starts = e["starts"].AsInt(s.Starts);
                s.Cvt = e["cvt"].AsBool(s.Cvt);
                s.Lug = e["lug"].AsFloat(s.Lug);
                s.Electric = e["electric"].AsBool(s.Electric);
                s.BlowOff = e["blowOff"].AsFloat(s.BlowOff);
                s.Validate();
                return s;
            }
            catch (Exception ex)
            {
                log?.Warning("[modernvehicles] {0}: bad engine sound block ({1}); using the dirt bike engine.", code, ex.Message);
                return new EngineSpec();
            }
        }

        static void ReadFields(JsonObject o, List<(FieldInfo, float)> into, string code, ILogger log)
        {
            if (o == null || !o.Exists || !(o.Token is JObject jo)) return;
            foreach (KeyValuePair<string, JToken> kv in jo)
            {
                FieldInfo f = typeof(SimTuning).GetField(kv.Key, BindingFlags.Public | BindingFlags.Instance);
                if (f == null || f.FieldType != typeof(float) || (kv.Value.Type != JTokenType.Float && kv.Value.Type != JTokenType.Integer))
                {
                    log?.Warning("[modernvehicles] {0}: vehicle tuning key '{1}' is not a number field of the ride model; ignored.", code, kv.Key);
                    continue;
                }
                into.Add((f, kv.Value.Value<float>()));
            }
        }

        /// <summary>Applies the profile on top of the config values already in <paramref name="t"/>.</summary>
        public void Apply(SimTuning t)
        {
            foreach (var (f, v) in scale) f.SetValue(t, (float)f.GetValue(t) * v);
            foreach (var (f, v) in set) f.SetValue(t, v);
            t.Surfaces = Surfaces;
            if (Trailer != null)
            {
                // a trailer has no ride model; its size is what placing one looks at (ItemDirtBike)
                t.NoseOffset = Trailer.Length; t.TailOffset = -Trailer.Tail;
                t.FootprintHalfWidth = Trailer.HalfWidth; t.ChassisHeight = Trailer.Height;
            }
            // keep the invariants the config clamps guarantee
            if (t.JumpMaxVelocity < t.JumpMinVelocity) t.JumpMaxVelocity = t.JumpMinVelocity;
            if (t.MomentumStepHeight < t.StepHeight) t.MomentumStepHeight = t.StepHeight;
        }

        /// <summary>For tests: drops the cache (assets reloaded).</summary>
        public static void ClearCache() { lock (cacheLock) cache.Clear(); }
    }

    /// <summary>
    /// Chase camera offsets of a vehicle type in blocks, added to the player's own camera settings (a bigger vehicle wants
    /// the camera further back and the look-at point higher; the bikes and the quad use none).
    /// </summary>
    public sealed class CameraSpec
    {
        public float Distance, Height, LookUp, LookAhead;
        /// <summary>Closest the camera is pulled in by terrain behind the vehicle (it must stay out of the body and the roof).</summary>
        public float MinDistance = 2.5f;

        public static CameraSpec Read(JsonObject c)
        {
            var s = new CameraSpec();
            if (c == null || !c.Exists) return s;
            s.Distance = c["distance"].AsFloat(0);
            s.Height = c["height"].AsFloat(0);
            s.LookUp = c["lookUp"].AsFloat(0);
            s.LookAhead = c["lookAhead"].AsFloat(0);
            s.MinDistance = Math.Max(1.5f, c["minDistance"].AsFloat(s.MinDistance));
            return s;
        }
    }

    /// <summary>The tow ball of a vehicle type: where it is (blocks in vehicle space: forward, up) and which trailers fit.</summary>
    public sealed class TowSpec
    {
        public float Fwd, Up;
        /// <summary>The heaviest trailer class it takes: 1 = the light ones (utility, tool, sleeper), 2 = also the cargo trailer,
        /// 3 = also the travel trailer (the pickup), 4 = also the farm implements (the tractor).</summary>
        public int Class;

        public static TowSpec Read(JsonObject c)
        {
            if (c == null || !c.Exists) return null;
            return new TowSpec { Fwd = (8 - c["x"].AsFloat(24)) / 16f, Up = c["y"].AsFloat(6) / 16f, Class = c["class"].AsInt(1) };
        }
    }

    /// <summary>What makes an entity type a trailer (EntityTrailer). The origin of its model (x = 8) is the axle. Blocks.</summary>
    public sealed class TrailerSpec
    {
        /// <summary>The smallest tow ball it needs.</summary>
        public int Class = 1;
        /// <summary>Axle to coupler.</summary>
        public float Length = 1.85f;
        public float CouplerHeight = 0.375f;
        /// <summary>Shares of the vehicle's top speed, engine force and jump that are left while it pulls this.</summary>
        public float Speed = 1, Power = 1, Jump = 1;
        public float HalfWidth = 0.75f, Tail = 0.85f, Height = 1.15f;
        /// <summary>The travel trailer: unhitched it turns into blocks one can walk into (TravelPark).</summary>
        public bool Parks;

        public static TrailerSpec Read(JsonObject c)
        {
            if (c == null || !c.Exists) return null;
            var s = new TrailerSpec();
            s.Class = c["class"].AsInt(s.Class);
            s.Length = Math.Max(0.5f, c["length"].AsFloat(s.Length));
            s.CouplerHeight = c["couplerHeight"].AsFloat(s.CouplerHeight);
            // shares of what the vehicle keeps: 0 or less (or NaN) would stop it dead or turn the sim into NaN
            s.Speed = Share(c["speed"].AsFloat(s.Speed)); s.Power = Share(c["power"].AsFloat(s.Power)); s.Jump = Share(c["jump"].AsFloat(s.Jump));
            s.Parks = c["parks"].AsBool(false);
            s.HalfWidth = c["halfWidth"].AsFloat(s.HalfWidth); s.Tail = c["tail"].AsFloat(s.Tail); s.Height = c["height"].AsFloat(s.Height);
            return s;
        }

        static float Share(float v) => v >= 0.05f && v <= 1.5f ? v : v > 1.5f ? 1.5f : v >= 0 ? 0.05f : 1f;
    }

    /// <summary>The bed of a sleeper trailer. Boxes and points in model pixels as in <see cref="StorageSpec"/>.</summary>
    public sealed class BunkSpec
    {
        /// <summary>As a bed block's sleepEfficiency (hay 0.58, wood 0.71, aged wood 0.79).</summary>
        public float Efficiency = 0.70833333f;
        /// <summary>Where the origin of the lying player goes (towards the feet of the game's lying pose, on the mattress): forward, up, left, blocks.</summary>
        public float Forward, Up, Left;
        /// <summary>The sleeper's eyes from there.</summary>
        public float EyeForward = 1.2f, EyeUp = 0.28f, EyeLeft;
        /// <summary>The cabin, which is what one clicks to lie down: forward, up, left.</summary>
        public float Fwd0, Fwd1, Up0, Up1, Left0, Left1;

        public static BunkSpec Read(JsonObject c)
        {
            if (c == null || !c.Exists) return null;
            JsonObject b = c["box"], m = c["lie"];
            var s = new BunkSpec();
            s.Efficiency = c["efficiency"].AsFloat(s.Efficiency);
            s.Forward = (8 - m["x"].AsFloat(8)) / 16f;
            s.Up = m["y"].AsFloat(12) / 16f;
            s.Left = (m["z"].AsFloat(8) - 8) / 16f;
            s.EyeForward = c["eye"]["forward"].AsFloat(s.EyeForward);
            s.EyeUp = c["eye"]["up"].AsFloat(s.EyeUp);
            s.EyeLeft = -s.Left;   // in the middle
            float x1 = b["x1"].AsFloat(), x2 = b["x2"].AsFloat(), y1 = b["y1"].AsFloat(), y2 = b["y2"].AsFloat(), z1 = b["z1"].AsFloat(), z2 = b["z2"].AsFloat();
            s.Fwd0 = (8 - Math.Max(x1, x2)) / 16f; s.Fwd1 = (8 - Math.Min(x1, x2)) / 16f;
            s.Up0 = Math.Min(y1, y2) / 16f; s.Up1 = Math.Max(y1, y2) / 16f;
            s.Left0 = (Math.Min(z1, z2) - 8) / 16f; s.Left1 = (Math.Max(z1, z2) - 8) / 16f;
            return s;
        }
    }

    /// <summary>
    /// Cargo space of a vehicle type: number of slots, lang key of the dialog title, and the part of the model that opens it
    /// on right click (a box in model pixels: x towards the rear, y up from the wheel line, z towards the left; the model
    /// centre is 8, 0, 8).
    /// </summary>
    public sealed class StorageSpec
    {
        /// <summary>So many more slots lie on the bed of a sleeper trailer (the last ones): with something in them nobody can sleep in it.</summary>
        public int BedSlots;
        /// <summary>The model has a lid that opens with the dialog (joint "hatch").</summary>
        public bool Lid;
        public int TotalSlots => Slots + BedSlots;
        public const int MaxSlots = 128;
        public int Slots;
        public string Title = "modernvehicles:storage-title";
        /// <summary>The only thing it takes ("seeds", "fertilizer", "drygrass"); null = anything (FieldWorker.Accepts).</summary>
        public string Accepts;
        /// <summary>The box in vehicle space, blocks: forward, up, left.</summary>
        public float Fwd0, Fwd1, Up0, Up1, Left0, Left1;

        public static StorageSpec Read(JsonObject c, string code, ILogger log)
        {
            if (c == null || !c.Exists) return null;
            int slots = c["slots"].AsInt(0);
            JsonObject b = c["box"];
            if (slots <= 0 || slots > MaxSlots || !b.Exists)
            {
                log?.Warning("[modernvehicles] {0}: vehicle.storage needs slots (1-{1}) and a box; no storage.", code, MaxSlots);
                return null;
            }
            float x1 = b["x1"].AsFloat(), x2 = b["x2"].AsFloat(), y1 = b["y1"].AsFloat(), y2 = b["y2"].AsFloat(), z1 = b["z1"].AsFloat(), z2 = b["z2"].AsFloat();
            return new StorageSpec
            {
                Slots = slots,
                BedSlots = Math.Max(0, Math.Min(c["bedSlots"].AsInt(0), MaxSlots - slots)),
                Lid = c["lid"].AsBool(false),
                Accepts = c["accepts"].AsString(null),
                Title = c["title"].AsString("modernvehicles:storage-title"),
                Fwd0 = (8 - Math.Max(x1, x2)) / 16f, Fwd1 = (8 - Math.Min(x1, x2)) / 16f,
                Up0 = Math.Min(y1, y2) / 16f, Up1 = Math.Max(y1, y2) / 16f,
                Left0 = (Math.Min(z1, z2) - 8) / 16f, Left1 = (Math.Max(z1, z2) - 8) / 16f,
            };
        }
    }
}
