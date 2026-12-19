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
    ///     scale: { MaxSpeed: 1.25, ... },      // multipliers on the server's dirtbike.json values (SimTuning field names)
    ///     set:   { WheelFront: 0.92, ... },    // absolute SimTuning values (geometry, suspension, model constants)
    ///     wheelRadius: 0.4,                    // drawn tyre radius, blocks (wheel spin, lean pivot)
    ///     suspension: { front: 4.5, rear: 5 }, // travel of the model's wheels each way from ride height, model pixels (the
    ///                                          // number the shape's susp* animations were made with); missing = rigid wheels
    ///     track: { front: 12, rear: 12 },      // wheel centre to centre line, model pixels (default: read from the model)
    ///     lights: { ... },                     // headlights, see LightSpec
    ///     electric: true,                      // no exhaust (default: the engine block's electric flag)
    ///     camera: { distance: 1.2, height: 0.5, lookUp: 0.3, lookAhead: 0, minDistance: 3.4 },  // chase camera, see CameraSpec
    ///     storage: { slots: 16, title: "dirtbike:storage-utv", box: { x1, y1, z1, x2, y2, z2 } },  // see StorageSpec
    ///     exhaust: { x: 22.8, y: 14.3, z: 4.4 },  // muffler tip in model pixels (exhaust puffs)
    ///     engine: { sounds: "dirtbike:sounds/engine/dirtbike/", idle: 1750, redline: 11800,
    ///               on: [...], off: [...], gears: [...], shiftTime, popRate, pops, starts, startTime, crossfade, xfadeOn, xfadeOff,
    ///               xfadeOnRatio, xfadeOffRatio, xfadeLoad, xfadeLoadRatio, cvt, electric, blowOff }   (see EngineSpec)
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
        /// <summary>Wheel travel each way from ride height, model pixels (0 = rigid wheels).</summary>
        public float SuspensionFront, SuspensionRear;
        /// <summary>Wheel centre to centre line, model pixels (0 = from the model).</summary>
        public float TrackFront, TrackRear;
        public LightSpec Lights = new LightSpec();
        /// <summary>Battery electric: no exhaust smoke, no fuel smell.</summary>
        public bool Electric;
        /// <summary>How the chase camera frames this vehicle, on top of the player's camera settings.</summary>
        public CameraSpec Camera = new CameraSpec();
        /// <summary>The cargo space, null when the vehicle has none.</summary>
        public StorageSpec Storage;
        /// <summary>Muffler tip, model pixels (x towards the rear, y up, z towards the left; the model centre is 8, 0, 8).</summary>
        public float ExhaustX = 22.8f, ExhaustY = 14.3f, ExhaustZ = 4.4f;
        /// <summary>Engine sound set (0.303); the default is the dirt bike's.</summary>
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
            JsonObject su = v["suspension"];
            p.SuspensionFront = su["front"].AsFloat(0); p.SuspensionRear = su["rear"].AsFloat(0);
            JsonObject tr = v["track"];
            p.TrackFront = tr["front"].AsFloat(0); p.TrackRear = tr["rear"].AsFloat(0);
            p.Lights = LightSpec.Read(v["lights"], code, log);
            JsonObject ex = v["exhaust"];
            if (ex.Exists)
            {
                p.ExhaustX = ex["x"].AsFloat(p.ExhaustX);
                p.ExhaustY = ex["y"].AsFloat(p.ExhaustY);
                p.ExhaustZ = ex["z"].AsFloat(p.ExhaustZ);
            }
            p.Engine = ReadEngine(v["engine"], code, log);
            p.Electric = v["electric"].AsBool(p.Engine.Electric);
            p.Camera = CameraSpec.Read(v["camera"]);
            p.Storage = StorageSpec.Read(v["storage"], code, log);
            return p;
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
                s.Electric = e["electric"].AsBool(s.Electric);
                s.BlowOff = e["blowOff"].AsFloat(s.BlowOff);
                s.Validate();
                return s;
            }
            catch (Exception ex)
            {
                log?.Warning("[dirtbike] {0}: bad engine sound block ({1}); using the dirt bike engine.", code, ex.Message);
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
                    log?.Warning("[dirtbike] {0}: vehicle tuning key '{1}' is not a number field of the ride model; ignored.", code, kv.Key);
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

    /// <summary>
    /// Cargo space of a vehicle type: number of slots, lang key of the dialog title, and the part of the model that opens it
    /// on right click (a box in model pixels: x towards the rear, y up from the wheel line, z towards the left; the model
    /// centre is 8, 0, 8).
    /// </summary>
    public sealed class StorageSpec
    {
        public const int MaxSlots = 128;
        public int Slots;
        public string Title = "dirtbike:storage-title";
        /// <summary>The box in vehicle space, blocks: forward, up, left.</summary>
        public float Fwd0, Fwd1, Up0, Up1, Left0, Left1;

        public static StorageSpec Read(JsonObject c, string code, ILogger log)
        {
            if (c == null || !c.Exists) return null;
            int slots = c["slots"].AsInt(0);
            JsonObject b = c["box"];
            if (slots <= 0 || slots > MaxSlots || !b.Exists)
            {
                log?.Warning("[dirtbike] {0}: vehicle.storage needs slots (1-{1}) and a box; no storage.", code, MaxSlots);
                return null;
            }
            float x1 = b["x1"].AsFloat(), x2 = b["x2"].AsFloat(), y1 = b["y1"].AsFloat(), y2 = b["y2"].AsFloat(), z1 = b["z1"].AsFloat(), z2 = b["z2"].AsFloat();
            return new StorageSpec
            {
                Slots = slots,
                Title = c["title"].AsString("dirtbike:storage-title"),
                Fwd0 = (8 - Math.Max(x1, x2)) / 16f, Fwd1 = (8 - Math.Min(x1, x2)) / 16f,
                Up0 = Math.Min(y1, y2) / 16f, Up1 = Math.Max(y1, y2) / 16f,
                Left0 = (Math.Min(z1, z2) - 8) / 16f, Left1 = (Math.Max(z1, z2) - 8) / 16f,
            };
        }
    }
}
