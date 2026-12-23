using System;
using System.Collections.Generic;
using DirtBike.Sim;
using ProtoBuf;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// Headlights of a vehicle type, read from the entity json (every key is optional):
    /// <code>
    /// vehicle: { lights: {
    ///     enabled: true,
    ///     x: -6, y: 17, z: 8,   // centre of the lamps, model pixels (default: the middle of the model's LightsOn group)
    ///     color: "#ffd9a0",     // light on the ground (bikes: warm halogen; LED: "#e6efff")
    ///     near: 4.5, far: 11,   // distance of the two light pools ahead of the lamps, blocks
    ///     nearRange: 8, range: 13   // radius of the near / far pool, blocks; also its brightness (the game ties the two)
    /// } }
    /// </code>
    /// </summary>
    public sealed class LightSpec
    {
        public bool Enabled = true;
        public float X = float.NaN, Y = float.NaN, Z = float.NaN;
        /// <summary>Red, green, blue, length 1.</summary>
        public Vec3f Color = Unit(1f, 0.85f, 0.63f);
        public float Near = 4.5f, Far = 11f, NearRange = 8f, Range = 13f;

        internal static LightSpec Read(JsonObject j, string code, ILogger log)
        {
            var s = new LightSpec();
            if (j == null || !j.Exists) return s;
            s.Enabled = j["enabled"].AsBool(true);
            s.X = j["x"].AsFloat(float.NaN); s.Y = j["y"].AsFloat(float.NaN); s.Z = j["z"].AsFloat(float.NaN);
            s.Near = GameMath.Clamp(j["near"].AsFloat(s.Near), 1, 20);
            s.Far = GameMath.Clamp(j["far"].AsFloat(s.Far), s.Near, 30);
            // the shader caps a range at 25 and takes 50 and more for lightning
            s.NearRange = GameMath.Clamp(j["nearRange"].AsFloat(s.NearRange), 1, 24);
            s.Range = GameMath.Clamp(j["range"].AsFloat(s.Range), 1, 24);
            string hex = j["color"].AsString();
            if (hex != null)
            {
                try { double[] c = ColorUtil.Hex2Doubles(hex); s.Color = Unit((float)c[0], (float)c[1], (float)c[2]); }
                catch (Exception) { log?.Warning("[modernvehicles] {0}: vehicle.lights.color '{1}' is not a #rrggbb colour; ignored.", code, hex); }
            }
            return s;
        }

        static Vec3f Unit(float r, float g, float b)
        {
            float l = (float)Math.Sqrt(r * r + g * g + b * b);
            return l < 0.01f ? new Vec3f(0.577f, 0.577f, 0.577f) : new Vec3f(r / l, g / l, b / l);
        }
    }

    public enum LightMode { Auto = 0, On = 1, Off = 2 }

    /// <summary>Driver's client -> server: the light switch of the vehicle was turned.</summary>
    [ProtoContract]
    public class LightModeMsg
    {
        [ProtoMember(1)] public long BikeId;
        [ProtoMember(2)] public int Mode;
    }

    /// <summary>
    /// Lamps of all vehicles on this client: decides which are lit (switch, darkness, driver, water) and throws light on the
    /// ground for the nearest ones.
    ///
    /// The game's dynamic lights are spheres without a direction or shadows, and only the first maxDynamicLights (default 10,
    /// entities carrying a light come first) reach the shaders, so a headlight is two pools on the ground ahead: a small one
    /// near the wheel and a large one further out. They follow heading and pitch, stop in front of walls and hillsides (ray
    /// march) and stay a little above the ground. Far vehicles get one pool, very far ones none (their lenses still glow).
    ///
    /// A Before-stage renderer at 0.05: after the camera (0.0), before the game collects the lights (SystemRenderPlayerEffects,
    /// 0.1). Remote vehicles get this frame's estimate here (FrameUpdate), so EntityDirtBike.Pose is the pose this frame is drawn
    /// with and the light does not trail the vehicle. It
    /// also runs for vehicles behind the camera, whose light may well be in view.
    /// </summary>
    public sealed class VehicleLights : IRenderer
    {
        /// <summary>Watched attribute of the vehicle entity: the switch (<see cref="LightMode"/>), set by the server.</summary>
        public const string ModeAttribute = "dirtbikeLights";
        public const string HotkeyCode = "dirtbikelights";

        /// <summary>Light level (0..22 sun x daylight, 0..31 lamps) at which "auto" turns the lights on / off again.</summary>
        const int DarkLevel = 11, BrightLevel = 14;
        const double TwoPoolDistance = 28, OnePoolDistance = 90, BrakePoolDistance = 20;
        const float BrakeRange = 3.6f;
        static readonly Vec3f BrakeColor = new Vec3f(0.995f, 0.08f, 0.04f);

        internal sealed class Pool : IPointLight
        {
            public Vec3f Color { get; } = new Vec3f();
            public Vec3d Pos { get; } = new Vec3d();
            public float Fade;
            public bool Added;
        }

        /// <summary>The lamps of one vehicle. The renderer reads Headlights and Brake for the lenses.</summary>
        public sealed class Lamps
        {
            internal readonly EntityDirtBike Bike;
            /// <summary>The lenses are lit.</summary>
            public bool Headlights, Brake;

            internal Lamps(EntityDirtBike bike) { Bike = bike; }

            internal readonly Pool NearPool = new Pool(), FarPool = new Pool(), BrakePool = new Pool();
            internal bool Dark, Submerged, Placed;
            internal int DarkVotes;
            internal float SampleIn, MarchIn;
            internal double Distance2;
            // beam: distance ahead of the lamp and height relative to it, current and wanted
            internal double NearD, NearH, FarD, FarH, NearDT, NearHT, FarDT, FarHT;
            // brake estimate of vehicles simulated elsewhere
            internal float PrevSpeed, Decel, BrakeHold;
        }

        readonly ICoreClientAPI capi;
        readonly DirtBikeModSystem modSys;
        readonly List<Lamps> all = new List<Lamps>();
        readonly List<Lamps> lit = new List<Lamps>();
        VoxelTerrain terrain;
        readonly BlockPos tmpPos = new BlockPos(0, 0, 0, 0);

        public double RenderOrder => 0.05;
        public int RenderRange => 9999;

        public VehicleLights(ICoreClientAPI capi, DirtBikeModSystem modSys)
        {
            this.capi = capi;
            this.modSys = modSys;
        }

        // ================================================================== vehicles, switch

        internal Lamps Register(EntityDirtBike bike)
        {
            var l = new Lamps(bike);
            all.Add(l);
            return l;
        }

        internal void Unregister(Lamps l)
        {
            if (l == null) return;
            Release(l);
            all.Remove(l);
        }

        public static LightMode ModeOf(EntityDirtBike bike)
        {
            int m = bike.WatchedAttributes.GetInt(ModeAttribute, 0);
            return m < 0 || m > 2 ? LightMode.Auto : (LightMode)m;
        }

        /// <summary>The light key: auto -> on -> off for the vehicle the local player drives. False (key not used) otherwise.</summary>
        public bool CycleMode()
        {
            IMountableSeat seat = capi.World?.Player?.Entity?.MountedOn;
            if (seat == null || !seat.CanControl || !(seat.Entity is EntityDirtBike bike) || !bike.Profile.Lights.Enabled) return false;
            int next = ((int)ModeOf(bike) + 1) % 3;
            bike.WatchedAttributes.SetInt(ModeAttribute, next); // at once here; the server's copy follows and reaches everybody
            modSys.SendLightMode(bike.EntityId, next);
            capi.World.PlaySoundAt(new AssetLocation("game:sounds/toggleswitch"), capi.World.Player.Entity, null, true, 8, 0.6f);
            capi.ShowChatMessage(Lang.Get(next == 0 ? "modernvehicles:lights-auto" : next == 1 ? "modernvehicles:lights-on" : "modernvehicles:lights-off"));
            return true;
        }

        /// <summary>Server: applies the switch if the sender drives that vehicle.</summary>
        public static bool ApplyOnServer(IWorldAccessor world, EntityAgent sender, LightModeMsg msg)
        {
            if (msg == null || msg.Mode < 0 || msg.Mode > 2) return false;
            IMountableSeat seat = sender?.MountedOn;
            if (seat == null || !seat.CanControl || !(seat.Entity is EntityDirtBike bike) || bike.EntityId != msg.BikeId) return false;
            if (bike.WatchedAttributes.GetInt(ModeAttribute, 0) != msg.Mode) bike.WatchedAttributes.SetInt(ModeAttribute, msg.Mode);
            return true;
        }

        // ================================================================== per frame

        public void OnRenderFrame(float dt, EnumRenderStage stage)
        {
            EntityPlayer self = capi.World?.Player?.Entity;
            if (self == null || capi.IsGamePaused || !(dt > 0)) return;
            dt = Math.Min(dt, 0.25f);
            // (made here: the world's block accessor need not exist yet when the mod starts)
            // ReachUp / WallClearance 0: "wall" then means exactly "this height is inside a solid"
            terrain ??= new VoxelTerrain(capi.World) { AllowWater = false, PassThroughLeaves = true, ReachUp = 0, WallClearance = 0, KeepTicks = 30 };
            terrain.BeginTick();

            lit.Clear();
            Vec3d cam = self.CameraPos;
            foreach (Lamps l in all)
            {
                EntityPos p = l.Bike.Pos;
                double dx = p.X - cam.X, dy = p.InternalY - cam.Y, dz = p.Z - cam.Z;
                // the vehicle we sit on always comes first
                l.Distance2 = self.MountedOn?.Entity == l.Bike ? 0 : dx * dx + dy * dy + dz * dz;
                // somebody else's vehicle: its estimate of this frame is made in the renderer's BeforeRender, which comes
                // after this; made here instead (once a frame, the renderer then finds it done), the light keeps up with it
                if (!l.Bike.SimDriven) l.Bike.FrameUpdate(dt);
                UpdateState(l, l.Bike.Pose, dt);
                if (l.Headlights || l.NearPool.Added || l.FarPool.Added || l.BrakePool.Added) lit.Add(l);
            }
            if (lit.Count == 0) return;
            lit.Sort(Nearest);

            // leave a few of the player's dynamic lights to torches and lightning
            int max = capi.Settings.Int["maxDynamicLights"];
            int budget = !modSys.Config.DynamicLights ? 0 : max <= 3 ? max : Math.Min(8, max - 3);
            foreach (Lamps l in lit)
            {
                int want = !l.Headlights ? 0 : l.Distance2 < TwoPoolDistance * TwoPoolDistance ? 2 : l.Distance2 < OnePoolDistance * OnePoolDistance ? 1 : 0;
                int use = Math.Min(want, budget);
                budget -= use;
                bool brake = l.Brake && l.Headlights && l.Distance2 < BrakePoolDistance * BrakePoolDistance && budget > 0;
                if (brake) budget--;
                PlacePools(l, use, brake, dt);
            }
        }

        static readonly Comparison<Lamps> Nearest = (a, b) => a.Distance2.CompareTo(b.Distance2);

        static float Exp1(float dt, float rate) => 1f - (float)Math.Exp(-dt * rate);

        void UpdateState(Lamps l, BikePose pose, float dt)
        {
            EntityDirtBike bike = l.Bike;
            bool occupied = bike.Rider != null;
            l.Brake = occupied && UpdateBrake(l, pose, dt);
            if (!occupied || !bike.Profile.Lights.Enabled || bike.Rig == null)
            {
                l.Headlights = false;
                l.SampleIn = 0; // look again at once when somebody gets on
                l.DarkVotes = -1;
                return;
            }

            l.SampleIn -= dt;
            if (l.SampleIn <= 0)
            {
                l.SampleIn = 0.25f;
                Vec3f h = bike.Rig.HeadLamp;
                pose.BodyPoint(h.X, h.Y, h.Z, out double x, out double y, out double z);
                tmpPos.SetDimension(bike.Pos.Dimension);
                tmpPos.Set((int)Math.Floor(x), (int)Math.Floor(y), (int)Math.Floor(z));
                Block fluid = capi.World.BlockAccessor.GetBlock(tmpPos, BlockLayersAccess.Fluid);
                l.Submerged = fluid != null && fluid.IsLiquid() && y < tmpPos.Y + Math.Max(1, fluid.LiquidLevel) / 8.0;

                // over the middle of the vehicle: the lamp itself is inside the block ahead when it stands against a wall
                tmpPos.Set((int)Math.Floor(pose.X), (int)Math.Floor(pose.BaseY + 1.2), (int)Math.Floor(pose.Z));
                int level = capi.World.BlockAccessor.GetLightLevel(tmpPos, EnumLightLevelType.MaxTimeOfDayLight);
                // two thresholds, and a moment in the dark / two seconds in the light: no flicker under trees or past lanterns
                if (l.DarkVotes < 0) { l.Dark = level <= DarkLevel + 1; l.DarkVotes = 0; }
                else if (l.Dark ? level >= BrightLevel : level <= DarkLevel)
                {
                    if (++l.DarkVotes >= (l.Dark ? 8 : 2)) { l.Dark = !l.Dark; l.DarkVotes = 0; }
                }
                else l.DarkVotes = 0;
            }

            LightMode mode = ModeOf(bike);
            l.Headlights = (mode == LightMode.On || mode == LightMode.Auto && l.Dark) && !l.Submerged && !pose.InDeepWater;
        }

        /// <summary>Simulated here: the control itself. Otherwise: slowing down much harder than a rolling vehicle would.</summary>
        static bool UpdateBrake(Lamps l, BikePose pose, float dt)
        {
            var phys = l.Bike.Physics;
            if (phys == null) return false;
            float v = Math.Abs(pose.Speed);
            if (phys.LocallySimulated && phys.HasLiveSim)
            {
                l.PrevSpeed = v; l.Decel = 0; l.BrakeHold = 0;
                return pose.Braking;
            }
            float a = (l.PrevSpeed - v) / dt;
            l.PrevSpeed = v;
            if (Math.Abs(a) > 150) a = 0; // a resync or a wall, not a brake
            l.Decel += (a - l.Decel) * Exp1(dt, 8f);
            SimTuning t = phys.Tuning;
            float rolling = t.CoastDeceleration + t.CoastDrag * v;
            if (!pose.Airborne && v > 0.7f && l.Decel > rolling + 0.35f * t.BrakeDeceleration) l.BrakeHold = 0.25f;
            else if (l.BrakeHold > 0) l.BrakeHold -= dt;
            return l.BrakeHold > 0;
        }

        // ================================================================== light on the ground

        void PlacePools(Lamps l, int pools, bool brake, float dt)
        {
            float k = Exp1(dt, 14f);
            Fade(l.NearPool, pools > 1, k);
            Fade(l.FarPool, pools > 0, k);
            Fade(l.BrakePool, brake, k);

            VehicleRig rig = l.Bike.Rig;
            if (rig == null) { Release(l); return; }
            BikePose pose = l.Bike.Pose;
            LightSpec spec = l.Bike.Profile.Lights;
            double dimY = l.Bike.Pos.InternalY - l.Bike.Pos.Y;

            if (l.NearPool.Added || l.FarPool.Added)
            {
                pose.BodyPoint(rig.HeadLamp.X, rig.HeadLamp.Y, rig.HeadLamp.Z, out double x, out double y, out double z);
                double fx = Math.Sin(pose.Yaw), fz = Math.Cos(pose.Yaw);
                // one pool alone stands for both
                double far = pools == 1 ? 0.75 * spec.Far : spec.Far;
                l.MarchIn -= dt;
                if (l.MarchIn <= 0 || !l.Placed)
                {
                    l.MarchIn = 0.06f;
                    terrain.Dimension = l.Bike.Pos.Dimension;
                    March(l, x, y, z, fx, fz, pose.BodyPitch, spec.Near, far);
                }
                double m = l.Placed ? Exp1(dt, 12f) : 1;
                l.Placed = true;
                l.NearD += (l.NearDT - l.NearD) * m; l.NearH += (l.NearHT - l.NearH) * m;
                l.FarD += (l.FarDT - l.FarD) * m; l.FarH += (l.FarHT - l.FarH) * m;
                Set(l.NearPool, x + fx * l.NearD, y + l.NearH + dimY, z + fz * l.NearD, spec.Color, spec.NearRange);
                Set(l.FarPool, x + fx * l.FarD, y + l.FarH + dimY, z + fz * l.FarD, spec.Color, spec.Range);
            }
            else l.Placed = false;

            if (l.BrakePool.Added)
            {
                pose.BodyPoint(rig.BrakeLamp.X + 0.5f, rig.BrakeLamp.Y, rig.BrakeLamp.Z, out double x, out double y, out double z);
                Set(l.BrakePool, x, y + dimY, z, BrakeColor, BrakeRange);
            }
        }

        /// <summary>Follows the beam from the lamp to the first solid and puts the pools on it, a little above the ground.</summary>
        void March(Lamps l, double x, double y, double z, double fx, double fz, double pitch, double near, double far)
        {
            double slope = Math.Tan(GameMath.Clamp(pitch - 0.07, -0.6, 0.6)); // lamps are aimed slightly down
            double free = far;
            for (double s = 0.5; s <= far + 0.5; s += 0.5)
            {
                ColumnInfo c = terrain.Column((int)Math.Floor(x + fx * s), (int)Math.Floor(z + fz * s), y + slope * s);
                if (c.Loaded && !c.Wall) continue;
                free = s - 0.9; // in front of it, so that the light falls on the face
                break;
            }
            l.NearDT = Math.Max(0.4, Math.Min(near, free));
            l.FarDT = Math.Max(0.4, Math.Min(far, free));
            l.NearHT = PoolHeight(x, y, z, fx, fz, slope, l.NearDT) - y;
            l.FarHT = PoolHeight(x, y, z, fx, fz, slope, l.FarDT) - y;
        }

        double PoolHeight(double x, double y, double z, double fx, double fz, double slope, double d)
        {
            double h = y + slope * d;
            ColumnInfo c = terrain.Column((int)Math.Floor(x + fx * d), (int)Math.Floor(z + fz * d), h);
            // nothing within reach below (in the air, over a cliff): light the air where the beam is, a bit lower
            return c.HasFloor ? GameMath.Clamp(h, c.FloorY + 0.8, c.FloorY + 2.2) : h - 1;
        }

        static void Set(Pool p, double x, double y, double z, Vec3f rgb, float range)
        {
            p.Pos.Set(x, y, z);
            // The shader takes the length of the colour vector as the range. Blue first: the game swaps the channels of a point
            // light's colour when it fills the uniform (it uses ColorUtil's BGR order for them).
            float r = range * p.Fade;
            p.Color.Set(rgb.Z * r, rgb.Y * r, rgb.X * r);
        }

        void Fade(Pool p, bool on, float k)
        {
            p.Fade += ((on ? 1 : 0) - p.Fade) * k;
            if (on && !p.Added) { capi.Render.AddPointLight(p); p.Added = true; }
            else if (!on && p.Added && p.Fade < 0.03f) Remove(p);
        }

        void Remove(Pool p)
        {
            if (p.Added) capi.Render.RemovePointLight(p);
            p.Added = false;
            p.Fade = 0;
        }

        void Release(Lamps l)
        {
            Remove(l.NearPool); Remove(l.FarPool); Remove(l.BrakePool);
            l.Placed = false;
        }

        /// <summary>Takes every light out of the game's list (leaving the world).</summary>
        public void Shutdown()
        {
            foreach (Lamps l in all) { Release(l); l.Headlights = l.Brake = false; }
        }

        public void Dispose()
        {
            Shutdown();
            all.Clear(); lit.Clear();
        }
    }
}
