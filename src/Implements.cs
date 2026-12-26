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
using Vintagestory.API.Server;
using Vintagestory.GameContent;

namespace DirtBike
{
    public enum ImplementKind { Plough, Seeder, Harvester, Spreader, Sprayer, Mower }

    /// <summary>
    /// What makes a trailer a farm implement (<c>attributes.vehicle.implement</c>): only the tractor pulls it, lowers it and drives it.
    /// <code>implement: { kind: "plough", at: -0.35, side: 0, width: 3, speed: 4, draft: 0.85, tank: 0 }</code>
    /// </summary>
    public sealed class ImplementSpec
    {
        public ImplementKind Kind;
        /// <summary>The working line: ahead of the axle, and its middle to the left of the line behind the hitch (blocks). The wheels stand there as well.</summary>
        public float At, Side;
        public float Width = 3;
        /// <summary>Top speed while it works (blocks/s) and how hard the engine works for it (0..1).</summary>
        public float Speed = 4.5f, Draft = 0.4f;
        /// <summary>Water, litres.</summary>
        public float Tank;

        public static ImplementSpec Read(JsonObject c, string code, ILogger log)
        {
            if (c == null || !c.Exists) return null;
            var s = new ImplementSpec();
            if (!Enum.TryParse(c["kind"].AsString(""), true, out s.Kind))
            {
                log?.Warning("[modernvehicles] {0}: vehicle.implement has no kind '{1}'; it is an ordinary trailer.", code, c["kind"].AsString(""));
                return null;
            }
            s.At = c["at"].AsFloat(0); s.Side = c["side"].AsFloat(0);
            s.Width = GameMath.Clamp(c["width"].AsFloat(3), 1, 9);
            s.Speed = Math.Max(1, c["speed"].AsFloat(s.Speed));
            s.Draft = GameMath.Clamp(c["draft"].AsFloat(s.Draft), 0, 1);
            s.Tank = Math.Max(0, c["tank"].AsFloat(0));
            return s;
        }
    }

    /// <summary>Driver's client to server: lower or raise what hangs behind the tractor.</summary>
    [ProtoContract]
    public class ImplementMsg
    {
        [ProtoMember(1)] public long VehicleId;
        [ProtoMember(2)] public bool Lower;
    }

    /// <summary>How the work goes; sent to the clients as a number.</summary>
    public enum WorkState { Idle, Working, Empty, Full, NoAccess }

    /// <summary>
    /// Server: what an implement does to the field. It looks only at where the server itself has the implement, so there is nothing a client
    /// could make up, and it uses the game's own farmland: ploughing keeps the nutrients of the ground, sowing starts the crop as a hand
    /// does, harvesting drops what breaking the ripe crop drops, and fertiliser and water count as from the hand and the watering can.
    /// </summary>
    public sealed class FieldWorker
    {
        public const string LoweredKey = "morvLowered", StateKey = "morvWork", LeftKey = "morvLeft", TankKey = "morvTank";
        const float SlowReleaseMax = 150, WaterPerBlock = 1, FillRate = 24, WetEnough = 0.9f;

        readonly EntityTrailer trailer;
        readonly ImplementSpec spec;
        readonly EntityBehaviorVehicleStorage storage;
        readonly ICoreServerAPI sapi;
        readonly Swath swath;
        readonly List<(int x, int z)> cells = new List<(int, int)>();
        readonly Dictionary<BlockPos, (bool ok, long until)> access = new Dictionary<BlockPos, (bool, long)>();
        IServerPlayer driver;
        string accessOf;
        float fillTimer, statusTimer, auditTimer, tank;
        double refused = 9, worked = 9;
        long soundAt;
        int audited;
        long towMissing;
        bool complained;
        /// <summary>What found no place in the storage: as long as that is so, it is full.</summary>
        ItemStack refusedStack;
        WorkState state;

        public FieldWorker(ICoreServerAPI sapi, EntityTrailer trailer, ImplementSpec spec, EntityBehaviorVehicleStorage storage)
        {
            this.sapi = sapi; this.trailer = trailer; this.spec = spec; this.storage = storage;
            swath = new Swath { At = spec.At, Side = spec.Side, Width = spec.Width };
            tank = GameMath.Clamp(trailer.WatchedAttributes.GetFloat(TankKey, 0), 0, spec.Tank);
            Status(true);
        }

        IBlockAccessor Blocks => sapi.World.BlockAccessor;

        public bool Lowered => trailer.WatchedAttributes.GetBool(LoweredKey);

        public void SetLowered(bool on)
        {
            if (Lowered == on) return;
            trailer.WatchedAttributes.SetBool(LoweredKey, on);
            trailer.MarkModified();
            swath.Reset();
            state = on && refusedStack != null && storage?.Fits(refusedStack) == false ? WorkState.Full : WorkState.Idle;
            Status(true);
        }

        /// <summary>The driver pressed the key.</summary>
        public static void OnServer(ICoreServerAPI api, IServerPlayer from, ImplementMsg msg)
        {
            IMountableSeat seat = from?.Entity?.MountedOn;
            if (msg == null || seat == null || !seat.CanControl || seat.Entity is not EntityDirtBike v || v.EntityId != msg.VehicleId) return;
            if (v.Fuel?.Dry == true && !msg.Lower) return;      // the engine drives the pump; down it comes by itself
            v.Towed?.Work?.SetLowered(msg.Lower);
        }

        /// <summary>Every server tick after the implement has moved.</summary>
        public void Tick(float dt, EntityDirtBike tow, double speed)
        {
            driver = tow?.Rider is EntityPlayer ep && ep.State != EnumEntityState.Despawned ? ep.Player as IServerPlayer : null;
            if (tow == null && Lowered && TowGone()) SetLowered(false);
            if (tow != null) towMissing = 0;
            if (spec.Tank > 0) Fill(dt, speed);
            // discs and shares only need pulling, everything else is turned by the engine
            bool works = Lowered && driver != null && speed > 0.2 && (spec.Kind is ImplementKind.Plough or ImplementKind.Seeder || tow.Fuel?.Dry != true);
            if (!works)
            {
                swath.Reset();
                if (state == WorkState.Working || state == WorkState.NoAccess) state = WorkState.Idle;
            }
            else
            {
                if (accessOf != driver.PlayerUID) { access.Clear(); accessOf = driver.PlayerUID; }
                cells.Clear();
                swath.Advance(trailer.Pos.X, trailer.Pos.Z, trailer.Pos.Yaw, cells);
                worked += dt; refused += dt;
                if (cells.Count > 0)
                {
                    if (storage != null) storage.Batch(WorkCells); else WorkCells();
                }
                if (state != WorkState.Empty && state != WorkState.Full) state = refused < 0.7 ? WorkState.NoAccess : worked < 0.7 ? WorkState.Working : WorkState.Idle;
            }
            Status(false, dt);
            auditTimer += dt;
            if (auditTimer > 20)
            {
                auditTimer = 0;
                if (audited > 0 && driver != null) sapi.World.Logger.Audit("{0} worked {1} blocks of field with a {2} around {3}.", driver.PlayerName, audited, spec.Kind.ToString().ToLowerInvariant(), trailer.Pos.AsBlockPos);
                audited = 0;
            }
        }

        /// <summary>After a restart the tractor may be loaded later than what hangs on it.</summary>
        bool TowGone()
        {
            if (trailer.TowId == 0) return true;
            long now = sapi.World.ElapsedMilliseconds;
            if (towMissing == 0) towMissing = now;
            return now - towMissing > 20000;
        }

        void Status(bool now, float dt = 0)
        {
            statusTimer += dt;
            if (!now && statusTimer < 0.25f) return;
            statusTimer = 0;
            // filled up or emptied by hand meanwhile
            if (state == WorkState.Empty && (spec.Tank > 0 ? tank >= WaterPerBlock : Pick() != null)) state = WorkState.Idle;
            if (state == WorkState.Full && (refusedStack == null || storage?.Fits(refusedStack) != false)) { state = WorkState.Idle; refusedStack = null; }
            SyncedTreeAttribute w = trailer.WatchedAttributes;
            if (w.GetInt(StateKey) != (int)state) w.SetInt(StateKey, (int)state);
            int left = spec.Tank > 0 ? (int)tank : spec.Kind == ImplementKind.Harvester || spec.Kind == ImplementKind.Mower ? storage?.UsedPercent ?? 0 : storage?.ItemCount ?? 0;
            if (w.GetInt(LeftKey, -1) != left) w.SetInt(LeftKey, left);
            if (spec.Tank > 0 && Math.Abs(w.GetFloat(TankKey) - tank) > 0.01f) { w.SetFloat(TankKey, tank); trailer.MarkModified(); }
        }

        // ------------------------------------------------------------------ the field

        readonly BlockPos ground = new BlockPos(0, 0, 0, 0), up = new BlockPos(0, 0, 0, 0), over = new BlockPos(0, 0, 0, 0);

        void WorkCells()
        {
            foreach (var c in cells)
            {
                // another mod's crop or fertiliser may not like this: one block is left out, not the game stopped
                try { if (WorkCell(c.x, c.z)) { worked = 0; audited++; } }
                catch (Exception e)
                {
                    if (!complained) sapi.Logger.Warning("[modernvehicles] {0} at {1}: {2}", spec.Kind, ground, e);
                    complained = true;
                }
            }
        }

        bool WorkCell(int x, int z)
        {
            if (!Find(x, z, out Block below)) return false;
            switch (spec.Kind)
            {
                case ImplementKind.Plough: return Plough(below);
                case ImplementKind.Seeder: return Sow();
                case ImplementKind.Harvester: return Harvest();
                case ImplementKind.Spreader: return Fertilise();
                case ImplementKind.Sprayer: return Water();
                default: return Mow(below);
            }
        }

        /// <summary>The ground of a column near the wheels, under everything that grows or lies on it: ground, and up right above it.</summary>
        bool Find(int x, int z, out Block below)
        {
            below = null;
            ground.SetDimension(trailer.Pos.Dimension); up.SetDimension(trailer.Pos.Dimension); over.SetDimension(trailer.Pos.Dimension);
            for (int y = (int)Math.Floor(trailer.Pos.Y + 1.2), low = (int)Math.Floor(trailer.Pos.Y - 1.7); y >= low; y--)
            {
                ground.Set(x, y, z);
                if (Blocks.GetBlock(ground, BlockLayersAccess.Fluid).Id != 0) return false;
                Block b = Blocks.GetBlock(ground, BlockLayersAccess.Solid);
                if (b.Id == 0 || Cover(b, ground)) continue;
                below = b; up.Set(x, y + 1, z); over.Set(x, y + 2, z);
                return true;
            }
            return false;
        }

        EarthBlocks kinds;
        EarthBlocks.Kind KindOf(Block b, BlockPos pos) => (kinds ??= EarthBlocks.For(sapi.World)).KindOf(b, Blocks, pos);
        static bool IsSnow(Block b) => b.Code.Path.StartsWith("snowlayer");
        bool Cover(Block b, BlockPos pos) => b is BlockCrop || IsSnow(b) || KindOf(b, pos) is EarthBlocks.Kind.Soft or EarthBlocks.Kind.Sweep or EarthBlocks.Kind.Air;

        /// <summary>Grass, flowers, loose stones, snow: goes under the plough. Crops, saplings, berry bushes and leaves do not.</summary>
        bool Buried(Block b, BlockPos pos) => !IsPumpkin(b) && (IsSnow(b) || IsDeadCrop(b) || b is not BlockCrop && (SmallPlant(b, pos) || KindOf(b, pos) == EarthBlocks.Kind.Sweep));
        bool SmallPlant(Block b, BlockPos pos) => ObstacleClassifier.Class(b, Blocks, pos) == ObstacleClass.Grass;
        /// <summary>Mother plant, vine or fruit: picked by hand, for the vines live from the plant.</summary>
        static bool IsPumpkin(Block b) => b.Code.Path.Contains("pumpkin");
        static bool IsDeadCrop(Block b) => b.Code.Path.StartsWith("deadcrop");

        bool May(BlockPos pos)
        {
            long now = sapi.World.ElapsedMilliseconds;
            if (!access.TryGetValue(pos, out var a) || a.until <= now)
            {
                if (access.Count > 4000) access.Clear();
                bool ok = sapi.World.Claims.TestAccess(driver, pos, EnumBlockAccessFlags.BuildOrBreak) == EnumWorldAccessResponse.Granted && !DozerClient.Reinforced(sapi, pos);
                access[pos.Copy()] = a = (ok, now + 3000);
            }
            if (!a.ok) refused = 0;
            return a.ok;
        }

        void Drop(ItemStack s, BlockPos pos)
        {
            if (s != null && s.StackSize > 0) sapi.World.SpawnItemEntity(s, pos.ToVec3d().Add(0.5, 0.3, 0.5), new Vec3d(0, 0.04, 0));
        }

        /// <summary>One sound for the whole row, not three at a time.</summary>
        void Sound(AssetLocation sound, BlockPos pos, float volume)
        {
            long now = sapi.World.ElapsedMilliseconds;
            if (sound == null || now < soundAt) return;
            soundAt = now + 170;
            sapi.World.PlaySoundAt(sound, pos.X + 0.5, pos.InternalY + 0.5, pos.Z + 0.5, null, true, 24, volume);
        }

        // ---- plough

        bool Plough(Block below)
        {
            Block above = Blocks.GetBlock(up, BlockLayersAccess.Solid);
            bool soil = below.FirstCodePart() == "soil";
            if (!soil && !(below is BlockFarmland && above.Id != 0 && IsDeadCrop(above))) return false;
            if (above.Id != 0 && !Buried(above, up)) return false;
            Block farmland = soil ? sapi.World.GetBlock(new AssetLocation("farmland-dry-" + below.LastCodePart(1))) : below;
            if (farmland == null || !May(ground)) return false;
            if (above.Id != 0)
            {
                if (!May(up)) return false;
                Block higher = Blocks.GetBlock(over, BlockLayersAccess.Solid);
                if (higher.Id != 0 && SmallPlant(higher, over) && May(over)) Bury(higher, over);
                Bury(above, up);
                // what killed the old crop must not hit the next one
                if (!soil) (Blocks.GetBlockEntity(ground) as BlockEntityFarmland)?.OnCropBlockBroken();
            }
            if (!soil) return true;
            TreeAttribute had = null;
            if (Blocks.GetBlockEntity(ground) is BlockEntitySoilNutrition old) { had = new TreeAttribute(); old.ToTreeAttributes(had); }
            Blocks.SetBlock(farmland.Id, ground);
            (Blocks.GetBlockEntity(ground) as BlockEntityFarmland)?.OnCreatedFromSoil(below, had);
            Blocks.MarkBlockDirty(ground);
            Sound(below.Sounds?.Break.Location, ground, 0.55f);
            return true;
        }

        void Bury(Block b, BlockPos pos)
        {
            ItemStack[] drops = null;
            if (!IsSnow(b)) try { drops = b.GetDrops(sapi.World, pos, driver); } catch { }
            Blocks.SetBlock(0, pos);
            if (drops != null) foreach (ItemStack s in drops) Drop(s, pos);
        }

        // ---- seeder

        static bool IsSeed(ItemStack s) => s?.Collectible is ItemPlantableSeed && s.Collectible.Variant["type"] != "bellpepper";
        internal static bool IsFertilizer(ItemStack s) => s?.Collectible.Attributes?["fertilizerProps"].Exists == true;

        /// <summary>What the storage of an implement takes ("seeds", "fertilizer", "drygrass").</summary>
        internal static bool Accepts(string what, ItemStack s) => what switch
        {
            null or "" => true,
            "seeds" => IsSeed(s),
            "fertilizer" => IsFertilizer(s),
            "drygrass" => s?.Collectible.Code.Path == "drygrass",
            _ => true,
        };

        Block CropOf(ItemStack seed) => sapi.World.GetBlock(seed.Collectible.CodeWithPath("crop-" + seed.Collectible.Variant["type"] + "-1"));

        /// <summary>The next slot it works from. A seed without a crop (another mod's) does not hold up the slots behind it.</summary>
        ItemSlot Pick() => spec.Kind == ImplementKind.Seeder ? storage?.First(s => IsSeed(s) && CropOf(s)?.CropProps != null) : spec.Kind == ImplementKind.Spreader ? storage?.First(IsFertilizer) : null;

        void Use(ItemSlot slot)
        {
            if (driver.WorldData.CurrentGameMode != EnumGameMode.Creative) slot.TakeOut(1);
            slot.MarkDirty();
        }

        bool Sow()
        {
            if (Blocks.GetBlockEntity(ground) is not BlockEntityFarmland field || Blocks.GetBlock(up, BlockLayersAccess.Solid).Id != 0) return false;
            ItemSlot slot = Pick();
            if (slot == null) { state = WorkState.Empty; return false; }
            Block crop = CropOf(slot.Itemstack);
            if (crop == null || !May(ground) || !May(up)) return false;
            if (!field.TryPlant(crop, slot, driver.Entity, new BlockSelection { Position = ground.Copy(), Face = BlockFacing.UP, HitPosition = new Vec3d(0.5, 1, 0.5) })) return false;
            Use(slot);
            Sound(new AssetLocation("game:sounds/block/plant"), ground, 0.35f);
            return true;
        }

        // ---- harvester

        bool Harvest()
        {
            if (Blocks.GetBlock(up, BlockLayersAccess.Solid) is not BlockCrop crop || IsPumpkin(crop) || crop.CropProps == null || crop.CurrentCropStage < crop.CropProps.GrowthStages) return false;
            if (state == WorkState.Full) return false;
            if (!May(up)) return false;
            ItemStack[] drops = null;
            try { drops = crop.GetDrops(sapi.World, up, driver); } catch (Exception e) { sapi.Logger.Warning("[modernvehicles] no drops from {0}: {1}", crop.Code, e.Message); return false; }
            Blocks.SetBlock(0, up);
            (Blocks.GetBlockEntity(ground) as BlockEntityFarmland)?.OnCropBlockBroken();
            if (drops != null) foreach (ItemStack s in drops) Keep(s);
            Sound(crop.Sounds?.Break.Location, up, 0.5f);
            return true;
        }

        /// <summary>Into the tank; what finds no place stays on the field, and the work stops.</summary>
        void Keep(ItemStack s)
        {
            if (s == null || s.StackSize <= 0) return;
            ItemStack rest = storage == null ? s : storage.Add(s);
            if (rest == null) return;
            refusedStack = rest.Clone();
            Drop(rest, up);
            state = WorkState.Full;
        }

        // ---- fertiliser spreader

        bool Fertilise()
        {
            if (Blocks.GetBlockEntity(ground) is not BlockEntityFarmland field) return false;
            ItemSlot slot = Pick();
            if (slot == null) { state = WorkState.Empty; return false; }
            CollectibleObject item = slot.Itemstack.Collectible;
            FertilizerProps f = item.Attributes["fertilizerProps"].AsObject<FertilizerProps>();
            if (f == null || !May(ground)) return false;
            // the farmland keeps these to itself; what it saves is the way in
            var tree = new TreeAttribute();
            field.ToTreeAttributes(tree);
            string[] nut = { "N", "P", "K" };
            float[] dose = { f.N, f.P, f.K };
            float all = 0, fits = 0, most = 0;
            for (int i = 0; i < 3; i++)
            {
                float had = tree.GetFloat("slow" + nut[i]), add = Math.Min(Math.Max(0, SlowReleaseMax - had), dose[i]);
                all += dose[i]; fits += add; most = Math.Max(most, add);
                tree.SetFloat("slow" + nut[i], had + add);
            }
            var boosts = new HashSet<string>(tree.GetStringArray("permaBoosts", new string[0]));
            bool boost = f.PermaBoost != null && boosts.Add(f.PermaBoost.Code);
            // nothing is wasted on ground that has enough
            if (!boost && (fits <= 0 || fits < 0.5f * all)) return false;
            if (boost)
            {
                tree.SetInt("originalFertilityN", tree.GetInt("originalFertilityN") + f.PermaBoost.N);
                tree.SetInt("originalFertilityP", tree.GetInt("originalFertilityP") + f.PermaBoost.P);
                tree.SetInt("originalFertilityK", tree.GetInt("originalFertilityK") + f.PermaBoost.K);
                tree.SetStringArray("permaBoosts", new List<string>(boosts).ToArray());
            }
            if (item.Attributes["fertilizerTextureCode"].AsString() is string tex)
            {
                if (tree["fertilizerOverlayStrength"] is not TreeAttribute o) tree["fertilizerOverlayStrength"] = o = new TreeAttribute();
                o.SetFloat(tex, o.GetFloat(tex) + most);
            }
            field.FromTreeAttributes(tree, sapi.World);
            field.MarkDirty(true);
            Use(slot);
            return true;
        }

        // ---- sprayer

        bool Water()
        {
            if (Blocks.GetBlockEntity(ground) is not BlockEntityFarmland field || field.MoistureLevel >= WetEnough) return false;
            if (tank < WaterPerBlock) { state = WorkState.Empty; return false; }
            if (!May(ground)) return false;
            if (driver.WorldData.CurrentGameMode != EnumGameMode.Creative) tank -= WaterPerBlock;
            field.WaterFarmland(2f, false);
            return true;
        }

        /// <summary>Standing beside fresh water the tank fills by itself.</summary>
        void Fill(float dt, double speed)
        {
            fillTimer += dt;
            if (fillTimer < 0.5f) return;
            float t = fillTimer; fillTimer = 0;
            bool filling = tank < spec.Tank && Math.Abs(speed) < 0.6 && driver != null && FreshWaterNear();
            if (filling)
            {
                tank = Math.Min(spec.Tank, tank + FillRate * Math.Min(t, 1));
                soundAt = 0;
                Sound(new AssetLocation("game:sounds/block/water"), trailer.Pos.AsBlockPos, 0.5f);
            }
        }

        bool FreshWaterNear()
        {
            BlockPos at = trailer.Pos.AsBlockPos, p = at.Copy();
            for (int dy = 1; dy >= -3; dy--)
                for (int dx = -4; dx <= 4; dx++)
                    for (int dz = -4; dz <= 4; dz++)
                    {
                        p.Set(at.X + dx, at.Y + dy, at.Z + dz);
                        Block f = Blocks.GetBlock(p, BlockLayersAccess.Fluid);
                        if (f.Id != 0 && f.LiquidCode == "water" && f.LiquidLevel >= 6) return true;
                    }
            return false;
        }

        // ---- mower

        bool Mow(Block below)
        {
            Block grass = Blocks.GetBlock(up, BlockLayersAccess.Solid);
            string high = grass.Id == 0 ? null : grass.Variant["tallgrass"];
            if (high == null || high == "eaten" || state == WorkState.Full) return false;
            if (!May(up)) return false;
            Block cut = below is BlockFarmland ? null : sapi.World.GetBlock(grass.CodeWithVariant("tallgrass", "eaten"));
            Blocks.SetBlock(cut?.Id ?? 0, up);
            // it grows back into what it was
            if (Blocks.GetBlockEntity(up) is BlockEntityTransient t) t.ConvertToOverride = grass.Code.ToShortString();
            Item hay = sapi.World.GetItem(new AssetLocation("drygrass"));
            if (hay != null) Keep(new ItemStack(hay));
            Sound(grass.Sounds?.Break.Location, up, 0.4f);
            return true;
        }
    }

    /// <summary>Client of the driver: the tractor's keys for the implement, the row hold, and the line on the screen.</summary>
    public sealed class TractorClient
    {
        readonly ICoreClientAPI capi;
        readonly EntityDirtBike vehicle;
        readonly RowHold rows = new RowHold();
        long rowsFor, hintUntil;
        string hint;
        bool jumpBefore, sprintBefore, wasOn;
        double held;
        static int shownKeys;

        public TractorClient(ICoreClientAPI capi, EntityDirtBike vehicle) { this.capi = capi; this.vehicle = vehicle; }

        EntityTrailer Behind => vehicle.Towed is EntityTrailer t && t.Profile.Implement != null ? t : null;
        public bool RowsHeld => rows.On;

        /// <summary>One tick of the driver's client, before the ride model's: keys to the hydraulics, and the row hold at the wheel.</summary>
        public void Tick(float dt, BikeSim sim, ref BikeInput input)
        {
            EntityTrailer t = Behind;
            bool raise = input.Jump && !jumpBefore, lower = input.Sprint && !sprintBefore;
            jumpBefore = input.Jump; sprintBefore = input.Sprint;
            // it neither jumps nor has a second gear
            input.Jump = input.Sprint = false;
            bool down = t?.LoweredNow ?? false;
            if (t != null && (raise && down || lower && !down)) vehicle.ModSys.SendImplement(new ImplementMsg { VehicleId = vehicle.EntityId, Lower = lower });
            sim.WorkCap = down ? t.Profile.Implement.Speed : float.PositiveInfinity;
            long id = t?.EntityId ?? 0;
            if (id != rowsFor)
            {
                rowsFor = id;
                rows.Side = t?.Profile.Implement.Side ?? 0; rows.Width = t?.Profile.Implement.Width ?? 3;
                if (rows.On) rows.Stop();
                rows.ForgetLast();
                if (id != 0) ShowKeys();
            }
            rows.Tick(dt, sim.Cur, ref input);
            if (wasOn && !rows.On) capi.World.PlaySoundAt(new AssetLocation("game:sounds/toggleswitch"), vehicle, null, false, 8, 0.4f);
            wasOn = rows.On;
            held = rows.On ? rows.Off(sim.Cur.X, sim.Cur.Z) : 0;
        }

        /// <summary>The local player has left the driver's seat.</summary>
        public void Stop() { rows.Stop(); rows.ForgetLast(); wasOn = false; jumpBefore = sprintBefore = true; }

        public void ToggleRows()
        {
            BikeSim sim = vehicle.Physics?.Sim;
            if (sim == null) return;
            if (rows.On) rows.Stop(); else rows.Start(sim.Cur.X, sim.Cur.Z, sim.Cur.Yaw);
            wasOn = rows.On;
            capi.World.PlaySoundAt(new AssetLocation("game:sounds/toggleswitch"), vehicle, null, false, 8, 0.5f);
        }

        void ShowKeys()
        {
            if (shownKeys++ >= 4) return;
            string Key(string code) => capi.Input.GetHotKeyByCode(code)?.CurrentMapping?.ToString() ?? "?";
            hint = Lang.Get("modernvehicles:hud-implement-keys", Key("sprint"), Key("jump"), Key("modernvehicles-gradehold"));
            hintUntil = capi.InWorldEllapsedMilliseconds + 9000;
        }

        public string HudText()
        {
            EntityTrailer t = Behind;
            if (hint != null && t != null && capi.InWorldEllapsedMilliseconds < hintUntil) return hint;
            var parts = new List<string>();
            if (t != null)
            {
                ImplementSpec s = t.Profile.Implement;
                var w = t.WatchedAttributes;
                var state = (WorkState)w.GetInt(FieldWorker.StateKey);
                string kind = s.Kind.ToString().ToLowerInvariant();
                parts.Add(Lang.Get(state switch
                {
                    WorkState.Empty => "modernvehicles:hud-implement-empty-" + kind,
                    WorkState.Full => "modernvehicles:hud-implement-full",
                    WorkState.NoAccess => "modernvehicles:hud-implement-claimed",
                    _ => t.LoweredNow ? "modernvehicles:hud-implement-down" : "modernvehicles:hud-implement-up",
                }));
                if (s.Kind != ImplementKind.Plough) parts.Add(Lang.Get("modernvehicles:hud-implement-left-" + kind, w.GetInt(FieldWorker.LeftKey), (int)s.Tank));
            }
            if (rows.On) parts.Add(Lang.Get("modernvehicles:hud-rowhold"));
            return parts.Count == 0 ? null : string.Join("  ·  ", parts);
        }
    }
}
