using System;
using DirtBike.Sim;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// What a vehicle type burns (<c>attributes.vehicle.fuel</c>):
    /// <code>{ tank: 8, per100km: 4.5, climb: 0.03, idle: 0.5 }</code> litres of petrol; climb per 100 blocks of height, idle per hour of
    /// real time. <code>{ metresPerPoint: 40 }</code> instead: runs on a battery pack of Modern Power Tools, one charge point lasts that far.
    /// </summary>
    public sealed class FuelSpec
    {
        public float Tank = 10, Per100Km = 6, Climb = 0.05f, Idle = 0.5f;
        public float MetresPerPoint;
        public bool Battery => MetresPerPoint > 0;

        public static FuelSpec Read(JsonObject c)
        {
            var s = new FuelSpec();
            if (c == null || !c.Exists) return s;
            s.Tank = Math.Max(0.1f, c["tank"].AsFloat(s.Tank));
            s.Per100Km = c["per100km"].AsFloat(s.Per100Km);
            s.Climb = c["climb"].AsFloat(s.Climb);
            s.Idle = c["idle"].AsFloat(s.Idle);
            s.MetresPerPoint = c["metresPerPoint"].AsFloat(0);
            return s;
        }
    }

    /// <summary>
    /// The tank (or battery pack) of one vehicle. Petrol, cans and packs belong to the Modern Power Tools mod: without it, or with
    /// fuel switched off for the world, vehicles run for free and nothing of this shows.
    ///
    /// The server counts what is used from the way the vehicle moved (the ride itself is simulated by the rider's client) and sends the
    /// level as a watched attribute; the rider's client cuts the throttle when it reads empty. Any liquid whose item has the
    /// attribute "motorFuel" above 0 will do; the value is how many litres of petrol one litre is worth (the convention of both mods).
    /// </summary>
    public sealed class VehicleFuel
    {
        public const string ToolsMod = "outdoorpower";
        const string LevelKey = "morvFuel", PackKey = "morvPack";
        /// <summary>A newly built vehicle has this much of a tank in it.</summary>
        public const float NewShare = 0.25f, StarterShare = 0.4f;

        readonly EntityDirtBike vehicle;
        readonly DirtBikeModSystem sys;
        readonly bool tools;
        double lastX, lastY, lastZ, used, sinceSync;
        bool known;
        SurfaceKind surface;
        float surfaceTimer;

        public VehicleFuel(EntityDirtBike vehicle)
        {
            this.vehicle = vehicle;
            sys = vehicle.Api.ModLoader.GetModSystem<DirtBikeModSystem>();
            tools = vehicle.Api.ModLoader.IsModEnabled(ToolsMod);
            // from before there was fuel, or put there by a command: full
            if (vehicle.World.Side == EnumAppSide.Server && Active && !vehicle.WatchedAttributes.HasAttribute(LevelKey))
                Put(vehicle.World, vehicle.WatchedAttributes, Spec, 1);
        }

        FuelSpec Spec => vehicle.Profile.Fuel;

        static float Use(DirtBikeModSystem sys, IWorldAccessor world) => WorldOptions.Fuel(world) ? ConfigUse(sys) * WorldOptions.FuelUse(world) : 0;

        /// <summary>The config's FuelUse, kept to 0..100 (a negative value would fill the tank while driving, NaN would wreck it).</summary>
        static float ConfigUse(DirtBikeModSystem sys)
        {
            double u = sys?.Config.FuelUse ?? 1;
            return !(u >= 0) ? 1f : (float)Math.Min(u, 100);
        }

        /// <summary>Vehicles need fuel in this world.</summary>
        public static bool ActiveIn(ICoreAPI api) =>
            api.ModLoader.IsModEnabled(ToolsMod) && Use(api.ModLoader.GetModSystem<DirtBikeModSystem>(), api.World) > 0;

        public bool Active => tools && Use(sys, vehicle.World) > 0;

        /// <summary>Litres of petrol, or charge points.</summary>
        public float Level => vehicle.WatchedAttributes.GetFloat(LevelKey, 0);
        string Pack => vehicle.WatchedAttributes.GetString(PackKey, "");
        /// <summary>What fits in; 0 for an electric vehicle without a pack.</summary>
        public float Capacity => Spec.Battery ? CapacityOf(vehicle.World, Pack) : Spec.Tank;
        /// <summary>0..1.</summary>
        public float Share => Capacity > 0 ? GameMath.Clamp(Level / Capacity, 0, 1) : 0;

        static float CapacityOf(IWorldAccessor world, string pack) => string.IsNullOrEmpty(pack) ? 0 : world.GetItem(new AssetLocation(pack))?.Durability ?? 0;

        /// <summary>The engine cannot run: nothing in the tank, and the driver is not in creative mode.</summary>
        public bool Dry => Level <= 0 && Active && vehicle.Rider is EntityPlayer p && p.Player?.WorldData?.CurrentGameMode != EnumGameMode.Creative;

        /// <summary>Fills a tank to a share, or puts in a large pack charged that far. An electric vehicle that is just built (a small share) has no pack.</summary>
        static void Put(IWorldAccessor world, ITreeAttribute into, FuelSpec spec, float share)
        {
            if (!spec.Battery) { into.SetFloat(LevelKey, spec.Tank * share); return; }
            string pack = share > NewShare ? ToolsMod + ":batterylarge" : "";
            into.SetString(PackKey, pack);
            into.SetFloat(LevelKey, CapacityOf(world, pack) * share);
        }

        // ================================================================== items

        /// <summary>Picked up: the item remembers what was in the tank.</summary>
        public static void Save(Entity entity, ItemStack stack)
        {
            if (!entity.WatchedAttributes.HasAttribute(LevelKey)) return;
            stack.Attributes.SetFloat(LevelKey, (float)Math.Round(entity.WatchedAttributes.GetFloat(LevelKey), 3));
            string pack = entity.WatchedAttributes.GetString(PackKey);
            if (!string.IsNullOrEmpty(pack)) stack.Attributes.SetString(PackKey, pack);
        }

        /// <summary>Placed (before it is spawned): the tank as it was picked up, or the little a new one comes with.</summary>
        public static void Load(IWorldAccessor world, Entity entity, VehicleProfile profile, ItemStack stack, float newShare = NewShare)
        {
            if (profile.Trailer != null) return;
            ITreeAttribute from = stack?.Attributes, to = entity.WatchedAttributes;
            if (from != null && from.HasAttribute(LevelKey))
            {
                to.SetFloat(LevelKey, from.GetFloat(LevelKey));
                to.SetString(PackKey, from.GetString(PackKey, ""));
            }
            else if (ActiveIn(world.Api)) Put(world, to, profile.Fuel, newShare);
        }

        /// <summary>The line in the tooltip of a vehicle item; null: nothing to say.</summary>
        public static string Describe(IWorldAccessor world, ItemStack stack, VehicleProfile profile)
        {
            if (profile.Trailer != null || !ActiveIn(world.Api)) return null;
            float level = stack.Attributes.GetFloat(LevelKey, -1);
            return Text(profile.Fuel, level < 0 ? profile.Fuel.Tank * NewShare : level, CapacityOf(world, stack.Attributes.GetString(PackKey, "")));
        }

        /// <summary>The line in the info box of the vehicle; null: nothing to say.</summary>
        public string Info => Active ? Text(Spec, Level, Capacity) : null;

        static string Text(FuelSpec spec, float level, float packCapacity) =>
            !spec.Battery ? Lang.Get("modernvehicles:fuel-tank", level.ToString("0.0"), spec.Tank.ToString("0.#"))
            : packCapacity <= 0 ? Lang.Get("modernvehicles:fuel-nopack")
            : Lang.Get("modernvehicles:fuel-pack", Math.Round(100 * GameMath.Clamp(level / packCapacity, 0, 1)));

        // ================================================================== use (server)

        /// <summary>Rolling resistance by SurfaceKind: hard, soil, gravel, sand, snow, ice, mud, wood, foliage, water.</summary>
        static readonly float[] SurfaceFactor = { 1f, 1.2f, 1.3f, 2.2f, 2f, 1.1f, 1.8f, 1f, 1.4f, 2.5f };

        public void ServerTick(float dt)
        {
            EntityPos p = vehicle.Pos;
            double dx = p.X - lastX, dy = p.Y - lastY, dz = p.Z - lastZ, d = Math.Sqrt(dx * dx + dz * dz);
            bool first = !known;
            lastX = p.X; lastY = p.Y; lastZ = p.Z;
            known = vehicle.Rider is EntityPlayer ep && ep.State != EnumEntityState.Despawned;   // a driver who logged out burns nothing
            if (!known) { Flush(); return; }
            var driver = (EntityPlayer)vehicle.Rider;
            if (!Active || driver.Player?.WorldData?.CurrentGameMode == EnumGameMode.Creative || Level <= 0) { used = 0; return; }
            if (!first && d < 8)   // more is a teleport
            {
                if ((surfaceTimer -= dt) <= 0) { surfaceTimer = 0.4f; surface = SurfaceBelow(); }
                float ground = SurfaceFactor[(int)surface];
                // a crawler track is at home on snow; everything else costs it more
                if (vehicle.Profile.CrawlerPitch > 0) ground = surface == SurfaceKind.Snow || surface == SurfaceKind.Ice ? 1f : 1.6f;
                TrailerSpec behind = vehicle.Towed?.Spec;
                float load = ground * (behind == null ? 1 : 1 + 0.9f * (1 - behind.Power)) * (vehicle.DozerDuty != null || vehicle.Profile.Tractor ? 1 + 0.8f * vehicle.WorkLoad     // there Sprint lowers the blade or the implement
                    : driver.Controls.Sprint && driver.Controls.Forward ? 1.3f : 1f);
                FuelSpec s = Spec;
                double u = s.Battery
                    ? (d * load + Math.Max(0, dy) * 6) / s.MetresPerPoint
                    : d * load * s.Per100Km / 100000 + Math.Max(0, dy) * s.Climb / 100 + s.Idle * dt / 3600;
                used += u * Use(sys, vehicle.World);
            }
            sinceSync += dt;
            if (sinceSync > 1 && (used > Capacity * 0.0025 || used >= Level) || sinceSync > 15) Flush();
        }

        /// <summary>Server: writes down what was burnt since the last time (it is not sent to everybody on every tick).</summary>
        public void Flush()
        {
            sinceSync = 0;
            if (used <= 0) return;
            float left = Math.Max(0, Level - (float)used);
            used = 0;
            vehicle.WatchedAttributes.SetFloat(LevelKey, left);
            MarkModified();
        }

        /// <summary>A chunk is only saved when it is marked: a changed attribute alone does not do that, and a parked
        /// vehicle that was just filled up would come back after a restart with its old level (the can already empty).</summary>
        void MarkModified() => vehicle.World.BlockAccessor.GetChunkAtBlockPos(vehicle.Pos.AsBlockPos)?.MarkModified();

        SurfaceKind SurfaceBelow()
        {
            if (vehicle.FeetInLiquid) return SurfaceKind.Water;
            IBlockAccessor ba = vehicle.World.BlockAccessor;
            var pos = new BlockPos((int)Math.Floor(vehicle.Pos.X), (int)Math.Floor(vehicle.Pos.Y + 0.05), (int)Math.Floor(vehicle.Pos.Z), vehicle.Pos.Dimension);
            Block at = ba.GetBlock(pos);
            if (at.Id != 0 && SurfaceMaterials.KindOf(at) == SurfaceKind.Snow) return SurfaceKind.Snow;
            for (int i = 0; i < 2; i++)
            {
                pos.Down();
                at = ba.GetBlock(pos);
                if (at.Id != 0 && at.CollisionBoxes != null) return SurfaceMaterials.KindOf(at);
            }
            return surface;
        }

        // ================================================================== filling up

        public static float Factor(ItemStack liquid) => liquid?.Collectible?.Attributes?["motorFuel"].AsFloat(0) ?? 0;

        static bool IsPack(ItemStack stack) => stack?.Collectible is Item i && i.Code.Domain == ToolsMod && i.Code.Path.StartsWith("battery", StringComparison.Ordinal) && i.Durability > 1;

        /// <summary>The thing in the hand is for the tank of this vehicle (both sides decide the same).</summary>
        public bool Takes(ItemStack held)
        {
            if (held == null || !Active) return false;
            if (Spec.Battery) return IsPack(held);
            return held.Collectible is BlockLiquidContainerBase box && box.GetContent(held) is { } liquid && Factor(liquid) > 0;
        }

        /// <summary>Server: pours from the can in the slot, or swaps the battery pack.</summary>
        public void Refuel(IServerPlayer player, ItemSlot slot)
        {
            Flush();
            bool creative = player.WorldData.CurrentGameMode == EnumGameMode.Creative;
            if (Spec.Battery) SwapPack(player, slot, creative); else Pour(player, slot, creative);
        }

        void Pour(IServerPlayer player, ItemSlot slot, bool creative)
        {
            var box = (BlockLiquidContainerBase)slot.Itemstack.Collectible;
            ItemStack liquid = box.GetContent(slot.Itemstack);
            WaterTightContainableProps props = BlockLiquidContainerBase.GetContainableProps(liquid);
            if (props == null) return;
            float factor = Factor(liquid), room = Spec.Tank - Level;
            int portions = Math.Min(liquid.StackSize, (int)(room / factor * props.ItemsPerLitre));
            if (portions <= 0) { VehiclePickup.Error(player.Entity, "fuel", "modernvehicles:fuel-full"); return; }
            vehicle.WatchedAttributes.SetFloat(LevelKey, Level + portions / props.ItemsPerLitre * factor);
            MarkModified();
            if (!creative)
            {
                liquid.StackSize -= portions;
                box.SetContent(slot.Itemstack, liquid.StackSize > 0 ? liquid : null);
                slot.MarkDirty();
            }
            vehicle.World.PlaySoundAt(new AssetLocation(ToolsMod, "sounds/common/pour"), vehicle, null, true, 14, 0.9f);
        }

        void SwapPack(IServerPlayer player, ItemSlot slot, bool creative)
        {
            // a held mouse button repeats the interaction: that would swap back and forth
            long now = vehicle.World.ElapsedMilliseconds;
            if (now - lastSwap < 600) return;
            lastSwap = now;
            // the swap hands out the vehicle's pack: in somebody's claim that takes the same right as its storage
            if (!VehicleAccess.Allowed(vehicle, player, EnumBlockAccessFlags.Use)) return;
            ItemStack given = slot.Itemstack;
            string old = Pack;
            float oldLevel = Level;
            vehicle.WatchedAttributes.SetString(PackKey, given.Collectible.Code.ToString());
            vehicle.WatchedAttributes.SetFloat(LevelKey, given.Collectible.GetRemainingDurability(given));
            MarkModified();
            if (!creative)
            {
                Item pack = string.IsNullOrEmpty(old) ? null : vehicle.World.GetItem(new AssetLocation(old));
                slot.TakeOut(1);
                if (pack != null)
                {
                    var back = new ItemStack(pack);
                    back.Collectible.SetDurability(back, (int)oldLevel);
                    if (slot.Empty) slot.Itemstack = back;
                    else if (!player.InventoryManager.TryGiveItemstack(back, true)) vehicle.World.SpawnItemEntity(back, vehicle.Pos.XYZ);
                }
                slot.MarkDirty();
            }
            vehicle.World.PlaySoundAt(new AssetLocation("game:sounds/effect/latch"), vehicle, null, true, 12, 0.8f);
        }

        long lastSwap;
    }
}
