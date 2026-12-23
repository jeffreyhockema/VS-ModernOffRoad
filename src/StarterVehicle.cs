using System;
using System.Collections.Generic;
using System.Linq;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;

namespace DirtBike
{
    /// <summary>
    /// Parks a vehicle next to every player who enters the world for the first time (options on the world creation screen). Players
    /// who were there before the mod was, or before this option, get none. Somebody who first joins in creative mode gets it on the
    /// first join in survival.
    /// </summary>
    public sealed class StarterVehicle
    {
        const string Key = "morvStarter";
        static readonly string[] Colors = { "red", "blue", "green", "orange", "yellow", "black" };
        readonly ICoreServerAPI api;

        public StarterVehicle(ICoreServerAPI api)
        {
            this.api = api;
            api.Event.PlayerCreate += p => p.SetModdata(Key, new byte[] { 1 });
            // after the character has been made: the player sees the vehicle, and where they stand is final
            api.Event.PlayerReady += Give;
            // a mod that has its own way of making characters may never say "ready": then as soon as they walk
            api.Event.PlayerNowPlaying += p => { if (Owed(p) && p.Entity != null) waiting[p.PlayerUID] = p.Entity.Pos.XYZ; };
            api.Event.PlayerDisconnect += p => waiting.Remove(p.PlayerUID);
            api.Event.RegisterGameTickListener(_ => Walking(), 1500);
        }

        /// <summary>Players in the game who have not got theirs: where they came in.</summary>
        readonly Dictionary<string, Vec3d> waiting = new Dictionary<string, Vec3d>();

        void Walking()
        {
            if (waiting.Count == 0) return;
            foreach (string uid in waiting.Keys.ToArray())
                if (api.World.PlayerByUid(uid) is IServerPlayer p && p.Entity is { Alive: true } e && (e.OnGround || e.Swimming) && e.Pos.HorDistanceTo(waiting[uid]) > 2.5) Give(p);
        }

        static bool Owed(IServerPlayer player) => player.GetModdata(Key) is { Length: > 0 } owed && owed[0] == 1;

        void Give(IServerPlayer player)
        {
            waiting.Remove(player.PlayerUID);
            if (!Owed(player) || player.Entity == null) return;
            if (player.WorldData.CurrentGameMode != EnumGameMode.Survival) return;
            player.SetModdata(Key, new byte[] { 2 });
            if (!WorldOptions.Starter(api.World)) return;
            try { Park(player, WorldOptions.StarterVehicle(api.World)); }
            catch (Exception e) { api.Logger.Error("[modernvehicles] Could not park the starter vehicle of {0}: {1}", player.PlayerName, e); }
        }

        void Park(IServerPlayer player, string kind)
        {
            IWorldAccessor world = api.World;
            string color = Colors[world.Rand.Next(Colors.Length)];
            EntityProperties type = world.GetEntityType(new AssetLocation("modernvehicles", kind + "-" + color));
            if (type == null || VehicleProfile.For(type, api.Logger).Trailer != null)
            {
                api.Logger.Warning("[modernvehicles] World option morvStarterVehicle: there is no vehicle '{0}'; using the clunker.", kind);
                type = world.GetEntityType(new AssetLocation("modernvehicles", "clunker-" + color));
                if (type == null) return;
            }
            Entity vehicle = world.ClassRegistry.CreateEntity(type);
            if (vehicle == null) return;
            EntityPos me = player.Entity.Pos;
            string name = Lang.GetL(player.LanguageCode, "modernvehicles:item-" + type.Code.Path);
            if (FindSpot(world, type, vehicle.CollisionBox, me, out Vec3d at))
            {
                vehicle.Pos.SetPos(at.X, at.Y, at.Z);
                vehicle.Pos.Dimension = me.Dimension;
                vehicle.Pos.Yaw = me.Yaw;
                vehicle.PositionBeforeFalling.Set(at.X, at.Y, at.Z);
                VehicleFuel.Load(world, vehicle, VehicleProfile.For(type, api.Logger), null, VehicleFuel.StarterShare);
                VehicleAccess.SetOwner(vehicle, player);
                world.SpawnEntity(vehicle);
                Tell(player, "modernvehicles:starter-parked", name);
                return;
            }
            // spawned in a hole or on the water: then into the bag
            Item item = world.GetItem(type.Code);
            if (item == null) return;
            var stack = new ItemStack(item);
            // with the starter's tank, not the little a new one comes with
            VehicleFuel.Load(world, vehicle, VehicleProfile.For(type, api.Logger), null, VehicleFuel.StarterShare);
            VehicleFuel.Save(vehicle, stack);
            if (!player.InventoryManager.TryGiveItemstack(stack, true)) world.SpawnItemEntity(stack, me.XYZ);
            Tell(player, "modernvehicles:starter-item", name);
        }

        static void Tell(IServerPlayer player, string key, string name) =>
            player.SendMessage(GlobalConstants.GeneralChatGroup, Lang.GetL(player.LanguageCode, key, name), EnumChatType.Notification);

        /// <summary>The nearest dry, open and fairly level place around the player, first to the right of where they look.</summary>
        static bool FindSpot(IWorldAccessor world, EntityProperties type, Cuboidf box, EntityPos from, out Vec3d at)
        {
            at = new Vec3d();
            double fx = Math.Sin(from.Yaw), fz = Math.Cos(from.Yaw);
            for (double r = 2.5; r <= 9; r += 1.3)
                for (int i = 0; i < 12; i++)
                {
                    // 0 = right, then by turns further round to the front and to the back
                    double a = from.Yaw - GameMath.PIHALF + (i + 1) / 2 * (i % 2 == 0 ? 1 : -1) * GameMath.TWOPI / 12;
                    double x = from.X + Math.Sin(a) * r, z = from.Z + Math.Cos(a) * r;
                    double y = GroundAt(world, x, from.Y, z, from.Dimension);
                    // (false for NaN too)
                    if (!(Math.Abs(GroundAt(world, x + fx, from.Y, z + fz, from.Dimension) - y) <= 0.6)) continue;
                    if (!(Math.Abs(GroundAt(world, x - fx, from.Y, z - fz, from.Dimension) - y) <= 0.6)) continue;
                    at.Set(x, y, z);
                    if (ItemDirtBike.FindSpace(world, type, box, at, from.Yaw)) return true;
                }
            return false;
        }

        /// <summary>Top of the ground near this height; NaN: none, water, or a tree.</summary>
        static double GroundAt(IWorldAccessor world, double x, double y, double z, int dimension)
        {
            var pos = new BlockPos((int)Math.Floor(x), (int)Math.Floor(y) + 4, (int)Math.Floor(z), dimension);
            for (int i = 0; i < 9; i++, pos.Down())
            {
                if (world.BlockAccessor.GetBlock(pos, BlockLayersAccess.Fluid).IsLiquid()) return double.NaN;
                Block b = world.BlockAccessor.GetBlock(pos);
                Cuboidf[] boxes = b.Id == 0 ? null : b.GetCollisionBoxes(world.BlockAccessor, pos);
                if (boxes == null || boxes.Length == 0) continue;
                if (b.BlockMaterial == EnumBlockMaterial.Leaves || i == 0) return double.NaN;
                float top = 0;
                foreach (Cuboidf c in boxes) top = Math.Max(top, c.Y2);
                return pos.Y + top;
            }
            return double.NaN;
        }
    }
}
