using System;
using System.Collections.Generic;
using System.Linq;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;

namespace DirtBike
{
    /// <summary>
    /// Turns the travel trailer from something on wheels (<see cref="EntityTrailer"/>) into blocks to walk into and back.
    ///
    /// Everything that stands inside travels along: when it is packed up, every block of the interior goes with its block entity
    /// data (chest contents, a pot on the stove, beds) into the saved, server-only attributes of the entity, normalised to a
    /// trailer with the front to the west; setting it up puts them back, turned the way the trailer stands then. Blocks turn as
    /// they do in the game's own schematics (GetRotatedBlockCode, IRotatable). Everything is read before anything is removed,
    /// and the entity gets it before the blocks go, so nothing is lost or doubled half way.
    /// </summary>
    public static class TravelPark
    {
        public const string TreeKey = "morvTravel";
        const string Domain = "morvehicles";
        /// <summary>Of the 18 blocks under the floor so many have to carry (12 = two thirds).</summary>
        const int GroundNeeded = 12;

        // ================================================================== setting up

        /// <summary>Server: sets it up where it stands or up to a block beside it. False and the reason when there is no place for it.</summary>
        public static bool TryPark(EntityTrailer trailer, EntityAgent byEntity, out string why)
        {
            why = "morvehicles:park-ground";
            IWorldAccessor world = trailer.World;
            TravelShellDef def = TravelShellDef.Get(trailer.Api);
            if (world.Side != EnumAppSide.Server || def.Cells.Count == 0 || !trailer.Alive) return false;
            int rot = TravelSite.RotOf(trailer.Pos.Yaw);
            var at = new BlockPos((int)Math.Floor(trailer.Pos.X), (int)Math.Round(trailer.Pos.Y), (int)Math.Floor(trailer.Pos.Z), trailer.Pos.Dimension);
            IPlayer player = (byEntity as EntityPlayer)?.Player;

            // the nearest place first; one step to the side or along, one up or down
            var tries = new List<(int cost, int x, int y, int z)>();
            for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) for (int z = -1; z <= 1; z++) tries.Add((Math.Abs(x) + Math.Abs(z) + 3 * Math.Abs(y), x, y, z));
            foreach (var (_, x, y, z) in tries.OrderBy(t => t.cost))
            {
                var site = new TravelSite(at.AddCopy(x, y, z), rot);
                if (!Fits(world, def, site, trailer, player, ref why)) continue;
                SetUp(world, def, site, trailer, player);
                return true;
            }
            return false;
        }

        static bool Fits(IWorldAccessor world, TravelShellDef def, in TravelSite site, EntityTrailer self, IPlayer player, ref string why)
        {
            IBlockAccessor ba = world.BlockAccessor;
            int carried = 0;
            for (int i = 0; i < TravelSite.InI; i++)
                for (int k = 0; k < TravelSite.InK; k++)
                {
                    BlockPos under = site.Cell(i, -1, k);
                    if (ba.GetBlock(under).SideIsSolid(ba, under, BlockFacing.indexUP)) carried++;
                }
            if (carried < GroundNeeded) return false;

            foreach (TravelShellDef.Cell c in def.Cells.Values) if (!Free(ba, site.Cell(c.I, c.J, c.K))) { why = "morvehicles:park-noroom"; return false; }
            for (int i = 0; i < TravelSite.InI; i++) for (int j = 1; j <= 2; j++) for (int k = 0; k < TravelSite.InK; k++)
                if (!Free(ba, site.Cell(i, j, k))) { why = "morvehicles:park-noroom"; return false; }

            if (Occupied(world, site, self, true)) { why = "morvehicles:park-occupied"; return false; }
            if (player != null && !Allowed(world, site, player)) { why = "morvehicles:park-claimed"; return false; }
            return true;
        }

        static bool Allowed(IWorldAccessor world, in TravelSite site, IPlayer player)
        {
            for (int i = -3; i <= 6; i += 3)
                for (int k = -1; k <= 3; k += 2)
                    if (!world.Claims.TryAccess(player, site.Cell(i, 0, k), EnumBlockAccessFlags.BuildOrBreak)) return false;
            return true;
        }

        /// <summary>Air, grass, snow, a loose stone: something that can go.</summary>
        static bool Free(IBlockAccessor ba, BlockPos pos)
        {
            if (!ba.IsValidPos(pos) || ba.GetChunkAtBlockPos(pos) == null) return false;
            if (ba.GetBlock(pos, BlockLayersAccess.Fluid).IsLiquid()) return false;
            Block b = ba.GetBlock(pos);
            if (b.Id == 0 || b.Replaceable >= 6000) return true;
            if (b.EntityClass != null) return false;
            Cuboidf[] boxes = b.GetCollisionBoxes(ba, pos);
            return boxes == null || boxes.Length == 0 || b.BlockMaterial == EnumBlockMaterial.Snow && boxes.All(x => x.Y2 <= 0.5f);
        }

        /// <summary>Somebody (or another vehicle) is where the shell goes, or with outside = false: inside of it.</summary>
        static bool Occupied(IWorldAccessor world, TravelSite site, Entity self, bool outside)
        {
            double front = outside ? 4.5 : 3.45, back = outside ? -3.5 : -2.45, half = outside ? 2 : 1.45, low = outside ? 0.05 : 0.9, high = outside ? 3.6 : 2.95;
            bool Hit(double x, double y0, double y1, double z, double r)
            {
                site.Local(x, z, out double f, out double l);
                return f + r > back && f - r < front && Math.Abs(l) - r < half && y1 > site.Base.Y + low && y0 < site.Base.Y + high;
            }
            Entity[] near = world.GetEntitiesAround(site.Base.ToVec3d().Add(0.5, 1, 0.5), 14, 8, e => e != self && e.Alive && (e is EntityAgent || e is EntityDirtBike || e is EntityTrailer));
            foreach (Entity e in near)
            {
                if (e.Pos.Dimension != site.Base.dimension) continue;
                double nose = 0, tail = 0, r = e.CollisionBox == null ? 0.3 : 0.5 * e.CollisionBox.XSize, h = e.CollisionBox?.YSize ?? 1;
                if (e is EntityDirtBike v) { nose = v.Physics?.Tuning.NoseOffset ?? 1; tail = v.Physics?.Tuning.TailOffset ?? -1; r = Math.Min(r, 0.5); }
                else if (e is EntityTrailer t) { nose = 0.6 * t.Spec.Length; tail = -t.Spec.Tail; r = 0.5; }
                double fx = Math.Sin(e.Pos.Yaw), fz = Math.Cos(e.Pos.Yaw);
                int n = nose > tail ? 6 : 0;
                for (int s = 0; s <= n; s++)
                {
                    double a = n == 0 ? 0 : tail + r + (nose - tail - 2 * r) * s / n;
                    if (Hit(e.Pos.X + fx * a, e.Pos.Y, e.Pos.Y + h, e.Pos.Z + fz * a, r)) return true;
                }
            }
            return false;
        }

        static void SetUp(IWorldAccessor world, TravelShellDef def, in TravelSite site, EntityTrailer trailer, IPlayer player)
        {
            IBlockAccessor ba = world.BlockAccessor;
            ITreeAttribute saved = trailer.Attributes.GetTreeAttribute(TreeKey);
            string color = trailer.Code.EndVariant();
            int lampsOff = saved?.GetInt("lampsoff") ?? 0;

            void Clear(BlockPos p)
            {
                Block b = ba.GetBlock(p);
                if (b.Id != 0) ba.BreakBlock(p, null, b.Replaceable >= 6000 ? 0 : 1);
            }
            for (int i = 0; i < TravelSite.InI; i++) for (int j = 2; j >= 1; j--) for (int k = 0; k < TravelSite.InK; k++) Clear(site.Cell(i, j, k));

            foreach (TravelShellDef.Cell c in def.Cells.Values.OrderBy(c => c.J))
            {
                BlockPos p = site.Cell(c.I, c.J, c.K);
                Clear(p);
                string kind = c.Kind == "lampon" && (lampsOff & 1 << (c.I & 15)) != 0 ? "lampoff" : c.Kind;
                Block shell = world.GetBlock(new AssetLocation(Domain, "travelshell-" + kind));
                if (shell == null) continue;
                ba.SetBlock(shell.Id, p);
                (ba.GetBlockEntity(p) as BlockEntityTravelShell)?.Set(c, site.Rot, color);
            }

            int turn = GameMath.Mod(360 - 90 * site.Rot, 360);
            if (saved?.GetTreeAttribute("cells") is TreeAttribute cells) PlaceSaved(world, cells, site, turn);
            else
                foreach (var (i, j, k, code) in def.Interior)
                {
                    Block b = world.GetBlock(new AssetLocation(code));
                    if (b != null) b = world.GetBlock(b.GetRotatedBlockCode(turn));
                    if (b == null) { world.Logger.Warning("[morvehicles] travelinterior.json: no block {0}", code); continue; }
                    ba.SetBlock(b.Id, site.Cell(i, j, k));
                }
            BlockPos m = site.Base;
            trailer.Die(EnumDespawnReason.Removed);
            world.PlaySoundAt(new AssetLocation("game:sounds/block/metaldoor-place"), m.X + 0.5, m.Y + 1, m.Z + 0.5, null, true, 20, 0.5f);
            world.Logger.Audit("{0} set up a travel trailer at {1}.", player?.PlayerName, m);
        }

        static void PlaceSaved(IWorldAccessor world, TreeAttribute cells, in TravelSite site, int turn)
        {
            IBlockAccessor ba = world.BlockAccessor;
            var later = new List<(BlockPos p, ITreeAttribute data)>();
            foreach (KeyValuePair<string, IAttribute> kv in cells)
            {
                string[] n = kv.Key.Split('_');
                if (kv.Value is not ITreeAttribute cell || n.Length != 3) continue;
                BlockPos p = site.Cell(int.Parse(n[0]), int.Parse(n[1]), int.Parse(n[2]));
                Block b = world.GetBlock(new AssetLocation(cell.GetString("code")));
                if (b == null)
                {
                    world.Logger.Warning("[morvehicles] A block in a travel trailer does not exist any more: {0}", cell.GetString("code"));
                    continue;
                }
                Block turned = world.GetBlock(b.GetRotatedBlockCode(turn)) ?? b;
                ba.SetBlock(turned.Id, p);
                if (cell.GetTreeAttribute("be") is ITreeAttribute data) later.Add((p, Turn(world, turned, data.Clone(), p, turn)));
            }
            foreach (var (p, data) in later)
            {
                BlockEntity be = ba.GetBlockEntity(p);
                if (be == null) continue;
                data.SetInt("posx", p.X); data.SetInt("posy", p.InternalY); data.SetInt("posz", p.Z);
                be.FromTreeAttributes(data, world);
                be.MarkDirty(true);
            }
        }

        /// <summary>What the game does with block entity data when it turns a schematic.</summary>
        static ITreeAttribute Turn(IWorldAccessor world, Block block, ITreeAttribute data, BlockPos p, int turn)
        {
            if (turn == 0 || block.EntityClass == null) return data;
            BlockEntity scratch = world.ClassRegistry.CreateBlockEntity(block.EntityClass);
            if (scratch is IRotatable r)
            {
                scratch.Pos = p.Copy();
                scratch.CreateBehaviors(block, world);
                r.OnTransformed(world, data, turn, new Dictionary<int, AssetLocation>(), new Dictionary<int, AssetLocation>(), null);
            }
            return data;
        }

        // ================================================================== packing up

        static long lastPack;

        /// <summary>Server: from a block of the shell back to a trailer on wheels, hitched when a vehicle stands ready.</summary>
        public static void PackUp(IWorldAccessor world, BlockPos part, IServerPlayer player)
        {
            // a held mouse button repeats the interaction
            long now = world.ElapsedMilliseconds;
            if (now - lastPack < 500 && now >= lastPack) return;
            lastPack = now;
            IBlockAccessor ba = world.BlockAccessor;
            if (player?.Entity == null || ba.GetBlockEntity(part) is not BlockEntityTravelShell be) return;
            TravelSite site = be.Site;
            TravelShellDef def = TravelShellDef.Get(world.Api);
            if (!Allowed(world, site, player)) { VehiclePickup.Error(player.Entity, "travel", "morvehicles:park-claimed"); return; }
            if (Occupied(world, site, null, false)) { VehiclePickup.Error(player.Entity, "travel", "morvehicles:pack-occupied"); return; }
            string color = be.Color;
            EntityProperties type = world.GetEntityType(new AssetLocation(Domain, "traveltrailer-" + color));
            if (type == null || world.ClassRegistry.CreateEntity(type) is not EntityTrailer trailer) return;

            // 1. read
            var cells = new TreeAttribute();
            int turn = 90 * site.Rot, lampsOff = 0;
            for (int i = 0; i < TravelSite.InI; i++) for (int j = 1; j <= 2; j++) for (int k = 0; k < TravelSite.InK; k++)
            {
                BlockPos p = site.Cell(i, j, k);
                Block b = ba.GetBlock(p);
                if (b.Id == 0) continue;
                AssetLocation code = b.GetRotatedBlockCode(turn);
                Block home = world.GetBlock(code) ?? b;
                var cell = new TreeAttribute();
                cell.SetString("code", home.Code.ToString());
                if (ba.GetBlockEntity(p) is BlockEntity inside)
                {
                    var data = new TreeAttribute();
                    inside.ToTreeAttributes(data);
                    cell["be"] = Turn(world, home, data.Clone(), p, turn);
                }
                cells[i + "_" + j + "_" + k] = cell;
            }
            foreach (TravelShellDef.Cell c in def.Cells.Values)
                if (c.Kind == "lampon" && ba.GetBlock(site.Cell(c.I, c.J, c.K)).Variant?["kind"] == "lampoff") lampsOff |= 1 << (c.I & 15);

            // 2. hand over
            var tree = new TreeAttribute();
            tree["cells"] = cells;
            tree.SetInt("lampsoff", lampsOff);
            trailer.Attributes[TreeKey] = tree;
            trailer.Pos.SetPos(site.Base.X + 0.5, site.Base.Y, site.Base.Z + 0.5);
            trailer.Pos.Dimension = site.Base.dimension;
            trailer.Pos.Yaw = site.Yaw;
            trailer.PositionBeforeFalling.Set(trailer.Pos.X, trailer.Pos.Y, trailer.Pos.Z);

            // 3. remove; the furniture first (nothing drops: the blocks are replaced, not broken)
            for (int j = 2; j >= 1; j--) for (int i = 0; i < TravelSite.InI; i++) for (int k = 0; k < TravelSite.InK; k++)
            {
                BlockPos p = site.Cell(i, j, k);
                if (ba.GetBlockId(p) != 0) ba.SetBlock(0, p);
            }
            foreach (TravelShellDef.Cell c in def.Cells.Values)
            {
                BlockPos p = site.Cell(c.I, c.J, c.K);
                if (ba.GetBlock(p) is BlockTravelShell && ba.GetBlockEntity(p) is BlockEntityTravelShell mine && mine.I == c.I && mine.J == c.J && mine.K == c.K) ba.SetBlock(0, p);
            }
            world.SpawnEntity(trailer);
            bool hitched = trailer.HitchNearest();
            world.PlaySoundAt(new AssetLocation("game:sounds/effect/latch"), site.Base.X + 0.5, site.Base.Y + 1, site.Base.Z + 0.5, null, true, 20, 0.9f);
            if (!hitched) VehiclePickup.Error(player.Entity, "travel", "morvehicles:pack-loose");
            world.Logger.Audit("{0} packed up a travel trailer at {1}.", player.PlayerName, site.Base);
        }

        // ================================================================== as an item

        /// <summary>Is there anything in the cupboards? With something in them it cannot be picked up: a whole household does not fit in a pocket.</summary>
        public static bool HasCargo(Entity trailer)
        {
            if (trailer.Attributes.GetTreeAttribute(TreeKey)?.GetTreeAttribute("cells") is not TreeAttribute cells) return false;
            foreach (KeyValuePair<string, IAttribute> kv in cells)
                if ((kv.Value as ITreeAttribute)?.GetTreeAttribute("be") is TreeAttribute be && HoldsItems(be, 0)) return true;
            return false;
        }

        static bool HoldsItems(TreeAttribute tree, int depth)
        {
            foreach (KeyValuePair<string, IAttribute> kv in tree)
            {
                if (kv.Value is ItemstackAttribute s && s.value != null && s.value.StackSize > 0) return true;
                if (depth < 4 && kv.Value is TreeAttribute t && HoldsItems(t, depth + 1)) return true;
            }
            return false;
        }

        public static void Save(Entity trailer, ItemStack stack)
        {
            if (trailer.Attributes.GetTreeAttribute(TreeKey) is ITreeAttribute t) stack.Attributes[TreeKey] = t.Clone();
        }

        public static void Load(Entity trailer, ItemStack stack)
        {
            if (stack?.Attributes.GetTreeAttribute(TreeKey) is ITreeAttribute t) trailer.Attributes[TreeKey] = t.Clone();
        }
    }
}
