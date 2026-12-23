using System;
using System.Collections.Generic;
using System.Globalization;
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
        const string Domain = "modernvehicles";

        /// <summary>A block code saved by an older version (mod id morvehicles in 0.600 to 0.700) under the current mod id.</summary>
        static AssetLocation Saved(string code)
        {
            var loc = new AssetLocation(code);
            if (loc.Domain == "morvehicles") loc.Domain = Domain;
            return loc;
        }
        /// <summary>Of the 18 columns under the floor so many may lie deeper than half a block.</summary>
        const int HolesAllowed = 2;
        /// <summary>So many half slabs may stick up under it; they are taken out and put back when it leaves.</summary>
        const int SlabsAllowed = 6;
        /// <summary>Deeper than this below the wheels does not count as level, and nobody steps up that far.</summary>
        const float Half = 0.56f;

        // ================================================================== setting up

        /// <summary>Server: sets it up where it stands or up to a block beside it. False and the reason when there is no place for it.</summary>
        public static bool TryPark(EntityTrailer trailer, EntityAgent byEntity, out string why)
        {
            why = "modernvehicles:park-ground";
            IWorldAccessor world = trailer.World;
            TravelShellDef def = TravelShellDef.Get(trailer.Api);
            if (world.Side != EnumAppSide.Server || def.Cells.Count == 0 || !trailer.Alive) return false;
            int rot = TravelSite.RotOf(trailer.Pos.Yaw);
            var at = new BlockPos((int)Math.Floor(trailer.Pos.X), (int)Math.Round(trailer.Pos.Y), (int)Math.Floor(trailer.Pos.Z), trailer.Pos.Dimension);
            IPlayer player = (byEntity as EntityPlayer)?.Player;
            if (TravelLocks.HitchLockedFor(trailer, player)) { why = "modernvehicles:hitch-locked"; return false; }

            // the most level place, then the nearest: up to two steps to the side or along, one up or down
            why = null;
            var tries = new List<(double cost, TravelSite site)>();
            for (int x = -2; x <= 2; x++) for (int z = -2; z <= 2; z++)
            {
                if (Math.Abs(x) + Math.Abs(z) > 2) continue;
                for (int y = -1; y <= 1; y++)
                {
                    var site = new TravelSite(at.AddCopy(x, y, z), rot);
                    if (Level(world.BlockAccessor, site, out double uneven, ref why)) tries.Add((0.4 * (Math.Abs(x) + Math.Abs(z)) + 4 * uneven, site));
                }
            }
            why ??= "modernvehicles:park-ground";
            foreach (var (_, site) in tries.OrderBy(t => t.cost))
            {
                if (!Fits(world, def, site, trailer, player, ref why)) continue;
                SetUp(world, def, site, trailer, player);
                return true;
            }
            return false;
        }

        /// <summary>
        /// How high the ground stands under a cell, against the bottom of that cell: 0 = level with it, -0.5 = a half slab below it,
        /// +0.5 = a half slab in it, -3 = nothing near; NaN = something bigger is in the cell. By what one can stand on, not by whether the
        /// block calls its top solid: half slabs do that as well.
        /// </summary>
        static float Ground(IBlockAccessor ba, BlockPos cell)
        {
            if (Slab(ba, cell) is float high) return high;
            return Free(ba, cell) ? GroundUnder(ba, cell) : float.NaN;
        }

        internal static float GroundUnder(IBlockAccessor ba, BlockPos cell)
        {
            BlockPos p = cell.Copy();
            for (int d = 1; d <= 2; d++)
            {
                p.Y--;
                Cuboidf[] boxes = ba.GetBlock(p).GetCollisionBoxes(ba, p);
                if (boxes != null && boxes.Length > 0) return boxes.Max(b => b.Y2) - d;
            }
            return -3;
        }

        /// <summary>A block without contents that is no higher than half: its height; null = something else.</summary>
        static float? Slab(IBlockAccessor ba, BlockPos p)
        {
            if (ba.GetBlock(p, BlockLayersAccess.Fluid).IsLiquid()) return null;   // the shell piece would stand in the water
            Block b = ba.GetBlock(p);
            if (b.Id == 0 || b.Replaceable >= 6000 || b.EntityClass != null || b is BlockTravelShell) return null;
            Cuboidf[] boxes = b.GetCollisionBoxes(ba, p);
            if (boxes == null || boxes.Length == 0) return null;
            float top = boxes.Max(x => x.Y2);
            return top <= 0.51f ? top : null;
        }

        /// <summary>Mostly level under the floor, firm under the wheels, and a way up to the door.</summary>
        static bool Level(IBlockAccessor ba, in TravelSite site, out double uneven, ref string why)
        {
            uneven = 0;
            int holes = 0, slabs = 0;
            for (int i = 0; i < TravelSite.InI; i++)
                for (int k = 0; k < TravelSite.InK; k++)
                {
                    float h = Ground(ba, site.Cell(i, 0, k));
                    if (float.IsNaN(h)) { why ??= "modernvehicles:park-ground"; return false; }
                    // better a little timber under the wheels than the wheels in the ground
                    uneven += (h > 0 ? 2 * h : Math.Min(1, -h)) / (TravelSite.InI * TravelSite.InK);
                    if (h > 0.02f) slabs++;
                    if (h < -Half) { holes++; if (i == 3 && k != 1) holes += HolesAllowed; }
                }
            if (holes > HolesAllowed || slabs > SlabsAllowed) { why ??= "modernvehicles:park-ground"; return false; }
            // the step stands in cell 2, 0, -1 (a slab there goes); in front of it one must be able to stand
            float step = Slab(ba, site.Cell(2, 0, -1)) != null ? 0 : Ground(ba, site.Cell(2, 0, -1)), front = Ground(ba, site.Cell(2, 0, -2));
            if (step >= -Half && front >= step - Half) return true;
            why = "modernvehicles:park-door";
            return false;
        }

        static bool Fits(IWorldAccessor world, TravelShellDef def, in TravelSite site, EntityTrailer self, IPlayer player, ref string why)
        {
            IBlockAccessor ba = world.BlockAccessor;
            foreach (TravelShellDef.Cell c in def.Cells.Values)
            {
                BlockPos p = site.Cell(c.I, c.J, c.K);
                if (!Free(ba, p) && !(c.J == 0 && Slab(ba, p) != null)) { why = "modernvehicles:park-noroom"; return false; }
            }
            for (int i = 0; i < TravelSite.InI; i++) for (int j = 1; j <= 2; j++) for (int k = 0; k < TravelSite.InK; k++)
                if (!Free(ba, site.Cell(i, j, k))) { why = "modernvehicles:park-noroom"; return false; }

            if (Occupied(world, site, self, true)) { why = "modernvehicles:park-occupied"; return false; }
            if (player != null && !Allowed(world, def, site, player)) { why = "modernvehicles:park-claimed"; return false; }
            return true;
        }

        /// <summary>The player may build in every cell the trailer takes or clears (a claim between sample points would be missed).</summary>
        static bool Allowed(IWorldAccessor world, TravelShellDef def, in TravelSite site, IPlayer player)
        {
            foreach (TravelShellDef.Cell c in def.Cells.Values)
                if (!world.Claims.TryAccess(player, site.Cell(c.I, c.J, c.K), EnumBlockAccessFlags.BuildOrBreak)) return false;
            for (int i = 0; i < TravelSite.InI; i++) for (int j = 1; j <= 2; j++) for (int k = 0; k < TravelSite.InK; k++)
                if (!world.Claims.TryAccess(player, site.Cell(i, j, k), EnumBlockAccessFlags.BuildOrBreak)) return false;
            return true;
        }

        /// <summary>Air, grass, snow, a loose stone: something that can go.</summary>
        /// <summary>Does a padlock on a block of the trailer, its shell or what stands inside, keep the player out?</summary>
        static bool Locked(IWorldAccessor world, TravelShellDef def, in TravelSite site, IPlayer player)
        {
            foreach (TravelShellDef.Cell c in def.Cells.Values) if (TravelLocks.LockedFor(world, site.Cell(c.I, c.J, c.K), player)) return true;
            for (int i = 0; i < TravelSite.InI; i++) for (int j = 1; j <= 2; j++) for (int k = 0; k < TravelSite.InK; k++)
                if (TravelLocks.LockedFor(world, site.Cell(i, j, k), player)) return true;
            return false;
        }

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
                string under = c.J == 0 && Slab(ba, p) != null ? ba.GetBlock(p).Code.ToString() : null;
                if (under != null) ba.SetBlock(0, p); else Clear(p);
                string kind = c.Kind == "lampon" && (lampsOff & 1 << (c.I & 15)) != 0 ? "lampoff" : c.Kind;
                Block shell = world.GetBlock(new AssetLocation(Domain, "travelshell-" + kind));
                if (shell == null) continue;
                ba.SetBlock(shell.Id, p);
                (ba.GetBlockEntity(p) as BlockEntityTravelShell)?.Set(c, site.Rot, color, under);
            }

            int turn = GameMath.Mod(360 - 90 * site.Rot, 360);
            if (saved?.GetTreeAttribute("cells") is TreeAttribute cells) PlaceSaved(world, cells, site, turn);
            else
                foreach (var (i, j, k, code) in def.Interior)
                {
                    Block b = world.GetBlock(new AssetLocation(code));
                    if (b != null) b = world.GetBlock(b.GetRotatedBlockCode(turn));
                    if (b == null) { world.Logger.Warning("[modernvehicles] travelinterior.json: no block {0}", code); continue; }
                    ba.SetBlock(b.Id, site.Cell(i, j, k));
                }
            // placing a block clears its reinforcement: the records go back on once everything stands
            if (saved?.GetTreeAttribute(TravelLocks.ShellKey) is ITreeAttribute shellLocks)
                foreach (KeyValuePair<string, IAttribute> kv in shellLocks)
                    if (kv.Value is ITreeAttribute rec && CellOf(kv.Key, out int ci, out int cj, out int ck) && def.At(ci, cj, ck) != null) TravelLocks.Write(world, site.Cell(ci, cj, ck), rec);
            BlockPos m = site.Base;
            trailer.Die(EnumDespawnReason.Removed);
            world.PlaySoundAt(new AssetLocation("game:sounds/block/metaldoor-place"), m.X + 0.5, m.Y + 1, m.Z + 0.5, null, true, 20, 0.5f);
            world.Logger.Audit("{0} set up a travel trailer at {1}.", player?.PlayerName, m);
        }

        static void PlaceSaved(IWorldAccessor world, TreeAttribute cells, in TravelSite site, int turn)
        {
            IBlockAccessor ba = world.BlockAccessor;
            var later = new List<(BlockPos p, ITreeAttribute data)>();
            var locks = new List<(BlockPos p, ITreeAttribute rec)>();
            foreach (KeyValuePair<string, IAttribute> kv in cells)
            {
                if (kv.Value is not ITreeAttribute cell || !CellOf(kv.Key, out int ci, out int cj, out int ck)) continue;
                BlockPos p = site.Cell(ci, cj, ck);
                Block b = world.GetBlock(Saved(cell.GetString("code")));
                if (b == null)
                {
                    world.Logger.Warning("[modernvehicles] A block in a travel trailer does not exist any more: {0}", cell.GetString("code"));
                    continue;
                }
                Block turned = world.GetBlock(b.GetRotatedBlockCode(turn)) ?? b;
                ba.SetBlock(turned.Id, p);
                if (cell.GetTreeAttribute("be") is ITreeAttribute data) later.Add((p, Turn(world, turned, data.Clone(), p, turn)));
                if (cell.GetTreeAttribute(TravelLocks.CellKey) is ITreeAttribute rec) locks.Add((p, rec));
            }
            foreach (var (p, rec) in locks) TravelLocks.Write(world, p, rec);
            foreach (var (p, data) in later)
            {
                BlockEntity be = ba.GetBlockEntity(p);
                if (be == null) continue;
                data.SetInt("posx", p.X); data.SetInt("posy", p.InternalY); data.SetInt("posz", p.Z);
                // another mod's block entity may not read its old data: keep its block, finish the rest of the camp
                try { be.FromTreeAttributes(data, world); }
                catch (Exception e) { world.Logger.Error("[modernvehicles] Could not restore {0} in a travel trailer at {1}: {2}", be.Block?.Code, p, e); }
                be.MarkDirty(true);
            }
        }

        /// <summary>Cell numbers from a saved key "i_j_k" (the drawbar cells are negative).</summary>
        static bool CellOf(string key, out int i, out int j, out int k)
        {
            string[] n = key.Split('_');
            i = j = k = 0;
            return n.Length == 3
                && int.TryParse(n[0], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out i)
                && int.TryParse(n[1], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out j)
                && int.TryParse(n[2], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out k);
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

        static readonly Dictionary<string, long> lastPack = new Dictionary<string, long>();

        /// <summary>Server: from a block of the shell back to a trailer on wheels, hitched when a vehicle stands ready.</summary>
        public static void PackUp(IWorldAccessor world, BlockPos part, IServerPlayer player)
        {
            // a held mouse button repeats the interaction
            long now = world.ElapsedMilliseconds;
            string uid = player?.PlayerUID ?? "";
            if (lastPack.TryGetValue(uid, out long last) && now - last < 500 && now >= last) return;
            lastPack[uid] = now;
            IBlockAccessor ba = world.BlockAccessor;
            if (player?.Entity == null || ba.GetBlockEntity(part) is not BlockEntityTravelShell be) return;
            TravelSite site = be.Site;
            TravelShellDef def = TravelShellDef.Get(world.Api);
            if (!Allowed(world, def, site, player)) { VehiclePickup.Error(player.Entity, "travel", "modernvehicles:park-claimed"); return; }
            if (Occupied(world, site, null, false)) { VehiclePickup.Error(player.Entity, "travel", "modernvehicles:pack-occupied"); return; }
            if (Locked(world, def, site, player)) { VehiclePickup.Error(player.Entity, "travel", "modernvehicles:pack-locked"); return; }
            string color = be.Color;
            EntityProperties type = world.GetEntityType(new AssetLocation(Domain, "traveltrailer-" + color));
            if (type == null || world.ClassRegistry.CreateEntity(type) is not EntityTrailer trailer) return;

            // 1. read
            var cells = new TreeAttribute();
            var shellLocks = new TreeAttribute();
            var reinforced = new List<BlockPos>();
            int turn = 90 * site.Rot, lampsOff = 0;
            for (int i = 0; i < TravelSite.InI; i++) for (int j = 1; j <= 2; j++) for (int k = 0; k < TravelSite.InK; k++)
            {
                BlockPos p = site.Cell(i, j, k);
                Block b = ba.GetBlock(p, BlockLayersAccess.Solid);   // water that ran in is not furniture
                if (b.Id == 0) continue;
                AssetLocation code = b.GetRotatedBlockCode(turn);
                Block home = world.GetBlock(code) ?? b;
                var cell = new TreeAttribute();
                cell.SetString("code", home.Code.ToString());
                if (TravelLocks.Read(world, p) is TreeAttribute rec) { cell[TravelLocks.CellKey] = rec; reinforced.Add(p); }
                if (ba.GetBlockEntity(p) is BlockEntity inside)
                {
                    var data = new TreeAttribute();
                    inside.ToTreeAttributes(data);
                    cell["be"] = Turn(world, home, data.Clone(), p, turn);
                }
                cells[i + "_" + j + "_" + k] = cell;
            }
            foreach (TravelShellDef.Cell c in def.Cells.Values)
            {
                BlockPos p = site.Cell(c.I, c.J, c.K);
                if (c.Kind == "lampon" && ba.GetBlock(p).Variant?["kind"] == "lampoff") lampsOff |= 1 << (c.I & 15);
                if (ba.GetBlockEntity(p) is BlockEntityTravelShell own && own.I == c.I && own.J == c.J && own.K == c.K && TravelLocks.Read(world, p) is TreeAttribute rec)
                {
                    rec.SetBool("hitch", c.Kind == "tongue");
                    shellLocks[c.I + "_" + c.J + "_" + c.K] = rec;
                    reinforced.Add(p);
                }
            }
            if (reinforced.Count > 0 && !TravelLocks.CanCarry(world)) { VehiclePickup.Error(player.Entity, "travel", "modernvehicles:pack-reinforced"); return; }

            // 2. hand over
            var tree = new TreeAttribute();
            tree["cells"] = cells;
            tree.SetInt("lampsoff", lampsOff);
            if (shellLocks.Count > 0) tree[TravelLocks.ShellKey] = shellLocks;
            trailer.Attributes[TreeKey] = tree;
            trailer.Pos.SetPos(site.Base.X + 0.5, site.Base.Y, site.Base.Z + 0.5);
            trailer.Pos.Dimension = site.Base.dimension;
            trailer.Pos.Yaw = site.Yaw;
            trailer.PositionBeforeFalling.Set(trailer.Pos.X, trailer.Pos.Y, trailer.Pos.Z);

            // 3. remove; the furniture first (nothing drops: the blocks are replaced, not broken)
            for (int j = 2; j >= 1; j--) for (int i = 0; i < TravelSite.InI; i++) for (int k = 0; k < TravelSite.InK; k++)
            {
                BlockPos p = site.Cell(i, j, k);
                if (ba.GetBlock(p, BlockLayersAccess.Solid).Id == 0) continue;
                // everything was read above: a block entity that fails on removal must not stop the pack-up halfway
                try { ba.SetBlock(0, p); }
                catch (Exception e) { world.Logger.Error("[modernvehicles] Removing {0} while packing up a travel trailer at {1} failed: {2}", ba.GetBlock(p).Code, p, e); }
            }
            foreach (TravelShellDef.Cell c in def.Cells.Values)
            {
                BlockPos p = site.Cell(c.I, c.J, c.K);
                if (ba.GetBlock(p) is BlockTravelShell && ba.GetBlockEntity(p) is BlockEntityTravelShell mine && mine.I == c.I && mine.J == c.J && mine.K == c.K)
                    ba.SetBlock(mine.Under == null ? 0 : world.GetBlock(Saved(mine.Under))?.Id ?? 0, p);
            }
            foreach (BlockPos p in reinforced) TravelLocks.Clear(world, p);
            world.SpawnEntity(trailer);
            bool hitched = trailer.HitchNearest();
            world.PlaySoundAt(new AssetLocation("game:sounds/effect/latch"), site.Base.X + 0.5, site.Base.Y + 1, site.Base.Z + 0.5, null, true, 20, 0.9f);
            if (!hitched) VehiclePickup.Error(player.Entity, "travel", "modernvehicles:pack-loose");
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
