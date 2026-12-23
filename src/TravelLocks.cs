using System;
using System.Collections.Generic;
using System.Reflection;
using HarmonyLib;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// The game's reinforcement and padlocks (plumb and square, padlock) on a travel trailer. They belong to block positions, kept
    /// per chunk by <see cref="ModSystemBlockReinforcement"/>, so on their own they would stay behind when the trailer is packed up,
    /// and somebody else could open a locked cupboard after setting it up again. Here they travel along: packing up reads the record
    /// of every block of the trailer into its saved attributes and clears it where it stood; setting up writes them back at the new
    /// place. Somebody a lock keeps out of a block of the trailer cannot pack it up.
    ///
    /// A padlock on the drawbar locks the hitch: while it is set up nobody else can pack it up, and on wheels nobody else can hitch,
    /// unhitch, set up or pick it up. A padlock on the door keeps the door shut for others. "Nobody else" is the game's own rule
    /// for padlocks: the player who locked it, the group it was locked for, and those they granted use (/bre grant).
    ///
    /// The game has no public way to write a record for a player who is not there, so writing goes through two of its protected
    /// methods; if a later game version renames them, packing up a trailer that carries reinforcement is refused instead.
    /// </summary>
    public static class TravelLocks
    {
        public const string ShellKey = "shellreinf", CellKey = "reinf";

        static MethodInfo readChunk, writeChunk, localIndex;
        static bool looked;

        static bool CanWrite()
        {
            if (!looked)
            {
                looked = true;
                Type t = typeof(ModSystemBlockReinforcement);
                readChunk = AccessTools.Method(t, "getOrCreateReinforcmentsAt", new[] { typeof(BlockPos) });
                writeChunk = AccessTools.Method(t, "SaveReinforcments", new[] { typeof(Dictionary<int, BlockReinforcement>), typeof(BlockPos) });
                localIndex = AccessTools.Method(t, "toLocalIndex", new[] { typeof(BlockPos) });
            }
            return readChunk != null && writeChunk != null && localIndex != null;
        }

        static ModSystemBlockReinforcement Sys(IWorldAccessor world) => world.Api.ModLoader.GetModSystem<ModSystemBlockReinforcement>();

        /// <summary>True if a padlock on this block keeps the player out.</summary>
        public static bool LockedFor(IWorldAccessor world, BlockPos p, IPlayer player) => player != null && Sys(world)?.IsLockedForInteract(p, player) == true;

        /// <summary>The record at a block as a tree, or null if there is none. Reads only.</summary>
        public static TreeAttribute Read(IWorldAccessor world, BlockPos p)
        {
            BlockReinforcement r = Sys(world)?.GetReinforcment(p);
            if (r == null) return null;
            var t = new TreeAttribute();
            t.SetInt("strength", r.Strength);
            if (r.PlayerUID != null) t.SetString("uid", r.PlayerUID);
            if (r.LastPlayername != null) t.SetString("name", r.LastPlayername);
            t.SetBool("locked", r.Locked);
            if (r.LockedByItemCode != null) t.SetString("lockitem", r.LockedByItemCode);
            t.SetInt("group", r.GroupUid);
            if (r.LastGroupname != null) t.SetString("groupname", r.LastGroupname);
            return t;
        }

        /// <summary>False when a record would be lost on the way: the game's methods to write it back are not there.</summary>
        public static bool CanCarry(IWorldAccessor world) => Sys(world) == null || CanWrite();

        public static void Clear(IWorldAccessor world, BlockPos p) => Sys(world)?.ClearReinforcement(p);

        /// <summary>Writes a record read by <see cref="Read"/> back, at a block placed already (placing a block clears its record).</summary>
        public static void Write(IWorldAccessor world, BlockPos p, ITreeAttribute t)
        {
            ModSystemBlockReinforcement sys = Sys(world);
            if (t == null || sys == null) return;
            if (!CanWrite())
            {
                world.Logger.Warning("[modernvehicles] Cannot put back the reinforcement of a travel trailer block at {0}: this game version has no way to write it.", p);
                return;
            }
            try
            {
                if (readChunk.Invoke(sys, new object[] { p }) is not Dictionary<int, BlockReinforcement> all) return;
                all[(int)localIndex.Invoke(sys, new object[] { p })] = new BlockReinforcement
                {
                    Strength = t.GetInt("strength"),
                    PlayerUID = t.GetString("uid"),
                    LastPlayername = t.GetString("name"),
                    Locked = t.GetBool("locked"),
                    LockedByItemCode = t.GetString("lockitem"),
                    GroupUid = t.GetInt("group"),
                    LastGroupname = t.GetString("groupname"),
                };
                writeChunk.Invoke(sys, new object[] { all, p });
            }
            catch (Exception e) { world.Logger.Error("[modernvehicles] Putting back the reinforcement of a travel trailer block at {0} failed: {1}", p, e); }
        }

        /// <summary>
        /// For a trailer on wheels: is its hitch locked for this player (a padlock was on the drawbar when it was packed up)?
        /// The same rule as <see cref="ModSystemBlockReinforcement.IsLockedForInteract"/>.
        /// </summary>
        public static bool HitchLockedFor(Entity trailer, IPlayer player)
        {
            if (player == null || trailer?.Attributes.GetTreeAttribute(TravelPark.TreeKey)?.GetTreeAttribute(ShellKey) is not ITreeAttribute shell) return false;
            foreach (KeyValuePair<string, IAttribute> kv in shell)
            {
                if (kv.Value is not ITreeAttribute r || !r.GetBool("locked") || !r.GetBool("hitch")) continue;
                string uid = r.GetString("uid");
                int group = r.GetInt("group");
                if (uid == player.PlayerUID || (group != 0 && player.GetGroup(group) != null)) continue;
                ModSystemBlockReinforcement sys = trailer.Api.ModLoader.GetModSystem<ModSystemBlockReinforcement>();
                if (sys != null && (sys.GetAccessFlags(uid, group, player) & EnumBlockAccessFlags.Use) != 0) continue;
                if (player.WorldData.CurrentGameMode == EnumGameMode.Creative && player.HasPrivilege(Privilege.commandplayer)) continue;
                return true;
            }
            return false;
        }
    }
}
