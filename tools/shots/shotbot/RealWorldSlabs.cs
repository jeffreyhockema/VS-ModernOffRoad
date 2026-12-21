using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;

namespace ShotBot;

/// <summary>
/// Real World treats blocks on its half slabs specially (drawn lower, slabs filled), but only in its own maps, and the rig's world
/// is a normal one. With that mod loaded this switches the same code on here as well, so what is tested is what a player gets.
/// </summary>
public class RealWorldSlabsSystem : ModSystem
{
    public override double ExecuteOrder() => 0.72;

    public override void AssetsFinalize(ICoreAPI api)
    {
        if (!api.ModLoader.IsModEnabled("realworld")) return;
        Type t = Slabs(api);
        t.GetMethod("Patch").Invoke(null, new object[] { api, Mod.Logger });
        api.Logger.Notification("[shotbot] Real World's slab patches are on ({0}).", api.Side);
    }

    static Type Slabs(ICoreAPI api) => api.ModLoader.Systems.Select(m => m.GetType().Assembly.GetType("RealWorld.Blocks.TerrainSlabs", false)).FirstOrDefault(x => x != null);

    /// <summary>
    /// Server console: /slabcheck. Sets a travel trailer up on a plain of half slabs high in the air, facing each way, and says how many of its
    /// blocks Real World would draw lower and how many slabs under it are full blocks now (both should be 0). Needs no client.
    /// </summary>
    public override void StartServerSide(ICoreServerAPI api)
    {
        api.ChatCommands.Create("slabcheck").WithDescription("ShotBot: travel trailer on half slabs").RequiresPrivilege(Privilege.controlserver).HandleWith(_ =>
        {
            int cx = api.WorldManager.MapSizeX / 64, cz = api.WorldManager.MapSizeZ / 64;
            api.WorldManager.LoadChunkColumnPriority(cx - 1, cz - 1, cx + 1, cz + 1, new ChunkLoadOptions { KeepLoaded = true, OnLoaded = () => api.Event.RegisterCallback(_ => Check(api, cx * 32 + 16, cz * 32 + 16), 500) });
            return TextCommandResult.Success("loading");
        });
    }

    static void Check(ICoreServerAPI api, int x, int z)
    {
        const BindingFlags any = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
        IBlockAccessor ba = api.World.BlockAccessor;
        Type slabs = Slabs(api);
        MethodInfo lowered = slabs?.GetMethod("Lowered", any, new[] { typeof(IBlockAccessor), typeof(BlockPos) });
        int slab = api.World.GetBlock(new AssetLocation("realworld:roadslab-asphalt")).Id, stone = api.World.GetBlock(new AssetLocation("game:rock-granite")).Id;
        for (int turn = 0; turn < 4; turn++)
        {
            int y = 180;
            for (int dx = -12; dx <= 12; dx++) for (int dz = -12; dz <= 12; dz++) for (int dy = 0; dy < 8; dy++)
                ba.SetBlock(dy == 0 ? stone : dy == 1 ? slab : 0, new BlockPos(x + dx, y + dy, z + dz, 0));
            Entity e = api.World.ClassRegistry.CreateEntity(api.World.GetEntityType(new AssetLocation("modernvehicles:traveltrailer-red")));
            e.Pos.SetPos(x + 0.5, y + 1.5, z + 0.5);
            e.Pos.Yaw = turn * GameMath.PIHALF;
            api.World.SpawnEntity(e);
            var a = new object[] { e, null, null };
            bool ok = (bool)e.GetType().Assembly.GetType("DirtBike.TravelPark").GetMethod("TryPark").Invoke(null, a);
            int shell = 0, low = 0, full = 0, reach = 0;
            var kinds = new SortedSet<string>();
            for (int dx = -12; dx <= 12; dx++) for (int dz = -12; dz <= 12; dz++)
            {
                if (ba.GetBlock(new BlockPos(x + dx, y + 1, z + dz, 0)).Id != slab) full++;
                for (int dy = 1; dy < 8; dy++)
                {
                    var p = new BlockPos(x + dx, y + dy, z + dz, 0);
                    Block b = ba.GetBlock(p);
                    if (b.Code?.Domain != "modernvehicles") continue;
                    shell++;
                    if (lowered != null && (bool)lowered.Invoke(null, new object[] { ba, p })) { low++; kinds.Add(b.Code.Path); }
                    if (dy == 2 && ba.GetBlockEntity(p) is BlockEntity be && be.GetType().GetField("Low")?.GetValue(be) is true) reach++;
                }
            }
            api.Logger.Notification("[slabcheck] turn {0}: set up {1} {2}; {3} blocks, {4} drawn lower ({5}); {6} slabs filled; {7} pieces reach down to the slabs", turn, ok, a[2], shell, low, string.Join(" ", kinds), full, reach);
            if (e.Alive) e.Die(EnumDespawnReason.Removed);
        }
        api.Logger.Notification("[slabcheck] done");
    }
}
