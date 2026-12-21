using System;
using HarmonyLib;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// What the game only does for its bed blocks, for the bunk of a sleeper trailer:
    ///   client: the eyelids close while everybody sleeps (<see cref="ModSleeping"/> looks for a bed block entity);
    ///   server: no rain on the sleeper and warmth as in a closed room (the game looks for walls and a roof made of blocks).
    /// Without them (a future game version may rename things) the bunk still works, just without these two.
    /// </summary>
    public static class SleeperPatches
    {
        const string ClientId = "modernvehicles.sleeper.client", ServerId = "modernvehicles.sleeper.server";
        static Harmony client, server;

        public static void Apply(ICoreAPI api)
        {
            bool isClient = api.Side == EnumAppSide.Client;
            try
            {
                Type type = isClient ? typeof(ModSleeping) : typeof(EntityBehaviorBodyTemperature);
                string name = isClient ? "FastTick" : "updateBodyTemperature";
                var target = AccessTools.Method(type, name);
                if (target == null) { api.Logger.Warning("[modernvehicles] {0}.{1} not found: the sleeper trailer goes without it.", type.Name, name); return; }
                if (isClient)
                {
                    if (client != null) return;
                    var h = new Harmony(ClientId);
                    h.Patch(target, postfix: new HarmonyMethod(typeof(SleeperPatches), nameof(EyelidsPostfix)));
                    client = h;
                }
                else
                {
                    if (server != null) return;
                    var h = new Harmony(ServerId);
                    h.Patch(target, prefix: new HarmonyMethod(typeof(SleeperPatches), nameof(ShelterPrefix)), postfix: new HarmonyMethod(typeof(SleeperPatches), nameof(ShelterPostfix)));
                    server = h;
                }
            }
            catch (Exception e) { api.Logger.Warning("[modernvehicles] Sleeper trailer: {0}", e.Message); }
        }

        public static void Remove(EnumAppSide side)
        {
            Harmony h = side == EnumAppSide.Client ? client : server;
            try { h?.UnpatchAll(h.Id); } catch { }
            if (side == EnumAppSide.Client) client = null; else server = null;
        }

        /// <summary>The original has just opened the eyes by 0.35 a second: undo that and close them by 0.1, as in a bed.</summary>
        static void EyelidsPostfix(ModSleeping __instance, float dt, ref float ___sleepLevel, ICoreClientAPI ___capi)
        {
            if (___capi == null || !__instance.AllSleeping || !(___capi.World?.Player?.Entity?.MountedOn is SleeperBunk)) return;
            ___sleepLevel = GameMath.Clamp(___sleepLevel + 0.45f * dt, 0f, 0.99f);
        }

        static void ShelterPrefix(EntityBehaviorBodyTemperature __instance, ref bool ___inEnclosedRoom, out float __state)
        {
            __state = -1;
            if (!((__instance.entity as EntityAgent)?.MountedOn is SleeperBunk)) return;
            ___inEnclosedRoom = true;
            __state = __instance.Wetness;
            // indoors one hour dries as much as the game takes off without a fire
            double h = __instance.entity.World.Calendar.TotalHours - __instance.LastWetnessUpdateTotalHours;
            if (h > 0) __state = Math.Max(0, __state - (float)h);
        }

        static void ShelterPostfix(EntityBehaviorBodyTemperature __instance, float __state)
        {
            if (__state >= 0 && __instance.Wetness > __state) __instance.Wetness = __state;
        }
    }
}
