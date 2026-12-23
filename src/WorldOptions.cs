using System;
using System.Globalization;
using Vintagestory.API.Common;

namespace DirtBike
{
    /// <summary>The mod's tab on the world creation screen (worldconfig.json at the root of the mod). Worlds made before it have none of the keys: they get the defaults.</summary>
    public static class WorldOptions
    {
        public static bool Starter(IWorldAccessor world) => Bool(world, "morvStarter", true);
        public static string StarterVehicle(IWorldAccessor world) => world.Config.GetString("morvStarterVehicle", "clunker");
        public static bool Fuel(IWorldAccessor world) => Bool(world, "morvFuel", true);

        static string fuelUseText;
        static float fuelUse = 1;

        /// <summary>The world's fuel use factor, 0..100. Asked every tick for every running vehicle: parsed again only when the text changed.</summary>
        public static float FuelUse(IWorldAccessor world)
        {
            string text = world.Config.GetString("morvFuelUse", "1");
            if (text == fuelUseText) return fuelUse;
            fuelUse = float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float f) && f >= 0 && float.IsFinite(f) ? Math.Min(f, 100f) : 1f;
            fuelUseText = text;
            return fuelUse;
        }

        /// <summary>The screen stores booleans, the /worldconfig command and hand-written server files may store text.</summary>
        static bool Bool(IWorldAccessor world, string key, bool def)
        {
            object v = world.Config[key]?.GetValue();
            return v switch { null => def, bool b => b, string s => bool.TryParse(s, out bool p) ? p : def, _ => def };
        }
    }
}
