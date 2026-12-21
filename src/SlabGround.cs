using System;
using System.Linq;
using System.Reflection;
using Vintagestory.API.Common;

namespace DirtBike
{
    /// <summary>
    /// The parked travel trailer on the half slabs of a Real World map. That mod draws a block without a solid side half a block
    /// lower when it stands on one of its half slabs, together with everything stacked on it, and turns the slab under any other
    /// block into a full one. Right for a chest, wrong for a trailer of a hundred blocks: its door column and drawbar sank by half a
    /// block and the road under the rest of it rose. The trailer deals with low ground itself (<see cref="TravelPark"/>,
    /// <see cref="BlockEntityTravelShell.Low"/>), so its blocks join those that Real World leaves alone, like doors and ladders.
    /// </summary>
    public class SlabGroundSystem : ModSystem
    {
        const string Slabs = "realworld";

        /// <summary>After Real World has sorted the blocks (0.7).</summary>
        public override double ExecuteOrder() => 0.75;

        public override void AssetsFinalize(ICoreAPI api)
        {
            if (!api.ModLoader.IsModEnabled(Slabs)) return;
            try
            {
                const BindingFlags any = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
                Type t = api.ModLoader.Systems.Select(m => m.GetType().Assembly.GetType("RealWorld.Blocks.TerrainSlabs", false)).FirstOrDefault(x => x != null);
                if (t?.GetField("offsets", any)?.GetValue(null) is not bool[] lowered || t.GetField("attached", any)?.GetValue(null) is not bool[] left)
                {
                    api.Logger.Warning("[modernvehicles] This version of Real World sorts its slabs differently: a travel trailer set up on half slabs may look torn apart.");
                    return;
                }
                int n = 0;
                foreach (Block b in api.World.Blocks)
                    if (b is BlockTravelShell && b.BlockId < lowered.Length && b.BlockId < left.Length) { lowered[b.BlockId] = false; left[b.BlockId] = true; n++; }
                api.Logger.Notification("[modernvehicles] Real World leaves {0} travel trailer blocks where they are on half slabs.", n);
            }
            catch (Exception e) { api.Logger.Warning("[modernvehicles] Travel trailers on Real World's half slabs: {0}", e.Message); }
        }
    }
}
