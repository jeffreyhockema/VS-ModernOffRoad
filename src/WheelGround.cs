using System;
using DirtBike.Sim;
using Vintagestory.API.Common;

namespace DirtBike
{
    /// <summary>
    /// Ground height under a drawn wheel, for the suspension animation (client, presentation only; every vehicle near the
    /// camera has one, simulated here or not). The floor tops of the columns under a 0.7 block square around the wheel are
    /// averaged by the area they share with it, so the height changes continuously as the wheel rolls over a block edge.
    /// </summary>
    public sealed class WheelGround
    {
        const double HalfPatch = 0.35;
        readonly VoxelTerrain terrain;

        public WheelGround(IWorldAccessor world, bool onSnow = false)
        {
            // own instance: the ride model's terrain belongs to the physics tick
            terrain = new VoxelTerrain(world) { AllowWater = false, ReachUp = 0.9, KeepTicks = 15, OnSnow = onSnow };
        }

        /// <summary>Once per frame, before the queries.</summary>
        public void Begin(int dimension, bool throughLeaves)
        {
            terrain.Dimension = dimension;
            terrain.PassThroughLeaves = throughLeaves;
            terrain.BeginTick();
        }

        /// <summary>Height of the ground around (x, z) near height y; NaN when there is none that a wheel could stand on.</summary>
        public double Height(double x, double y, double z)
        {
            double sum = 0, area = 0;
            int x0 = (int)Math.Floor(x - HalfPatch), x1 = (int)Math.Floor(x + HalfPatch);
            int z0 = (int)Math.Floor(z - HalfPatch), z1 = (int)Math.Floor(z + HalfPatch);
            for (int bx = x0; bx <= x1; bx++)
                for (int bz = z0; bz <= z1; bz++)
                {
                    double a = (Math.Min(bx + 1, x + HalfPatch) - Math.Max(bx, x - HalfPatch))
                        * (Math.Min(bz + 1, z + HalfPatch) - Math.Max(bz, z - HalfPatch));
                    if (a <= 0) continue;
                    ColumnInfo c = terrain.Column(bx, bz, y);
                    if (!c.Loaded || c.Wall) continue; // a wall beside the wheel says nothing about the ground under it
                    // a hole counts as "far down"; bounded, so that one deep column does not outweigh the rest of the patch
                    double top = c.HasFloor ? Math.Max(c.FloorY, y - 1.5) : y - 1.5;
                    sum += a * top; area += a;
                }
            return area > 0.05 ? sum / area : double.NaN;
        }
    }
}
