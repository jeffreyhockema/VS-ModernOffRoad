using System;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;

namespace DirtBike
{
    /// <summary>
    /// A selection ray in the frame of a drawn body (x forward, y up, z left, blocks), tested against boxes given there. The
    /// engine's axis-aligned selection box would be a square around a 3-block long vehicle and could not tell its ends apart.
    /// </summary>
    public struct BodyRay
    {
        readonly double pf, pu, pl, df, du, dl;
        double best;
        /// <summary>Selection box index of the nearest hit.</summary>
        public int Index;

        /// <param name="dimY">Dimension offset of the entity (InternalY - Y).</param>
        public BodyRay(BikePose pose, double dimY, Ray ray)
        {
            // the model's x points to the rear
            pose.BodyPoint(0, 0, 0, out double ox, out double oy, out double oz);
            pose.BodyPoint(-1, 0, 0, out double fx, out double fy, out double fz);
            pose.BodyPoint(0, 1, 0, out double ux, out double uy, out double uz);
            pose.BodyPoint(0, 0, 1, out double lx, out double ly, out double lz);
            fx -= ox; fy -= oy; fz -= oz; ux -= ox; uy -= oy; uz -= oz; lx -= ox; ly -= oy; lz -= oz;
            oy += dimY;
            double rx = ray.origin.X - ox, ry = ray.origin.Y - oy, rz = ray.origin.Z - oz;
            Vec3d d = ray.dir;
            pf = rx * fx + ry * fy + rz * fz; pu = rx * ux + ry * uy + rz * uz; pl = rx * lx + ry * ly + rz * lz;
            df = d.X * fx + d.Y * fy + d.Z * fz; du = d.X * ux + d.Y * uy + d.Z * uz; dl = d.X * lx + d.Y * ly + d.Z * lz;
            best = double.PositiveInfinity;
            Index = 0;
        }

        /// <summary>Something was hit within reach.</summary>
        public readonly bool Any => best <= 1;

        /// <summary>Tests a box (forward, up, left ranges).</summary>
        public void Test(double f0, double f1, double u0, double u1, double l0, double l1, int box)
        {
            double near = double.NegativeInfinity, far = double.PositiveInfinity;
            if (!Slab(pf, df, f0, f1, ref near, ref far) || !Slab(pu, du, u0, u1, ref near, ref far) || !Slab(pl, dl, l0, l1, ref near, ref far)) return;
            // from inside a box there is nothing to point at
            if (near < 0 || near > far || near >= best) return;
            best = near;
            Index = box;
        }

        static bool Slab(double p, double d, double lo, double hi, ref double near, ref double far)
        {
            if (Math.Abs(d) < 1e-9) return p >= lo && p <= hi;
            double a = (lo - p) / d, b = (hi - p) / d;
            near = Math.Max(near, Math.Min(a, b));
            far = Math.Min(far, Math.Max(a, b));
            return near <= far;
        }

        /// <summary>Hands a hit to the engine; false when nothing was hit within the player's reach (the length of the ray's direction).</summary>
        public readonly bool Finish(Entity entity, Ray ray, AABBIntersectionTest tester, ref double distance, ref int selectionBoxIndex)
        {
            if (best > 1) return false;
            Vec3d d = ray.dir;
            tester.hitPosition.Set(ray.origin.X + d.X * best, ray.origin.Y + d.Y * best, ray.origin.Z + d.Z * best);
            tester.hitOnBlockFace = BlockFacing.FromVector(-d.X, -d.Y, -d.Z);
            selectionBoxIndex = Index;
            distance = entity.Pos.SquareDistanceTo(ray.origin);
            return true;
        }
    }

    /// <summary>What vehicles and trailers have in common when somebody takes them back into the inventory.</summary>
    public static class VehiclePickup
    {
        public static void Error(EntityAgent byEntity, string code, string lang)
        {
            // in the player's own language, not the server's
            if ((byEntity as EntityPlayer)?.Player is IServerPlayer sp) sp.SendIngameError(code, Lang.GetL(sp.LanguageCode, lang));
        }

        /// <summary>
        /// Server: gives the item (it has the entity's code: dirtbike-red, atv-green, trailer-blue ...) and removes the entity.
        /// False, with a message to the player, when the land is claimed or there is cargo in it.
        /// </summary>
        public static bool Try(Entity entity, EntityAgent byEntity, EntityBehaviorVehicleStorage storage)
        {
            IWorldAccessor world = entity.World;
            if (world.Side != EnumAppSide.Server || !entity.Alive) return false;
            if (byEntity is EntityPlayer ep)
            {
                // same rule as placing one: inside somebody else's claim it stays
                IPlayer plr = world.PlayerByUid(ep.PlayerUID);
                if (plr == null || !world.Claims.TryAccess(plr, entity.Pos.AsBlockPos, EnumBlockAccessFlags.BuildOrBreak))
                {
                    Error(byEntity, "noaccess", "modernvehicles:pickup-claimed");
                    return false;
                }
            }
            if (storage != null)
            {
                // the item has no room for the cargo: it stays in the vehicle until somebody empties it
                if (!storage.IsEmpty)
                {
                    Error(byEntity, "notempty", "modernvehicles:pickup-notempty");
                    return false;
                }
                storage.CloseForAll(); // nobody can put anything in between here and Die
            }
            Item item = world.GetItem(new AssetLocation(entity.Code.Domain, entity.Code.Path));
            if (item == null) return false;
            var stack = new ItemStack(item);
            VehicleFuel.Save(entity, stack);
            TravelPark.Save(entity, stack);
            if (!byEntity.TryGiveItemStack(stack)) world.SpawnItemEntity(stack, entity.Pos.XYZ);
            world.Logger.Audit("{0} picked up a {1} at {2}.", byEntity.GetName(), entity.Code, entity.Pos.AsBlockPos);
            entity.Die(EnumDespawnReason.PickedUp);
            return true;
        }
    }
}
