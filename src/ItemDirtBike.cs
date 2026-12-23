using System;
using System.Text;
using DirtBike.Sim;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.API.Util;

namespace DirtBike
{
    /// <summary>A vehicle (dirt bike, enduro, ATV, golf cart, UTV) in item form. Right click a block to roll it out, facing the way you look.</summary>
    public class ItemDirtBike : Item
    {
        public override void OnHeldInteractStart(ItemSlot slot, EntityAgent byEntity, BlockSelection blockSel, EntitySelection entitySel, bool firstEvent, ref EnumHandHandling handHandling)
        {
            if (blockSel == null || !(byEntity is EntityPlayer eplr))
            {
                base.OnHeldInteractStart(slot, byEntity, blockSel, entitySel, firstEvent, ref handHandling);
                return;
            }

            IPlayer player = byEntity.World.PlayerByUid(eplr.PlayerUID);
            if (!byEntity.World.Claims.TryAccess(player, blockSel.Position, EnumBlockAccessFlags.BuildOrBreak))
            {
                if (api.Side == EnumAppSide.Server) (player as IServerPlayer)?.SendIngameError("noaccess", Lang.GetL((player as IServerPlayer)?.LanguageCode, "modernvehicles:place-claimed"));
                return;
            }

            handHandling = EnumHandHandling.PreventDefaultAction;
            if (api.Side != EnumAppSide.Server) return;

            // the entity has the item's code (dirtbike-red, enduro-blue, atv-green, utv-black ...)
            AssetLocation entityCode = new AssetLocation(Code.Domain, Code.Path);
            EntityProperties type = byEntity.World.GetEntityType(entityCode);
            if (type == null)
            {
                byEntity.World.Logger.Error("[modernvehicles] No such entity: {0}", entityCode);
                return;
            }

            Entity bike = byEntity.World.ClassRegistry.CreateEntity(type);
            if (bike == null) return;

            int ox = blockSel.DidOffset ? 0 : blockSel.Face.Normali.X;
            int oy = blockSel.DidOffset ? 0 : blockSel.Face.Normali.Y;
            int oz = blockSel.DidOffset ? 0 : blockSel.Face.Normali.Z;
            var at = new Vec3d(blockSel.Position.X + ox + 0.5, blockSel.Position.Y + oy, blockSel.Position.Z + oz + 0.5);
            if (!FindSpace(byEntity.World, type, bike.CollisionBox, at, byEntity.Pos.Yaw))
            {
                (player as IServerPlayer)?.SendIngameError("nospace", Lang.GetL((player as IServerPlayer)?.LanguageCode, "modernvehicles:place-nospace"));
                return;
            }
            bike.Pos.SetPos(at.X, at.Y, at.Z);
            bike.Pos.Yaw = byEntity.Pos.Yaw;
            bike.PositionBeforeFalling.Set(bike.Pos.X, bike.Pos.Y, bike.Pos.Z);
            VehicleFuel.Load(byEntity.World, bike, VehicleProfile.For(type, api.Logger), slot.Itemstack);
            TravelPark.Load(bike, slot.Itemstack);
            VehicleAccess.SetOwner(bike, player);
            byEntity.World.SpawnEntity(bike);

            if (player?.WorldData.CurrentGameMode != EnumGameMode.Creative)
            {
                slot.TakeOut(1);
                slot.MarkDirty();
            }
        }

        /// <summary>
        /// Moves <paramref name="at"/> to where the vehicle has room: the spot itself, else one block up (a wall face,
        /// foliage). A wide one (golf cart, UTV) is longer than its collision box: its whole body has to fit, and it may
        /// roll out up to 1.5 blocks closer to the player, so that placing it against a wall works. False: no room.
        /// </summary>
        internal static bool FindSpace(IWorldAccessor world, EntityProperties type, Cuboidf box, Vec3d at, float yaw)
        {
            var body = new SimTuning();
            VehicleProfile.For(type, world.Logger).Apply(body);
            bool wide = body.FootprintHalfWidth > 0.56f;
            double hx = Math.Sin(yaw), hz = Math.Cos(yaw);
            var p = new Vec3d();
            for (int up = 0; up <= 1; up++)
                for (double back = 0; back <= (wide ? 1.5 : 0); back += 0.5)
                {
                    p.Set(at.X - hx * back, at.Y + up, at.Z - hz * back);
                    if (box != null && world.CollisionTester.IsColliding(world.BlockAccessor, box, p, false)) continue;
                    if (wide && !BodyFits(world, body, p, hx, hz)) continue;
                    at.Set(p.X, p.Y, p.Z);
                    return true;
                }
            return false;
        }

        /// <summary>Is the body free from one block above the ground (a step that high under a wheel is fine) up to the roof?</summary>
        static bool BodyFits(IWorldAccessor world, SimTuning body, Vec3d at, double hx, double hz)
        {
            var probe = new Cuboidf(-0.1f, 1.05f, -0.1f, 0.1f, body.ChassisHeight, 0.1f);
            var p = new Vec3d();
            for (int row = -2; row <= 2; row++)
                for (int side = -1; side <= 1; side++)
                {
                    double along = row > 0 ? body.NoseOffset * row / 2 : -body.TailOffset * row / 2, across = side * (body.FootprintHalfWidth - 0.05);
                    p.Set(at.X + hx * along + hz * across, at.Y, at.Z + hz * along - hx * across);
                    if (world.CollisionTester.IsColliding(world.BlockAccessor, probe, p, false)) return false;
                }
            return true;
        }

        public override void GetHeldItemInfo(ItemSlot inSlot, StringBuilder dsc, IWorldAccessor world, bool withDebugInfo)
        {
            base.GetHeldItemInfo(inSlot, dsc, world, withDebugInfo);
            EntityProperties type = world.GetEntityType(Code);
            string fuel = type == null || inSlot.Itemstack == null ? null : VehicleFuel.Describe(world, inSlot.Itemstack, VehicleProfile.For(type, api.Logger));
            if (fuel != null) dsc.AppendLine().AppendLine(fuel);
        }

        public override WorldInteraction[] GetHeldInteractionHelp(ItemSlot inSlot)
        {
            return new WorldInteraction[]
            {
                new WorldInteraction { ActionLangCode = "heldhelp-place", MouseButton = EnumMouseButton.Right }
            }.Append(base.GetHeldInteractionHelp(inSlot));
        }
    }
}
