using Vintagestory.API.Common;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>The half-height ground the bulldozer leaves behind (assets blocktypes/earth). In Real World's worlds that mod's own slabs are used instead.</summary>
    public interface IEarthSlab { }

    static class EarthSlabs
    {
        /// <summary>Sides against another half-height ground block are hidden (same height); the rest only behind an opaque face.</summary>
        public static bool Merge(int facing, Block neighbour)
        {
            if (neighbour == null) return false;
            int opposite = BlockFacing.ALLFACES[facing].Opposite.Index;
            if (facing != BlockFacing.UP.Index && facing != BlockFacing.DOWN.Index && neighbour is IEarthSlab) return true;
            return neighbour.SideOpaque[opposite] && neighbour.SideSolid[opposite];
        }

        /// <summary>
        /// Somebody built on it: a solid block above makes this a full block of ground, so nothing hangs in the air. Ground
        /// itself, and things that stand on a few legs, do not count.
        /// </summary>
        public static void FillUnder(IWorldAccessor world, BlockPos pos, BlockPos from)
        {
            if (world.Side != EnumAppSide.Server || from.X != pos.X || from.Z != pos.Z || from.Y != pos.Y + 1) return;
            Block over = world.BlockAccessor.GetBlock(from, BlockLayersAccess.Solid);
            if (over == null || over.Id == 0 || over is IEarthSlab || over.Replaceable >= 6000 || !over.SideSolid[BlockFacing.DOWN.Index]) return;
            EarthBlocks e = EarthBlocks.For(world);
            EarthMaterial m = e.Material(e.MaterialOf(world.BlockAccessor.GetBlock(pos, BlockLayersAccess.Solid)));
            if (m != null) world.BlockAccessor.SetBlock(m.Id, pos);
        }
    }

    public class BlockEarthSlab : Block, IEarthSlab
    {
        /// <summary>The game would lay the snow on the block above, half a block over the slab.</summary>
        public override bool AllowSnowCoverage(IWorldAccessor world, BlockPos blockPos) => false;
        public override bool ShouldMergeFace(int facingIndex, Block neighbourBlock, int intraChunkIndex3d) => EarthSlabs.Merge(facingIndex, neighbourBlock);
        public override bool CanAttachBlockAt(IBlockAccessor blockAccessor, Block block, BlockPos pos, BlockFacing blockFace, Cuboidi attachmentArea = null)
            => blockFace == BlockFacing.UP || base.CanAttachBlockAt(blockAccessor, block, pos, blockFace, attachmentArea);
        public override void OnNeighbourBlockChange(IWorldAccessor world, BlockPos pos, BlockPos neibpos)
        {
            base.OnNeighbourBlockChange(world, pos, neibpos);
            EarthSlabs.FillUnder(world, pos, neibpos);
        }
    }

    /// <summary>Soil: grass spreads on it and dies off as on the game's own.</summary>
    public class BlockSoilEarthSlab : BlockSoil, IEarthSlab
    {
        /// <summary>As <see cref="BlockEarthSlab.AllowSnowCoverage"/>.</summary>
        public override bool AllowSnowCoverage(IWorldAccessor world, BlockPos blockPos) => false;
        public override bool ShouldMergeFace(int facingIndex, Block neighbourBlock, int intraChunkIndex3d) => EarthSlabs.Merge(facingIndex, neighbourBlock);
        public override bool CanAttachBlockAt(IBlockAccessor blockAccessor, Block block, BlockPos pos, BlockFacing blockFace, Cuboidi attachmentArea = null)
            => blockFace == BlockFacing.UP || base.CanAttachBlockAt(blockAccessor, block, pos, blockFace, attachmentArea);
        public override void OnNeighbourBlockChange(IWorldAccessor world, BlockPos pos, BlockPos neibpos)
        {
            base.OnNeighbourBlockChange(world, pos, neibpos);
            EarthSlabs.FillUnder(world, pos, neibpos);
        }
    }
}
