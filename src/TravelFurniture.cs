using System;
using HarmonyLib;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.MathTools;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>The camp stove of the travel trailer: a firepit (fuel, cooking, warmth, smoke) in a cabinet. The pot stands on its top.</summary>
    public class BlockTravelStove : BlockFirepit
    {
        public override void OnLoaded(ICoreAPI api)
        {
            base.OnLoaded(api);
            // the glow and the sparks belong to an open fire
            ringParticles = Array.Empty<AdvancedParticleProperties>();
        }

        /// <summary>It is closed: nobody burns their feet on it.</summary>
        public override void OnEntityInside(IWorldAccessor world, Entity entity, BlockPos pos) { }

        public override ItemStack OnPickBlock(IWorldAccessor world, BlockPos pos) => new ItemStack(world.GetBlock(CodeWithVariants(new[] { "side", "burnstate" }, new[] { "south", "cold" })) ?? this);
        public override ItemStack[] GetDrops(IWorldAccessor world, BlockPos pos, IPlayer byPlayer, float dropQuantityMultiplier = 1f) => new[] { OnPickBlock(world, pos) };
    }

    public class BlockEntityTravelStove : BlockEntityFirepit
    {
        static readonly System.Reflection.FieldInfo rendererField = AccessTools.Field(typeof(BlockEntityFirepit), "renderer");
        static readonly System.Reflection.MethodInfo contentMesh = AccessTools.Method(typeof(BlockEntityFirepit), "getContentMesh");
        Lifted lifted;

        public override string DialogTitle => Lang.Get("modernvehicles:block-travelstove-title");

        /// <summary>How much higher than in a firepit the pot stands, blocks.</summary>
        float Lift => Block?.Attributes?["potLift"].AsFloat(0.5f) ?? 0.5f;

        public override void Initialize(ICoreAPI api)
        {
            base.Initialize(api);
            if (api is ICoreClientAPI capi && rendererField?.GetValue(this) is IRenderer original)
            {
                capi.Event.UnregisterRenderer(original, EnumRenderStage.Opaque);
                lifted = new Lifted(capi, original, Lift);
                capi.Event.RegisterRenderer(lifted, EnumRenderStage.Opaque, "morvtravelstove");
            }
        }

        void Drop()
        {
            if (lifted != null) (Api as ICoreClientAPI)?.Event.UnregisterRenderer(lifted, EnumRenderStage.Opaque);
            lifted = null;
        }

        public override void OnBlockRemoved() { Drop(); base.OnBlockRemoved(); }
        public override void OnBlockUnloaded() { Drop(); base.OnBlockUnloaded(); }

        public override bool OnTesselation(ITerrainMeshPool mesher, ITesselatorAPI tesselator)
        {
            if (contentMesh?.Invoke(this, new object[] { inputStack ?? outputStack, tesselator }) is MeshData pot)
                mesher.AddMeshData(pot.Clone().Translate(0, Lift, 0));
            return false;   // the stove itself: the block's own model
        }

        /// <summary>
        /// The game's renderers for what stands on a fire take the height of a firepit for granted. They work relative to the
        /// camera, so for the time of the call the camera is that much lower.
        /// </summary>
        sealed class Lifted : IRenderer
        {
            readonly ICoreClientAPI capi;
            readonly IRenderer inner;
            readonly float by;
            public Lifted(ICoreClientAPI capi, IRenderer inner, float by) { this.capi = capi; this.inner = inner; this.by = by; }
            public double RenderOrder => inner.RenderOrder;
            public int RenderRange => inner.RenderRange;
            public void Dispose() { }

            public void OnRenderFrame(float deltaTime, EnumRenderStage stage)
            {
                Vec3d cam = capi.World.Player?.Entity?.CameraPos;
                if (cam == null) return;
                double y = cam.Y;
                cam.Y = y - by;
                try { inner.OnRenderFrame(deltaTime, stage); }
                finally { cam.Y = y; }
            }
        }
    }

    /// <summary>A lamp with a switch: right click changes the variant "state" between on and off.</summary>
    public class BlockTravelLamp : Block
    {
        public override bool OnBlockInteractStart(IWorldAccessor world, IPlayer byPlayer, BlockSelection blockSel)
        {
            if (!world.Claims.TryAccess(byPlayer, blockSel.Position, EnumBlockAccessFlags.Use)) return false;
            Block other = world.GetBlock(CodeWithVariant("state", Variant["state"] == "on" ? "off" : "on"));
            if (other == null) return false;
            world.BlockAccessor.ExchangeBlock(other.Id, blockSel.Position);
            world.PlaySoundAt(new AssetLocation("game:sounds/toggleswitch"), blockSel.Position, 0, byPlayer, true, 12);
            return true;
        }

        public override WorldInteraction[] GetPlacedBlockInteractionHelp(IWorldAccessor world, BlockSelection selection, IPlayer forPlayer) =>
            new[] { new WorldInteraction { ActionLangCode = Variant["state"] == "on" ? "modernvehicles:interact-lampoff" : "modernvehicles:interact-lampon", MouseButton = EnumMouseButton.Right } };
    }
}
