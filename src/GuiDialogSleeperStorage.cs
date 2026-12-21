using System.Linq;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>The storage dialog of a sleeper trailer: the game's own for creatures, with the places on the bed set apart below.</summary>
    public sealed class GuiDialogSleeperStorage : GuiDialogCreatureContents
    {
        const int Cols = 4;
        readonly Entity entity;

        public GuiDialogSleeperStorage(InventoryGeneric inv, Entity entity, ICoreClientAPI capi, string code, StorageSpec spec) : base(inv, entity, capi, code, spec.Title)
        {
            this.entity = entity;
            // the base constructor has laid out one grid: the same dialog again with two
            SingleComposer?.Dispose();
            double pad = GuiElementItemSlotGridBase.unscaledSlotPadding;
            int rows = (spec.Slots + Cols - 1) / Cols;
            ElementBounds cargo = ElementStdBounds.SlotGrid(EnumDialogArea.None, pad, 40 + pad, Cols, rows).FixedGrow(2 * pad, 2 * pad);
            ElementBounds label = ElementBounds.Fixed(pad, cargo.fixedY + cargo.fixedHeight + 8, cargo.fixedWidth, 22);
            ElementBounds bed = ElementStdBounds.SlotGrid(EnumDialogArea.None, pad, label.fixedY + label.fixedHeight + 2, spec.BedSlots, 1).FixedGrow(2 * pad, 2 * pad);
            EnumPosFlag pos = GetFreePos("smallblockgui");
            ElementBounds outer = ElementStdBounds.SlotGrid(EnumDialogArea.None, pad, 40 + pad, Cols, rows).FixedGrow(2 * pad, 2 * pad + bed.fixedY + bed.fixedHeight - cargo.fixedY - cargo.fixedHeight)
                .ForkBoundingParent(10, 40, 10, 10)
                .WithFixedAlignmentOffset(IsRight(pos) ? -GuiStyle.DialogToScreenPadding : GuiStyle.DialogToScreenPadding, 0)
                .WithAlignment(IsRight(pos) ? EnumDialogArea.RightMiddle : EnumDialogArea.LeftMiddle);
            if (!capi.Settings.Bool["immersiveMouseMode"])
            {
                outer.fixedOffsetY += (outer.fixedHeight + 10) * YOffsetMul(pos);
                outer.fixedOffsetX += (outer.fixedWidth + 10) * XOffsetMul(pos);
            }
            SingleComposer = capi.Gui.CreateCompo(code + entity.EntityId, outer)
                .AddShadedDialogBG(ElementBounds.Fill)
                .AddDialogTitleBar(Lang.Get(spec.Title), () => TryClose())
                .AddItemSlotGrid(inv, Send, Cols, Enumerable.Range(0, spec.Slots).ToArray(), cargo, "slots")
                .AddStaticText(Lang.Get("modernvehicles:storage-onbed"), CairoFont.WhiteDetailText(), label)
                .AddItemSlotGrid(inv, Send, spec.BedSlots, Enumerable.Range(spec.Slots, spec.BedSlots).ToArray(), bed, "bed")
                .Compose();
        }

        void Send(object p) => capi.Network.SendEntityPacketWithOffset(entity.EntityId, packetIdOffset, p);

        public override void OnGuiClosed()
        {
            SingleComposer.GetSlotGrid("bed")?.OnGuiClosed(capi);
            base.OnGuiClosed();
        }
    }
}
