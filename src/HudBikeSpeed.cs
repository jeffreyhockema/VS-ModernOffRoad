using System;
using Vintagestory.API.Client;
using Vintagestory.API.Config;

namespace DirtBike
{
    /// <summary>Small speedometer shown at the bottom of the screen while you ride, with the fuel gauge under it where fuel is on.</summary>
    public class HudBikeSpeed : HudElement
    {
        static readonly double[] Full = { 0.85, 0.62, 0.18, 1 }, Low = { 0.85, 0.2, 0.12, 1 };
        int shownSpeed = -1;
        bool shownBoost, gauge, low, wasDry;
        float shownFuel = -1;
        long vehicle;

        public HudBikeSpeed(ICoreClientAPI capi) : base(capi) => Build();

        void Build()
        {
            // with the gauge under it the number moves up: both stay clear of the temporal gear
            ElementBounds dialogBounds = ElementBounds.Fixed(EnumDialogArea.CenterBottom, 0, gauge ? -117 : -95, 220, gauge ? 44 : 34);
            CairoFont font = CairoFont.WhiteMediumText().WithOrientation(EnumTextOrientation.Center);
            SingleComposer?.Dispose();
            GuiComposer c = capi.Gui.CreateCompo("dirtbike-speedometer", dialogBounds)
                .AddDynamicText("", font, ElementBounds.Fixed(0, 4, 220, 30), "speed");
            if (gauge) c.AddStatbar(ElementBounds.Fixed(60, 35, 100, 7), low ? Low : Full, "fuel");
            SingleComposer = c.Compose();
            if (gauge) SingleComposer.GetStatbar("fuel").SetValues(Math.Max(0, shownFuel) * 100, 0, 100);
            shownSpeed = -1;
        }

        public void SetSpeed(double blocksPerSecond, bool boosting)
        {
            int kmh = (int)Math.Round(Math.Abs(blocksPerSecond) * 3.6);
            if (kmh == shownSpeed && boosting == shownBoost) return;
            shownSpeed = kmh;
            shownBoost = boosting;
            SingleComposer.GetDynamicText("speed").SetNewText(Lang.Get("modernvehicles:hud-speed", kmh) + (boosting ? "  »" : ""));
        }

        /// <summary>0..1; below 0: no gauge.</summary>
        public void SetFuel(float share, bool dry, bool battery, long vehicleId)
        {
            bool show = share >= 0, isLow = share < 0.12f;
            if (gauge != show || gauge && low != isLow) { gauge = show; low = isLow; shownFuel = share; Build(); }
            else if (gauge && Math.Abs(share - shownFuel) > 0.004f)
            {
                shownFuel = share;
                SingleComposer.GetStatbar("fuel").SetValue(share * 100);
            }
            if (dry && (!wasDry || vehicle != vehicleId)) capi.TriggerIngameError(this, "nofuel", Lang.Get(battery ? "modernvehicles:fuel-emptypack" : "modernvehicles:fuel-empty"));
            wasDry = dry;
            vehicle = vehicleId;
        }

        public override bool Focusable => false;
        public override bool ShouldReceiveKeyboardEvents() => false;
        public override bool ShouldReceiveMouseEvents() => false;
        public override EnumDialogType DialogType => EnumDialogType.HUD;
    }
}
