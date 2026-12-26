using System;
using ProtoBuf;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;

namespace DirtBike
{
    /// <summary>Driver's client -> server: the hitch key was pressed.</summary>
    [ProtoContract]
    public class HitchMsg
    {
        [ProtoMember(1)] public long VehicleId;
    }

    /// <summary>Server to client: the driver's seat of that vehicle is not this player's to take (claimed land).</summary>
    [ProtoContract]
    public class MountRefusedMsg
    {
        [ProtoMember(1)] public long VehicleId;
    }

    /// <summary>
    /// Hitching from the driver's seat (0.700.0-pre.2): what is behind the vehicle, the key that takes it on or lets it go, and
    /// the line on the screen that says how far it still is. A trailer that is backed up to couples by itself
    /// (<see cref="EntityTrailer.CoupleWhenBackedUp"/>).
    /// </summary>
    public static class TowHitch
    {
        public const string HotkeyCode = "morvehicles-hitch";
        /// <summary>How far the ball may be from the coupler for the key and for a click on the drawbar (blocks); the trailer is pulled over.</summary>
        public const double Reach = 4.5, ReachUp = 2;
        /// <summary>This close it couples by itself while the vehicle backs up.</summary>
        public const double CoupleReach = 1.5;
        /// <summary>From here on the driver sees where it is.</summary>
        const double Sight = 8;

        public static double Across(double x, double z, double x2, double z2) => Math.Sqrt((x - x2) * (x - x2) + (z - z2) * (z - z2));

        /// <summary>The trailer whose coupler is nearest to the ball; fits: this vehicle can pull it.</summary>
        public static EntityTrailer Nearest(EntityDirtBike v, double reach, out double distance, out bool fits)
        {
            EntityTrailer best = null;
            distance = double.PositiveInfinity;
            fits = false;
            TowSpec tow = v.Profile.Tow;
            if (tow == null) return null;
            v.BallPosition(v.Pose, out double bx, out double by, out double bz);
            foreach (Entity e in v.World.GetEntitiesAround(new Vec3d(bx, by + v.Pos.InternalY - v.Pos.Y, bz), (float)reach + 7, 6, e => e is EntityTrailer))
            {
                var t = (EntityTrailer)e;
                if (!t.Alive || t.TowId != 0 && t.Tow != null || t.Pos.Dimension != v.Pos.Dimension) continue;
                t.Coupler(out double cx, out double cy, out double cz);
                double d = Across(bx, bz, cx, cz);
                bool ok = t.Spec.Class <= tow.Class;
                if (d > reach || Math.Abs(by - cy) > ReachUp || (ok == fits ? d >= distance : fits)) continue;
                best = t; distance = d; fits = ok;
            }
            return best;
        }

        /// <summary>A travel trailer that stands as a building with its coupler near the ball: a block of its drawbar, or null.</summary>
        public static BlockPos ParkedNear(EntityDirtBike v, double reach, out double distance, out bool fits)
        {
            BlockPos best = null;
            distance = double.PositiveInfinity;
            fits = false;
            TowSpec tow = v.Profile.Tow;
            if (tow == null) return null;
            fits = tow.Class >= 3;
            v.BallPosition(v.Pose, out double bx, out double by, out double bz);
            IBlockAccessor ba = v.World.BlockAccessor;
            int r = (int)Math.Ceiling(reach) + 1;
            var p = new BlockPos(v.Pos.Dimension);
            for (int x = -r; x <= r; x++) for (int z = -r; z <= r; z++) for (int y = -2; y <= 1; y++)
            {
                p.Set((int)Math.Floor(bx) + x, (int)Math.Floor(by) + y, (int)Math.Floor(bz) + z);
                if (ba.GetBlock(p) is not BlockTravelShell b || b.Variant["kind"] != "tongue" || ba.GetBlockEntity(p) is not BlockEntityTravelShell be) continue;
                TravelSite s = be.Site;
                double d = Across(bx, bz, s.Base.X + 0.5 + TravelSite.Coupler * s.Fx, s.Base.Z + 0.5 + TravelSite.Coupler * s.Fz);
                if (d > reach || d >= distance) continue;
                distance = d;
                best = p.Copy();
            }
            return best;
        }

        /// <summary>Server: the driver pressed the key.</summary>
        public static void OnServer(ICoreServerAPI api, IServerPlayer from, HitchMsg msg)
        {
            EntityPlayer driver = from?.Entity;
            IMountableSeat seat = driver?.MountedOn;
            if (msg == null || seat == null || !seat.CanControl || seat.Entity is not EntityDirtBike v || v.EntityId != msg.VehicleId) return;
            if (v.Towed is EntityTrailer behind) { behind.ToggleHitch(driver); return; }
            if (v.Profile.Tow == null) { VehiclePickup.Error(driver, "hitch", "modernvehicles:hitch-noball"); return; }
            EntityTrailer t = Nearest(v, Reach, out _, out bool fits);
            if (t == null && ParkedNear(v, Reach, out _, out bool strong) is BlockPos tongue)
            {
                if (!strong) VehiclePickup.Error(driver, "hitch", "modernvehicles:hitch-class");
                else if (EntityTrailer.TooFast(v)) VehiclePickup.Error(driver, "hitch", "modernvehicles:hitch-moving");
                else TravelPark.PackUp(api.World, tongue, from);
                return;
            }
            if (t == null) VehiclePickup.Error(driver, "hitch", "modernvehicles:hitch-nonenear");
            else if (!fits) VehiclePickup.Error(driver, "hitch", t.TooHeavy);
            else t.ToggleHitch(driver, v);
        }

        /// <summary>Client: what to tell the driver, null = nothing.</summary>
        public static string Hint(ICoreClientAPI capi, EntityDirtBike v, ref long hitchedTo, ref long until)
        {
            string key = capi.Input.GetHotKeyByCode(HotkeyCode)?.CurrentMapping?.ToString() ?? "U";
            long now = capi.InWorldEllapsedMilliseconds;
            EntityTrailer behind = v.Towed;
            if ((behind?.EntityId ?? 0) != hitchedTo)
            {
                hitchedTo = behind?.EntityId ?? 0;
                until = hitchedTo != 0 ? now + 5000 : 0;
            }
            if (behind != null) return now < until ? Lang.Get("modernvehicles:hud-hitched", key) : null;
            if (v.Profile.Tow == null || Math.Abs(v.Physics?.Speed ?? 0) > 7) return null;
            EntityTrailer t = Nearest(v, Sight, out double d, out bool fits);
            if (t != null)
            {
                if (!fits) return d < Reach ? Lang.Get(t.Profile.Implement != null ? "modernvehicles:hud-needstractor" : "modernvehicles:hud-tooheavy") : null;
                return d > Reach ? Lang.Get("modernvehicles:hud-backup", d.ToString("0.0")) : Lang.Get("modernvehicles:hud-hitch", d.ToString("0.0"), key);
            }
            if (ParkedNear(v, Reach, out d, out fits) == null) return null;
            return fits ? Lang.Get("modernvehicles:hud-packup", key) : null;
        }
    }

    /// <summary>One line over the speedometer about the trailer behind the vehicle.</summary>
    public class HudHitchHint : HudElement
    {
        string shown = "";

        public HudHitchHint(ICoreClientAPI capi) : base(capi)
        {
            ElementBounds b = ElementBounds.Fixed(EnumDialogArea.CenterBottom, 0, -152, 640, 30);
            SingleComposer = capi.Gui.CreateCompo("modernvehicles-hitchhint", b)
                .AddDynamicText("", CairoFont.WhiteSmallishText().WithOrientation(EnumTextOrientation.Center).WithStroke(new double[] { 0, 0, 0, 0.8 }, 2), ElementBounds.Fixed(0, 2, 640, 26), "hint")
                .Compose();
        }

        public void Show(string text)
        {
            text ??= "";
            if (text.Length == 0) { if (IsOpened()) TryClose(); }
            else if (!IsOpened()) TryOpen();
            if (text == shown) return;
            shown = text;
            SingleComposer.GetDynamicText("hint").SetNewText(text);
        }

        public override bool Focusable => false;
        public override bool ShouldReceiveKeyboardEvents() => false;
        public override bool ShouldReceiveMouseEvents() => false;
        public override EnumDialogType DialogType => EnumDialogType.HUD;
    }
}
