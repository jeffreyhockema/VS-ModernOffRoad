using System;
using System.Collections.Generic;
using System.Linq;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.API.Util;

namespace DirtBike
{
    /// <summary>
    /// The places for tools on a trailer (<c>attributes.vehicle.rack</c>), each a box to click and the things that fit in there:
    /// <code>[ { name: "saw", box: { x1, y1, z1, x2, y2, z2 }, fits: [ { code: "game:saw-*", x, y, z, rx, ry, rz, scale }, ... ] }, ... ]</code>
    /// in model pixels and degrees. The item's own model is drawn with its middle (8, 8, 8) at x, y, z, turned about X, then Y, then Z
    /// of the turned frame.
    /// </summary>
    public sealed class RackSpec
    {
        public sealed class Fit
        {
            public AssetLocation Code;
            public float X, Y, Z, Rx, Ry, Rz, Scale = 1;
        }

        public sealed class Place
        {
            public string Name;
            public Fit[] Fits;
            /// <summary>Forward, up, left; blocks.</summary>
            public float Fwd0, Fwd1, Up0, Up1, Left0, Left1;

            public Fit For(ItemStack stack)
            {
                AssetLocation code = stack?.Collectible?.Code;
                if (code == null) return null;
                foreach (Fit f in Fits) if (WildcardUtil.Match(f.Code, code)) return f;
                return null;
            }
        }

        public Place[] Places;

        public static RackSpec Read(JsonObject c, string code, ILogger log)
        {
            if (c == null || !c.Exists) return null;
            var places = new List<Place>();
            foreach (JsonObject o in c.AsArray())
            {
                JsonObject b = o["box"];
                // a place without a box could never be clicked, one without fits never holds anything
                if (!b.Exists || o["fits"].AsArray() is not { Length: > 0 })
                {
                    log?.Warning("[modernvehicles] {0}: rack place '{1}' has no box or no fits; skipped.", code, o["name"].AsString("?"));
                    continue;
                }
                float x1 = b["x1"].AsFloat(), x2 = b["x2"].AsFloat(), y1 = b["y1"].AsFloat(), y2 = b["y2"].AsFloat(), z1 = b["z1"].AsFloat(), z2 = b["z2"].AsFloat();
                places.Add(new Place
                {
                    Name = o["name"].AsString("tool"),
                    Fits = o["fits"].AsArray().Select(f => new Fit
                    {
                        Code = new AssetLocation(f["code"].AsString("game:air")),
                        X = f["x"].AsFloat(8), Y = f["y"].AsFloat(8), Z = f["z"].AsFloat(8),
                        Rx = f["rx"].AsFloat(0), Ry = f["ry"].AsFloat(0), Rz = f["rz"].AsFloat(0), Scale = f["scale"].AsFloat(1),
                    }).ToArray(),
                    Fwd0 = (8 - Math.Max(x1, x2)) / 16f, Fwd1 = (8 - Math.Min(x1, x2)) / 16f,
                    Up0 = Math.Min(y1, y2) / 16f, Up1 = Math.Max(y1, y2) / 16f,
                    Left0 = (Math.Min(z1, z2) - 8) / 16f, Left1 = (Math.Max(z1, z2) - 8) / 16f,
                });
            }
            return places.Count == 0 ? null : new RackSpec { Places = places.ToArray() };
        }
    }

    /// <summary>
    /// The tools on a trailer. What hangs where is one watched attribute tree of the entity (place number: item), so it is saved
    /// with it and every client can draw it; only the server changes it.
    /// </summary>
    public sealed class ToolRack
    {
        /// <summary>Selection box index of the first place.</summary>
        public const int FirstBox = 10;
        const string TreeKey = "morvRack";

        readonly Entity entity;
        public readonly RackSpec Spec;
        readonly Dictionary<string, long> lastUse = new Dictionary<string, long>();
        ItemStack[][] examples;

        public ToolRack(Entity entity, RackSpec spec)
        {
            this.entity = entity;
            Spec = spec;
        }

        public ItemStack At(int place)
        {
            ItemStack s = entity.WatchedAttributes.GetTreeAttribute(TreeKey)?.GetItemstack(place.ToString());
            if (s != null && s.Collectible == null && !s.ResolveBlockOrItem(entity.World)) return null;
            return s;
        }

        public bool Empty
        {
            get
            {
                for (int i = 0; i < Spec.Places.Length; i++) if (At(i) != null) return false;
                return true;
            }
        }

        void Put(int place, ItemStack stack)
        {
            // a new tree every time: the old one may be being saved or sent on another thread
            var tree = (entity.WatchedAttributes.GetTreeAttribute(TreeKey) as TreeAttribute)?.Clone() as TreeAttribute ?? new TreeAttribute();
            if (stack == null) tree.RemoveAttribute(place.ToString()); else tree.SetItemstack(place.ToString(), stack);
            entity.WatchedAttributes[TreeKey] = tree;
            entity.WatchedAttributes.MarkPathDirty(TreeKey);
            entity.World.BlockAccessor.GetChunkAtBlockPos(entity.Pos.AsBlockPos)?.MarkModified();
        }

        public int PlaceOf(EntitySelection es)
        {
            int i = es == null || es.Entity != entity ? -1 : es.SelectionBoxIndex - FirstBox;
            return i >= 0 && i < Spec.Places.Length ? i : -1;
        }

        /// <summary>One of its tools: there is a place somewhere on the trailer for it (free or not).</summary>
        public bool Takes(ItemStack stack)
        {
            if (stack == null) return false;
            foreach (RackSpec.Place p in Spec.Places) if (p.For(stack) != null) return true;
            return false;
        }

        /// <summary>Where a tool goes: the place that was clicked when it fits and is free, else the first free one; -1 = all taken.</summary>
        public int PlaceFor(ItemStack stack, int clicked)
        {
            if (stack == null) return -1;
            if (clicked >= 0 && Spec.Places[clicked].For(stack) != null && At(clicked) == null) return clicked;
            int best = -1, rank = int.MaxValue;
            for (int i = 0; i < Spec.Places.Length; i++)
            {
                // the place that was made for it before one where it is only a guest
                int r = Array.IndexOf(Spec.Places[i].Fits, Spec.Places[i].For(stack));
                if (r >= 0 && r < rank && At(i) == null) { best = i; rank = r; }
            }
            return best;
        }

        /// <summary>
        /// Server: puts the tool in the player's hand away, wherever they clicked, or gives them the one that hangs at the clicked place.
        /// </summary>
        /// <param name="place">The place that was clicked, -1 = somewhere else on the trailer.</param>
        public void Use(IServerPlayer player, ItemSlot slot, int place)
        {
            long now = entity.World.ElapsedMilliseconds;
            if (lastUse.TryGetValue(player.PlayerUID, out long last) && now - last < 350) return;
            lastUse[player.PlayerUID] = now;
            if (player.Entity.Pos.Dimension != entity.Pos.Dimension || player.Entity.Pos.DistanceTo(entity.Pos.XYZ) > player.WorldData.PickingRange + 3) return;
            if (!VehicleAccess.Allowed(entity, player, EnumBlockAccessFlags.Use)) return;

            ItemStack held = slot?.Itemstack;
            int free = PlaceFor(held, place);
            if (free >= 0) place = free;
            else if (place < 0) { VehiclePickup.Error(player.Entity, "rack", "modernvehicles:rack-full"); return; }
            ItemStack here = At(place);
            bool fits = held != null && Spec.Places[place].For(held) != null;
            if (here == null && !fits)
            {
                VehiclePickup.Error(player.Entity, "rack", held == null ? "modernvehicles:rack-empty" : "modernvehicles:rack-nofit");
                return;
            }
            if (fits && (here == null || slot.StackSize == 1))
            {
                ItemStack mine = slot.TakeOut(1);
                Put(place, mine);
                if (here != null) slot.Itemstack = here;   // one for the other
                slot.MarkDirty();
            }
            else
            {
                Put(place, null);
                if (slot != null && slot.Empty && slot.CanHold(new DummySlot(here))) { slot.Itemstack = here; slot.MarkDirty(); }
                else if (!player.InventoryManager.TryGiveItemstack(here, true)) entity.World.SpawnItemEntity(here, player.Entity.Pos.XYZ.Add(0, 0.5, 0));
            }
            entity.World.PlaySoundAt(new AssetLocation("game:sounds/player/build"), entity, null, true, 12, 0.7f);
            entity.World.Logger.Audit("{0} used the tool rack ({1}) of a {2} at {3}.", player.PlayerName, Spec.Places[place].Name, entity.Code, entity.Pos.AsBlockPos);
        }

        /// <summary>Client: what the mouse can do at a place.</summary>
        public WorldInteraction Help(int place)
        {
            if (At(place) != null) return new WorldInteraction { ActionLangCode = "modernvehicles:interact-racktake", MouseButton = EnumMouseButton.Right };
            examples ??= new ItemStack[Spec.Places.Length][];
            // an empty array, not null, for a place nothing fits (no Modern Power Tools): else every refresh of the
            // interaction help scans all collectibles again
            examples[place] ??= Examples(Spec.Places[place]);
            ItemStack[] shown = examples[place].Length == 0 ? null : examples[place];
            return new WorldInteraction { ActionLangCode = "modernvehicles:interact-rackput", MouseButton = EnumMouseButton.Right, Itemstacks = shown };
        }

        ItemStack[] Examples(RackSpec.Place p)
        {
            var found = new List<ItemStack>();
            foreach (CollectibleObject c in entity.World.Collectibles)
                if (c.Code != null && !c.IsMissing && p.Fits.Any(f => WildcardUtil.Match(f.Code, c.Code)) && found.Count < 40) found.Add(new ItemStack(c));
            return found.ToArray();
        }

        /// <summary>Server: the trailer is destroyed.</summary>
        public void DropAll()
        {
            for (int i = 0; i < Spec.Places.Length; i++)
                if (At(i) is ItemStack s) { Put(i, null); entity.World.SpawnItemEntity(s, entity.Pos.XYZ.Add(0, 0.6, 0)); }
        }
    }

    /// <summary>Draws the tools of a rack with their own item models, fixed to the body of the trailer.</summary>
    sealed class ToolRackRenderer
    {
        readonly ICoreClientAPI capi;
        readonly ToolRack rack;
        readonly DummySlot slot = new DummySlot();
        readonly Matrixf mat = new Matrixf();
        readonly float[] mvp = new float[16];

        public ToolRackRenderer(ICoreClientAPI capi, ToolRack rack)
        {
            this.capi = capi;
            this.rack = rack;
        }

        public void Render(float dt, bool shadow, float[] body, Vec4f light)
        {
            RackSpec.Place[] places = rack.Spec.Places;
            for (int i = 0; i < places.Length; i++)
            {
                ItemStack stack = rack.At(i);
                RackSpec.Fit f = stack == null ? null : places[i].For(stack);
                if (f == null) continue;
                slot.Itemstack = stack;
                ItemRenderInfo info = capi.Render.GetItemStackRenderInfo(slot, EnumItemRenderTarget.Ground, dt);
                if (info?.ModelRef == null) continue;
                mat.Set(body).Translate(f.X / 16f, f.Y / 16f, f.Z / 16f)
                    .RotateXDeg(f.Rx).RotateYDeg(f.Ry).RotateZDeg(f.Rz)
                    .Scale(f.Scale, f.Scale, f.Scale).Translate(-0.5f, -0.5f, -0.5f);
                Draw(stack, info, shadow, light);
            }
            slot.Itemstack = null;
        }

        void Draw(ItemStack stack, ItemRenderInfo info, bool shadow, Vec4f light)
        {
            IRenderAPI r = capi.Render;
            if (!info.CullFaces) r.GlDisableCullFace();
            if (shadow)
            {
                IShaderProgram prog = r.CurrentActiveShader;
                Mat4f.Multiply(mvp, r.CurrentModelviewMatrix, mat.Values);
                Mat4f.Multiply(mvp, r.CurrentProjectionMatrix, mvp);
                prog.UniformMatrix("mvpMatrix", mvp);
                prog.Uniform("origin", 0f, 0f, 0f);
                r.RenderMultiTextureMesh(info.ModelRef, "tex2d");
            }
            else
            {
                IStandardShaderProgram s = r.StandardShader;
                s.Use();
                s.DontWarpVertices = 0;
                s.AddRenderFlags = 0;
                s.TempGlowMode = 0;
                s.NormalShaded = info.NormalShaded ? 1 : 0;
                s.RgbaTint = ColorUtil.WhiteArgbVec;
                s.AlphaTest = info.AlphaTest;
                s.DamageEffect = info.DamageEffect;
                s.OverlayOpacity = 0;
                s.ExtraGlow = 0;
                s.ExtraGodray = 0;
                s.SsaoAttn = 0;
                s.RgbaAmbientIn = r.AmbientColor;
                s.RgbaLightIn = light;
                s.RgbaGlowIn = new Vec4f(0, 0, 0, 0);
                s.RgbaFogIn = r.FogColor;
                s.FogMinIn = r.FogMin;
                s.FogDensityIn = r.FogDensity;
                s.ProjectionMatrix = r.CurrentProjectionMatrix;
                s.ViewMatrix = r.CameraMatrixOriginf;
                s.ModelMatrix = mat.Values;
                r.RenderMultiTextureMesh(info.ModelRef, "tex");
                s.DamageEffect = 0;
                s.Stop();
            }
            if (!info.CullFaces) r.GlEnableCullFace();
        }
    }
}
