using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using Newtonsoft.Json.Linq;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;

namespace DirtBike
{
    /// <summary>
    /// The grid of the big travel trailer and where it stands in the world. Parked, the trailer is made of real blocks.
    ///
    /// Cells: i from front to rear (0..5 = inside, -1 and 6 = the rounded ends, -2 and -3 = the drawbar), j upwards (0 = chassis and
    /// floor, 1 and 2 = inside, 3 = roof), k from the right to the left (0..2 = inside, -1 and 3 = the side walls). In the model
    /// (front -X, up +Y, left +Z; pixels) cell i, j, k begins at -48 + 16 i, 16 j, -16 + 16 k; the origin of the trailer (the ground
    /// between its axles) is in the middle of cell 3, 0, 1.
    /// </summary>
    public readonly struct TravelSite
    {
        public const int InI = 6, InK = 3;
        /// <summary>From the middle of the trailer to its coupler (blocks), as in entities/traveltrailer.json.</summary>
        public const double Coupler = 6.125;
        /// <summary>The block of cell 3, 0, 1.</summary>
        public readonly BlockPos Base;
        /// <summary>Quarter turns of the model (counter-clockwise seen from above): 0 = front to the west, 1 south, 2 east, 3 north.</summary>
        public readonly int Rot;
        public readonly int Fx, Fz;

        public TravelSite(BlockPos at, int rot)
        {
            Base = at;
            Rot = GameMath.Mod(rot, 4);
            Fx = Rot == 0 ? -1 : Rot == 2 ? 1 : 0;
            Fz = Rot == 1 ? 1 : Rot == 3 ? -1 : 0;
        }

        /// <summary>The nearest quarter turn to a yaw.</summary>
        public static int RotOf(double yaw)
        {
            double x = Math.Sin(yaw), z = Math.Cos(yaw);
            return Math.Abs(x) > Math.Abs(z) ? (x < 0 ? 0 : 2) : z > 0 ? 1 : 3;
        }

        public float Yaw => (float)Math.Atan2(Fx, Fz);

        // left = (Fz, -Fx)
        public BlockPos Cell(int i, int j, int k) =>
            new BlockPos(Base.X + Fx * (3 - i) + Fz * (k - 1), Base.Y + j, Base.Z + Fz * (3 - i) - Fx * (k - 1), Base.dimension);

        /// <summary>Which site a shell block belongs to, from its own cell.</summary>
        public static TravelSite Of(BlockPos at, int i, int j, int k, int rot)
        {
            var s = new TravelSite(at, rot);
            return new TravelSite(new BlockPos(at.X - s.Fx * (3 - i) - s.Fz * (k - 1), at.Y - j, at.Z - s.Fz * (3 - i) + s.Fx * (k - 1), at.dimension), rot);
        }

        /// <summary>A world direction as a step in the grid.</summary>
        public void Step(BlockFacing face, out int di, out int dj, out int dk)
        {
            Vec3i n = face.Normali;
            di = -(n.X * Fx + n.Z * Fz);
            dj = n.Y;
            dk = n.X * Fz - n.Z * Fx;
        }

        /// <summary>A world position in the frame of the grid: forward and left of the trailer's middle, up from the ground; blocks.</summary>
        public void Local(double x, double z, out double fwd, out double left)
        {
            double dx = x - (Base.X + 0.5), dz = z - (Base.Z + 0.5);
            fwd = dx * Fx + dz * Fz;
            left = dx * Fz - dz * Fx;
        }

        public static bool Inside(int i, int j, int k) => i >= 0 && i < InI && (j == 1 || j == 2) && k >= 0 && k < InK;
    }

    /// <summary>What the shell consists of: <c>config/travelshell.json</c> (made together with the model) and the furniture in <c>config/travelinterior.json</c>.</summary>
    public sealed class TravelShellDef
    {
        public sealed class Cell
        {
            public int I, J, K;
            /// <summary>Block variant: floor, wall, roof, lampon, doorclosed, step, tongue.</summary>
            public string Kind;
            /// <summary>Solid boxes for each quarter turn; Open: with the door open.</summary>
            public Cuboidf[][] Boxes, Open;
            /// <summary>The step down to ground that is half a block lower; null = the same.</summary>
            public Cuboidf[][] Low;
        }

        public readonly Dictionary<long, Cell> Cells = new Dictionary<long, Cell>();
        /// <summary>The first equipment: cell and block code for a trailer with the front to the west.</summary>
        public readonly List<(int i, int j, int k, string code)> Interior = new List<(int, int, int, string)>();

        public static long Key(int i, int j, int k) => (i + 32) * 10000L + (j + 32) * 100L + k + 32;
        public Cell At(int i, int j, int k) => Cells.TryGetValue(Key(i, j, k), out Cell c) ? c : null;

        /// <summary>"m1_0_2" or "-1_0_2".</summary>
        static bool Parse(string s, out int i, out int j, out int k)
        {
            i = j = k = 0;
            string[] p = s.Replace("m", "-").Split('_');
            return p.Length == 3 && int.TryParse(p[0], out i) && int.TryParse(p[1], out j) && int.TryParse(p[2], out k);
        }

        static readonly object cacheLock = new object();

        public static TravelShellDef Get(ICoreAPI api)
        {
            const string key = "modernvehicles-travelshell";
            lock (cacheLock)
            {
                if (api.ObjectCache.TryGetValue(key, out object o)) return (TravelShellDef)o;
                TravelShellDef d;
                try { d = Read(api); }
                catch (Exception e)
                {
                    api.Logger.Error("[modernvehicles] config/travelshell.json or travelinterior.json cannot be read: the travel trailer will not set up. {0}", e);
                    d = new TravelShellDef();
                }
                api.ObjectCache[key] = d;
                return d;
            }
        }

        static TravelShellDef Read(ICoreAPI api)
        {
            var d = new TravelShellDef();
            JObject root = api.Assets.Get(new AssetLocation("modernvehicles", "config/travelshell.json")).ToObject<JObject>();
            foreach (KeyValuePair<string, JToken> kv in (JObject)root["cells"])
            {
                if (!Parse(kv.Key, out int i, out int j, out int k)) continue;
                var o = (JObject)kv.Value;
                string kind = (string)o["kind"] ?? "wall";
                var c = new Cell
                {
                    I = i, J = j, K = k,
                    Kind = kind switch { "floor" => "floor", "door" => "doorclosed", "step" => "step", "tongue" => "tongue", _ => (bool?)o["lamp"] == true ? "lampon" : kind == "roof" ? "roof" : "wall" },
                    Boxes = Boxes((o["closed"] ?? o["boxes"]) as JArray),
                };
                c.Open = o["open"] is JArray open ? Boxes(open) : c.Boxes;
                if (o["low"] is JArray low) c.Low = Boxes(low);
                d.Cells[Key(i, j, k)] = c;
            }
            JObject inside = api.Assets.Get(new AssetLocation("modernvehicles", "config/travelinterior.json")).ToObject<JObject>();
            foreach (KeyValuePair<string, JToken> kv in (JObject)inside["blocks"])
                if (Parse(kv.Key, out int i, out int j, out int k) && TravelSite.Inside(i, j, k)) d.Interior.Add((i, j, k, (string)kv.Value));
            return d;
        }

        static Cuboidf[][] Boxes(JArray a)
        {
            int n = a?.Count ?? 0;
            var all = new Cuboidf[4][];
            for (int r = 0; r < 4; r++)
            {
                all[r] = new Cuboidf[n];
                for (int b = 0; b < n; b++)
                {
                    float[] v = a[b].ToObject<float[]>();
                    var box = new Cuboidf(v[0] / 16f, v[1] / 16f, v[2] / 16f, v[3] / 16f, v[4] / 16f, v[5] / 16f);
                    all[r][b] = r == 0 ? box : box.RotatedCopy(0, 90 * r, 0, new Vec3d(0.5, 0.5, 0.5));
                }
            }
            return all;
        }
    }

    /// <summary>
    /// One block of the parked travel trailer. Which piece it is (cell, turn, colour) is in its block entity; the variant only
    /// says what kind of piece. It cannot be broken: it goes when the trailer is packed up (<see cref="TravelPark"/>).
    /// </summary>
    public class BlockTravelShell : Block
    {
        // asked for every collision and selection box of every piece: looked up once
        string kind;
        TravelShellDef def;
        string Kind => kind ??= Variant["kind"];
        TravelShellDef Def => def ??= TravelShellDef.Get(api);
        static readonly Cuboidf[] None = Array.Empty<Cuboidf>();

        static BlockEntityTravelShell Part(IBlockAccessor ba, BlockPos pos) => ba.GetBlockEntity(pos) as BlockEntityTravelShell;

        Cuboidf[] BoxesAt(IBlockAccessor ba, BlockPos pos)
        {
            BlockEntityTravelShell be = Part(ba, pos);
            TravelShellDef.Cell c = be == null ? null : Def.At(be.I, be.J, be.K);
            return c == null ? None : (Kind == "dooropen" ? c.Open : be.Low && c.Low != null ? c.Low : c.Boxes)[be.Rot];
        }

        // the open leaf stands in the frame: it can be clicked, but one does not get stuck on it on the way in
        public override Cuboidf[] GetCollisionBoxes(IBlockAccessor blockAccessor, BlockPos pos) => Kind == "tongue" || Kind == "dooropen" ? None : BoxesAt(blockAccessor, pos);
        public override Cuboidf[] GetSelectionBoxes(IBlockAccessor blockAccessor, BlockPos pos) => BoxesAt(blockAccessor, pos);
        public override Cuboidf[] GetParticleCollisionBoxes(IBlockAccessor blockAccessor, BlockPos pos) => GetCollisionBoxes(blockAccessor, pos);

        /// <summary>A closed door and walls all round make it a room.</summary>
        public override int GetRetention(BlockPos pos, BlockFacing facing, EnumRetentionType type)
        {
            if (Kind == "dooropen" || Kind == "step" || Kind == "tongue") return 0;
            return type == EnumRetentionType.Sound ? 8 : 1;
        }

        /// <summary>Lamps, shelves and torches can hang on the inside of the walls and the roof and stand on the floor; the outside stays clean, for it is packed up.</summary>
        public override bool CanAttachBlockAt(IBlockAccessor blockAccessor, Block block, BlockPos pos, BlockFacing blockFace, Cuboidi attachmentArea = null)
        {
            BlockEntityTravelShell be = Part(blockAccessor, pos);
            if (be == null || Kind == "dooropen" || Kind == "doorclosed") return false;
            new TravelSite(pos, be.Rot).Step(blockFace, out int di, out int dj, out int dk);
            return TravelSite.Inside(be.I + di, be.J + dj, be.K + dk);
        }

        public override void OnNeighbourBlockChange(IWorldAccessor world, BlockPos pos, BlockPos neibpos)
        {
            base.OnNeighbourBlockChange(world, pos, neibpos);
            if (world.Side == EnumAppSide.Server && neibpos.Y < pos.Y) Part(world.BlockAccessor, pos)?.LookDown();
        }

        public override bool CanCreatureSpawnOn(IBlockAccessor blockAccessor, BlockPos pos, EntityProperties type, BaseSpawnConditions sc) => false;

        // ---- it does not break
        public override float OnGettingBroken(IPlayer player, BlockSelection blockSel, ItemSlot itemslot, float remainingResistance, float dt, int counter) => Resistance;

        public override void OnBlockBroken(IWorldAccessor world, BlockPos pos, IPlayer byPlayer, float dropQuantityMultiplier = 1f)
        {
            // creative mode takes the whole trailer at once
            if (world.Side == EnumAppSide.Server && byPlayer is IServerPlayer sp && sp.WorldData.CurrentGameMode == EnumGameMode.Creative) TravelPark.PackUp(world, pos, sp);
            else if (world.Side == EnumAppSide.Client) world.BlockAccessor.MarkBlockDirty(pos);
        }

        public override double GetBlastResistance(IWorldAccessor world, BlockPos pos, Vec3f blastDirectionVector, EnumBlastType blastType) => 1e6;
        public override void OnBlockExploded(IWorldAccessor world, BlockPos pos, BlockPos explosionCenter, EnumBlastType blastType, string ignitedByPlayerUid) { }
        public override ItemStack[] GetDrops(IWorldAccessor world, BlockPos pos, IPlayer byPlayer, float dropQuantityMultiplier = 1f) => Array.Empty<ItemStack>();

        public override ItemStack OnPickBlock(IWorldAccessor world, BlockPos pos)
        {
            Item item = world.GetItem(new AssetLocation("modernvehicles", "traveltrailer-" + (Part(world.BlockAccessor, pos)?.Color ?? "red")));
            return item == null ? null : new ItemStack(item);
        }

        // ---- what one can do with it
        public override bool OnBlockInteractStart(IWorldAccessor world, IPlayer byPlayer, BlockSelection blockSel)
        {
            BlockEntityTravelShell be = blockSel == null ? null : Part(world.BlockAccessor, blockSel.Position);
            if (be == null) return false;
            string kind = Kind;
            if (kind != "tongue" && kind != "lampon" && kind != "lampoff" && kind != "doorclosed" && kind != "dooropen") return false;
            if (!world.Claims.TryAccess(byPlayer, blockSel.Position, EnumBlockAccessFlags.Use)) return false;
            // a padlock on one leaf of the door keeps the whole door shut (TravelLocks); the drawbar is checked when packing up
            if ((kind == "doorclosed" || kind == "dooropen") && DoorLocked(world, be.Site, byPlayer))
            {
                (api as ICoreClientAPI)?.TriggerIngameError(this, "locked", Lang.Get("ingameerror-locked"));
                return false;
            }
            if (kind == "tongue")
            {
                if (world.Side == EnumAppSide.Server) TravelPark.PackUp(world, blockSel.Position, byPlayer as IServerPlayer);
                return true;
            }
            if (kind == "lampon" || kind == "lampoff")
            {
                be.Become(kind == "lampon" ? "lampoff" : "lampon");
                world.PlaySoundAt(new AssetLocation("game:sounds/toggleswitch"), blockSel.Position, 0, byPlayer, true, 12);
                return true;
            }
            bool open = kind == "doorclosed";
            TravelSite site = be.Site;
            foreach (TravelShellDef.Cell c in Def.Cells.Values)
                if (c.Kind == "doorclosed") Part(world.BlockAccessor, site.Cell(c.I, c.J, c.K))?.Become(open ? "dooropen" : "doorclosed");
            world.PlaySoundAt(new AssetLocation("game:sounds/block/metaldoor"), blockSel.Position, 0, byPlayer, true, 16);
            return true;
        }

        bool DoorLocked(IWorldAccessor world, TravelSite site, IPlayer player)
        {
            foreach (TravelShellDef.Cell c in Def.Cells.Values)
                if (c.Kind == "doorclosed" && TravelLocks.LockedFor(world, site.Cell(c.I, c.J, c.K), player)) return true;
            return false;
        }

        public override WorldInteraction[] GetPlacedBlockInteractionHelp(IWorldAccessor world, BlockSelection selection, IPlayer forPlayer)
        {
            string code = Kind switch
            {
                "tongue" => "modernvehicles:interact-packup",
                "lampon" => "modernvehicles:interact-lampoff",
                "lampoff" => "modernvehicles:interact-lampon",
                "doorclosed" => "blockhelp-door-openclose",
                "dooropen" => "blockhelp-door-openclose",
                _ => null,
            };
            return code == null ? Array.Empty<WorldInteraction>() : new[] { new WorldInteraction { ActionLangCode = code, MouseButton = EnumMouseButton.Right } };
        }

        public override string GetPlacedBlockName(IWorldAccessor world, BlockPos pos) =>
            Lang.Get("modernvehicles:item-traveltrailer-" + (Part(world.BlockAccessor, pos)?.Color ?? "red"));

        /// <summary>Only what the behaviours say (reinforced, locked by whom); none of the game's usual lines for a block.</summary>
        public override string GetPlacedBlockInfo(IWorldAccessor world, BlockPos pos, IPlayer forPlayer)
        {
            var sb = new System.Text.StringBuilder();
            foreach (BlockBehavior b in BlockBehaviors) sb.Append(b.GetPlacedBlockInfo(world, pos, forPlayer));
            return sb.ToString();
        }

        public override int GetRandomColor(ICoreClientAPI capi, BlockPos pos, BlockFacing facing, int rndIndex = -1) => unchecked((int)0xffb8bcc0);
    }

    /// <summary>One piece of the parked travel trailer: which cell of the model, turned how, in which colour.</summary>
    public class BlockEntityTravelShell : BlockEntity
    {
        public int I, J, K, Rot;
        public string Color = "red";
        /// <summary>The ground under this piece is half a block lower: the step reaches down to it, timber fills the gap under wheels and jacks.</summary>
        public bool Low;
        /// <summary>The slab this piece stands in the place of; it comes back when the trailer is packed up.</summary>
        public string Under;

        public TravelSite Site => TravelSite.Of(Pos, I, J, K, Rot);

        public override void Initialize(ICoreAPI api)
        {
            base.Initialize(api);
            // (a little later: the block below may be in a chunk that is still being loaded)
            if (api.Side == EnumAppSide.Server && J == 0) RegisterDelayedCallback(_ => LookDown(), 800);
        }

        /// <summary>Server: how the ground lies under a piece of the chassis.</summary>
        public void LookDown()
        {
            if (J != 0 || Api?.Side != EnumAppSide.Server) return;
            float h = TravelPark.GroundUnder(Api.World.BlockAccessor, Pos);
            bool low = h < -0.3f && h > -0.8f;
            if (low == Low) return;
            Low = low;
            MarkDirty(true);
        }

        public void Set(TravelShellDef.Cell c, int rot, string color, string under)
        {
            I = c.I; J = c.J; K = c.K; Rot = rot; Color = color; Under = under;
            LookDown();
            MarkDirty(true);
        }

        /// <summary>Changes the kind (lamp on or off, door open or closed) and keeps the rest.</summary>
        public void Become(string kind)
        {
            Block other = Api.World.GetBlock(Block.CodeWithVariant("kind", kind));
            if (other == null || other.Id == Block.Id) return;
            Api.World.BlockAccessor.ExchangeBlock(other.Id, Pos);
            Block = other;
            MarkDirty(true);
        }

        public override void ToTreeAttributes(ITreeAttribute tree)
        {
            base.ToTreeAttributes(tree);
            tree.SetInt("ci", I); tree.SetInt("cj", J); tree.SetInt("ck", K); tree.SetInt("rot", Rot);
            tree.SetString("color", Color);
            tree.SetBool("low", Low);
            if (Under != null) tree.SetString("under", Under);
        }

        public override void FromTreeAttributes(ITreeAttribute tree, IWorldAccessor worldAccessForResolve)
        {
            base.FromTreeAttributes(tree, worldAccessForResolve);
            I = tree.GetInt("ci"); J = tree.GetInt("cj"); K = tree.GetInt("ck"); Rot = GameMath.Mod(tree.GetInt("rot"), 4);
            Color = tree.GetString("color", "red");
            Low = tree.GetBool("low");
            Under = tree.GetString("under");
            if (Api?.Side == EnumAppSide.Client) MarkDirty(true);
        }

        public override bool OnTesselation(ITerrainMeshPool mesher, ITesselatorAPI tessThreadTesselator)
        {
            if (Block is not BlockTravelShell) return true;
            MeshData mesh = TravelMeshes.Get((ICoreClientAPI)Api, tessThreadTesselator, Block, this);
            if (mesh != null) mesher.AddMeshData(mesh);
            return true;
        }
    }

    /// <summary>The model of the parked trailer cut into its cells (client; made when first seen, on the tesselation thread).</summary>
    sealed class TravelMeshes
    {
        readonly ConcurrentDictionary<string, MeshData> meshes = new ConcurrentDictionary<string, MeshData>();
        readonly Dictionary<string, ShapeElement> groups = new Dictionary<string, ShapeElement>();
        readonly Shape shape;

        TravelMeshes(ICoreClientAPI capi)
        {
            shape = Shape.TryGet(capi, "modernvehicles:shapes/block/travelshell.json");
            if (shape?.Elements == null) { capi.Logger.Error("[modernvehicles] shapes/block/travelshell.json is missing."); return; }
            Collect(shape.Elements);
        }

        void Collect(ShapeElement[] elements)
        {
            foreach (ShapeElement e in elements)
            {
                if (e.Name == null) continue;
                if (e.Name.StartsWith("c_") || e.Name.StartsWith("door") || e.Name.StartsWith("lampon_") || e.Name.StartsWith("step") || e.Name.StartsWith("crib_")) groups[e.Name] = e;
                else if (e.Children != null) Collect(e.Children);
            }
        }

        static readonly object cacheLock = new object();

        /// <summary>The meshes hold texture atlas positions: made again after the textures were reloaded.</summary>
        internal static void Hook(ICoreClientAPI capi)
        {
            void Forget() { lock (cacheLock) capi.ObjectCache.Remove("modernvehicles-travelmeshes"); }
            capi.Event.ReloadTextures += Forget;
            capi.Event.ReloadShapes += Forget;
        }

        static TravelMeshes Of(ICoreClientAPI capi)
        {
            lock (cacheLock)
            {
                if (capi.ObjectCache.TryGetValue("modernvehicles-travelmeshes", out object o)) return (TravelMeshes)o;
                var m = new TravelMeshes(capi);
                capi.ObjectCache["modernvehicles-travelmeshes"] = m;
                return m;
            }
        }

        static string Num(int v) => v < 0 ? "m" + (-v).ToString(CultureInfo.InvariantCulture) : v.ToString(CultureInfo.InvariantCulture);

        internal static MeshData Get(ICoreClientAPI capi, ITesselatorAPI tess, Block block, BlockEntityTravelShell be)
        {
            TravelMeshes all = Of(capi);
            string kind = block.Variant["kind"], cell = Num(be.I) + "_" + Num(be.J) + "_" + Num(be.K);
            return all.meshes.GetOrAdd(cell + kind + be.Rot + be.Color + be.Low, _ => all.Make(capi, tess, block, cell, kind, be));
        }

        MeshData Make(ICoreClientAPI capi, ITesselatorAPI tess, Block block, string cell, string kind, BlockEntityTravelShell be)
        {
            var parts = new List<ShapeElement>();
            foreach (string name in new[] { "c_" + cell, kind == "dooropen" ? "dooropen_" + cell : "doorclosed_" + cell, kind == "lampon" ? "lampon_" + cell : null, (be.Low ? "steplow_" : "stepdown_") + cell, be.Low ? "crib_" + cell : null })
                if (name != null && groups.TryGetValue(name, out ShapeElement e)) parts.Add(e);
            if (parts.Count == 0) return new MeshData(4, 6);
            var cut = new Shape { Textures = shape.Textures, TextureWidth = shape.TextureWidth, TextureHeight = shape.TextureHeight, TextureSizes = shape.TextureSizes, Elements = parts.ToArray() };
            tess.TesselateShape("modernvehicles travel trailer", cut, out MeshData mesh, new Paint(capi, tess.GetTextureSource(block), be.Color));
            mesh.Translate(3 - be.I, -be.J, 1 - be.K);
            if (be.Rot != 0) mesh.Rotate(new Vec3f(0.5f, 0.5f, 0.5f), 0, be.Rot * GameMath.PIHALF, 0);
            return mesh;
        }

        /// <summary>The block type has the paint of every colour; the shape asks for "paint".</summary>
        sealed class Paint : ITexPositionSource
        {
            readonly ITexPositionSource block;
            readonly string color;
            readonly ICoreClientAPI capi;
            public Paint(ICoreClientAPI capi, ITexPositionSource block, string color) { this.capi = capi; this.block = block; this.color = color; }
            public TextureAtlasPosition this[string code] => (code == "paint" ? block["paint-" + color] : block[code]) ?? capi.BlockTextureAtlas.UnknownTexturePosition;
            public Size2i AtlasSize => capi.BlockTextureAtlas.Size;
        }
    }
}
