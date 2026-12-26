using System;
using System.Collections.Generic;
using DirtBike.Sim;
using ProtoBuf;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Config;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>What makes a vehicle a bulldozer (attributes vehicle.dozer). Blocks; null = it is none.</summary>
    public sealed class DozerSpec
    {
        /// <summary>Middle of the blade ahead of the vehicle's middle, the ripper's teeth behind it, lug distance of the tracks.</summary>
        public float BladeAhead = 2.6f, RipperBehind = 2.4f, TrackPitch = 0.25f;
        /// <summary>Height of the blade against the tracks in the first and the last frame of the animation "blade".</summary>
        public float BladeLow = -1.4f, BladeHigh = 1.8f;

        public static DozerSpec Read(JsonObject c)
        {
            if (c == null || !c.Exists) return null;
            var s = new DozerSpec();
            s.BladeAhead = c["bladeAhead"].AsFloat(s.BladeAhead);
            s.RipperBehind = c["ripperBehind"].AsFloat(s.RipperBehind);
            s.TrackPitch = Math.Max(0.02f, c["trackPitch"].AsFloat(4) / 16f);
            s.BladeLow = c["bladeLow"].AsFloat(s.BladeLow);
            s.BladeHigh = Math.Max(s.BladeLow + 0.1f, c["bladeHigh"].AsFloat(s.BladeHigh));
            return s;
        }
    }

    /// <summary>Driver's client -> server: what the blade did since the last one. Server -> everybody near: the heap and the blade (no edits).</summary>
    [ProtoContract]
    public class DozerWorkMsg
    {
        public const byte Dig = 0, Raise = 1, Rip = 2, Clear = 3, Fell = 4;

        [ProtoMember(1)] public long VehicleId;
        /// <summary>One entry per edit, in order.</summary>
        [ProtoMember(2)] public byte[] Op;
        [ProtoMember(3)] public int[] At;          // x, y, z
        [ProtoMember(4)] public int[] Material;
        /// <summary>The loose dirt: x, z, 16 x height of the ground, material for each tile; 16 heights in 1/32 blocks each.</summary>
        [ProtoMember(5)] public int[] Tile;
        [ProtoMember(6)] public byte[] Loose;
        /// <summary>Blade against the tracks, ripper (0 up .. 1 down), how hard it works.</summary>
        [ProtoMember(7)] public float Arm;
        [ProtoMember(8)] public float Ripper;
        [ProtoMember(9)] public float Load;
        /// <summary>The driver is getting off; everything has been put down.</summary>
        [ProtoMember(10)] public bool Done;
        /// <summary>The ripper's teeth are breaking rock.</summary>
        [ProtoMember(11)] public bool Ripping;
    }

    /// <summary>One tile of loose dirt as it is drawn.</summary>
    public struct HeapTile
    {
        public int X, Z, Material;
        public double Top;
        public double[] H;
    }

    /// <summary>
    /// The bulldozer on the client: runs blade and dirt while the local player drives (called from the physics tick, after the
    /// ride model), keeps the heap of somebody else's for drawing.
    /// </summary>
    public sealed class DozerClient
    {
        readonly ICoreClientAPI capi;
        readonly EntityDirtBike vehicle;
        readonly DirtBikeModSystem mod;
        public readonly DozerSpec Spec;

        Dozer dozer; EarthGround ground; BikeSim of;
        readonly List<byte> ops = new List<byte>(); readonly List<int> at = new List<int>(), mats = new List<int>();
        float sendTimer, clearTimer; bool working;
        public Dozer Dozer => working ? dozer : null;

        // ripper
        public bool RipperDown;
        readonly Dictionary<long, float> ripped = new Dictionary<long, float>();
        float ripShown;
        /// <summary>The teeth are in rock that gives way; they scrape over rock that is too hard.</summary>
        public bool Ripping { get; private set; }

        // what is drawn
        public float Arm, Rip, Load;
        public int HeapVersion;
        readonly List<HeapTile> tiles = new List<HeapTile>();
        readonly Dictionary<long, HeapTile> far = new Dictionary<long, HeapTile>();

        // for sounds and particles
        public float Cutting; public int FaceMaterial;
        string hint, hintKey; long hintUntil;

        public DozerClient(ICoreClientAPI capi, EntityDirtBike vehicle, DozerSpec spec)
        {
            this.capi = capi; this.vehicle = vehicle; Spec = spec;
            mod = capi.ModLoader.GetModSystem<DirtBikeModSystem>();
            Arm = vehicle.WatchedAttributes.GetFloat("dozerArm", 0.5f);
        }

        static long Key(int x, int z) => ((long)x << 32) ^ (uint)z;

        // ------------------------------------------------------------------ claims, asked once in a while per block

        readonly Dictionary<BlockPos, (bool ok, long until)> access = new Dictionary<BlockPos, (bool, long)>();
        bool Allowed(BlockPos pos)
        {
            long now = capi.InWorldEllapsedMilliseconds;
            if (access.TryGetValue(pos, out var a) && a.until > now) return a.ok;
            if (access.Count > 4000) access.Clear();
            bool mine = capi.World.Claims.TestAccess(capi.World.Player, pos, EnumBlockAccessFlags.BuildOrBreak) == EnumWorldAccessResponse.Granted;
            bool ok = mine && !Reinforced(capi, pos);
            access[pos.Copy()] = (ok, now + 4000);
            if (!mine) Hint("modernvehicles:hud-dozer-claimed");
            return ok;
        }

        /// <summary>Somebody has reinforced it (plumb and square): neither blade nor ripper touches it.</summary>
        internal static bool Reinforced(ICoreAPI api, BlockPos pos) => api.ModLoader.GetModSystem<ModSystemBlockReinforcement>()?.IsReinforced(pos) == true;

        float heldUp;
        void Hint(string key) { hint = Lang.Get(key); hintKey = key; hintUntil = capi.InWorldEllapsedMilliseconds + 1800; }

        void Report(byte op, BlockPos pos, int material)
        {
            ops.Add(op); at.Add(pos.X); at.Add(pos.Y); at.Add(pos.Z); mats.Add(material);
        }

        // ------------------------------------------------------------------ driving

        void Begin(BikeSim sim)
        {
            if (dozer != null && of == sim) { if (!working) { dozer.Resume(Math.Max(0.3, Arm)); working = true; ShowKeys(); } return; }
            of = sim;
            ground = new EarthGround(capi.World)
            {
                Allowed = Allowed,
                Edited = (pos, up, m) => { Report(up ? DozerWorkMsg.Raise : DozerWorkMsg.Dig, pos, m); mod.Heaps?.Ghost(pos, up, m); },
                Swept = (pos, b) => { Report(DozerWorkMsg.Clear, pos, 0); Crush(pos, b); },
            };
            dozer = new Dozer(sim, ground) { BladeAhead = Spec.BladeAhead, Lift = Math.Max(0.3, Arm) };
            working = true;
            ShowKeys();
        }

        /// <summary>The first few times the driver sits down.</summary>
        void ShowKeys()
        {
            if (shownKeys++ >= 3) return;
            string Key(string code) => capi.Input.GetHotKeyByCode(code)?.CurrentMapping?.ToString() ?? "?";
            hint = Lang.Get("modernvehicles:hud-dozer-keys", Key("jump"), Key("sprint"), Key("modernvehicles-gradehold"), Key("modernvehicles-ripper"));
            hintUntil = capi.InWorldEllapsedMilliseconds + 9000;
        }
        static int shownKeys;

        /// <summary>One physics tick of the driver's client, after the ride model's.</summary>
        public void Tick(float dt, BikeSim sim, in BikeInput drive)
        {
            Begin(sim);
            ground.Dimension = vehicle.Pos.Dimension;
            if (sim.Cur.InDeepWater) sim.BladeDrag = 0;
            dozer.Tick(dt, drive, new BladeInput { Raise = drive.Jump, Lower = drive.Sprint }, true);
            TickRipper(dt, sim);
            clearTimer -= dt;
            if (clearTimer <= 0) { clearTimer = 0.05f; ClearAhead(); }
            if (sim.BladeBlocked && drive.Forward) { if (hintKey != "modernvehicles:hud-dozer-tree" || capi.InWorldEllapsedMilliseconds > hintUntil) { if (dozer.Pile.HitsBank) Hint("modernvehicles:hud-dozer-bank"); else if ((heldUp += dt) > 0.8f) Hint("modernvehicles:hud-dozer-hard"); } }
            else heldUp = 0;

            DirtPile p = dozer.Pile;
            Arm = (float)dozer.Arm;
            Load = (float)Math.Min(1, dozer.Drag);
            Cutting = (float)p.CutDepth;
            FaceMaterial = 0; double most = 0;
            foreach (var t in p.Tiles) if (t.Volume > most) { most = t.Volume; FaceMaterial = t.Main; }
            HeapVersion = p.Version;
            sendTimer += dt;
            if (sendTimer >= (ops.Count > 0 ? 0.05f : 0.12f)) Send(false);
        }

        /// <summary>The local player is not at the controls any more: the dirt comes to rest.</summary>
        public void Stop()
        {
            if (!working) return;
            working = false;
            dozer.Pile.SettleAll();
            RipperDown = false; Ripping = false; Cutting = Load = 0; ripShown = 0;
            // drawn from here on like somebody else's: at the height it was left, not where an earlier driver had it
            remoteArm = Arm; remoteRip = 0; far.Clear();
            of.BladeDrag = 0;
            HeapVersion++;
            Send(true);
        }

        void Send(bool done)
        {
            sendTimer = 0;
            var msg = new DozerWorkMsg { VehicleId = vehicle.EntityId, Arm = Arm, Ripper = ripShown, Load = Load, Done = done, Ripping = Ripping };
            if (ops.Count > 0) { msg.Op = ops.ToArray(); msg.At = at.ToArray(); msg.Material = mats.ToArray(); ops.Clear(); at.Clear(); mats.Clear(); }
            Pack(dozer.Pile, msg);
            mod.SendDozerWork(msg);
        }

        static void Pack(DirtPile pile, DozerWorkMsg msg)
        {
            int n = 0;
            foreach (var t in pile.Tiles) if (t.Volume > 0.01) n++;
            if (n == 0) return;
            msg.Tile = new int[n * 4]; msg.Loose = new byte[n * 16];
            int i = 0;
            foreach (var t in pile.Tiles)
            {
                if (t.Volume <= 0.01) continue;
                msg.Tile[i * 4] = t.X; msg.Tile[i * 4 + 1] = t.Z; msg.Tile[i * 4 + 2] = (int)Math.Round(t.Ground.Top * 16); msg.Tile[i * 4 + 3] = t.Main;
                for (int k = 0; k < 16; k++) msg.Loose[i * 16 + k] = (byte)GameMath.Clamp((int)Math.Round(t.H[k] * 32), 0, 255);
                i++;
            }
        }

        // ------------------------------------------------------------------ plants, stones, trees

        readonly BlockPos tmp = new BlockPos(0, 0, 0, 0);
        readonly Dictionary<BlockPos, long> felled = new Dictionary<BlockPos, long>();
        long crushSound;

        /// <summary>Everything soft or loose that the blade's face runs into goes down in front of it.</summary>
        void ClearAhead()
        {
            BladePose b = dozer.Blade;
            if (dozer.Reversing) return;
            double hx = Math.Sin(b.Yaw), hz = Math.Cos(b.Yaw), hw = dozer.Pile.HalfWidth;
            IBlockAccessor ba = capi.World.BlockAccessor;
            tmp.SetDimension(vehicle.Pos.Dimension);
            int y0 = (int)Math.Floor(b.Edge - 0.1), y1 = (int)Math.Floor(b.Edge + 1.5), lx = int.MinValue, lz = 0;
            bool searched = false;
            for (double u = -0.2; u <= 1; u += 0.4)
                for (double w = -hw; w <= hw + 0.01; w += hw / 5)
                {
                    int x = (int)Math.Floor(b.X + hx * u + hz * w), z = (int)Math.Floor(b.Z + hz * u - hx * w);
                    if (x == lx && z == lz) continue;
                    lx = x; lz = z;
                    for (int y = y0; y <= y1; y++)
                    {
                        tmp.Set(x, y, z);
                        Block k = ba.GetBlock(tmp, BlockLayersAccess.Solid);
                        if (k.Id == 0) continue;
                        var kind = ground.Blocks.KindOf(k, ba, tmp);
                        if (kind == EarthBlocks.Kind.Soft || kind == EarthBlocks.Kind.Sweep)
                        {
                            if (!Allowed(tmp)) continue;
                            if (DozerTrees.IsCrown(k) && WholeTree(ref searched)) continue;
                            Report(DozerWorkMsg.Clear, tmp, 0);
                            Crush(tmp, k);
                            ba.SetBlock(0, tmp);
                        }
                        else if (kind == EarthBlocks.Kind.Hard && u < 0.9 && DozerTrees.IsLog(k))
                        {
                            long now = capi.InWorldEllapsedMilliseconds;
                            if (felled.TryGetValue(tmp, out long until) && until > now) { if (until > now + 1000) Hint("modernvehicles:hud-dozer-tree"); continue; }
                            if (!Allowed(tmp)) continue;
                            if (searched) continue;     // one search at a time, the next in a moment: a thick trunk is many logs
                            searched = true;
                            // the axe knows what belongs to a tree; a big one stays where it is
                            bool small = DozerTrees.OfLog(capi.World, tmp, out var tree);
                            felled[tmp.Copy()] = now + (small ? 900 : 6000);
                            if (small) foreach (BlockPos p in tree) felled[p] = now + 900;
                            if (small) Report(DozerWorkMsg.Fell, tmp, 0); else Hint("modernvehicles:hud-dozer-tree");
                        }
                    }
                }
            if (felled.Count > 5000) felled.Clear();
            if (trimmed.Count > 5000) trimmed.Clear();
        }

        /// <summary>Leaves that belong to no tree the blade could push over by them, for a while.</summary>
        readonly Dictionary<BlockPos, long> trimmed = new Dictionary<BlockPos, long>();

        /// <summary>The blade runs into leaves (at tmp). True = they stay for now: the whole tree goes over.</summary>
        bool WholeTree(ref bool searched)
        {
            long now = capi.InWorldEllapsedMilliseconds;
            if (felled.TryGetValue(tmp, out long until) && until > now) return true;
            if (trimmed.TryGetValue(tmp, out until) && until > now) return false;
            if (searched) return true;      // one search at a time, the next in a moment
            searched = true;
            bool whole = DozerTrees.OfLeaves(capi.World, tmp, out var tree, out var seen);
            if (whole) { foreach (BlockPos p in tree) felled[p] = now + 900; Report(DozerWorkMsg.Fell, tmp, 0); }
            else foreach (BlockPos p in seen) trimmed[p] = now + 4000;
            return whole;
        }

        internal static AssetLocation RipSound(IWorldAccessor world) => new AssetLocation("modernvehicles:sounds/dozer/rip" + (1 + world.Rand.Next(3)));

        void Crush(BlockPos pos, Block b)
        {
            long now = capi.ElapsedMilliseconds;
            capi.World.SpawnCubeParticles(pos, new Vec3d(pos.X + 0.5, pos.InternalY + 0.4, pos.Z + 0.5), 0.5f, 6, 0.7f);
            if (now < crushSound) return;
            crushSound = now + 90;
            AssetLocation s = b.Sounds?.Break.Location;
            if (s != null) capi.World.PlaySoundAt(s, pos.X + 0.5, pos.InternalY + 0.5, pos.Z + 0.5, null, true, 24, 0.6f);
        }

        // ------------------------------------------------------------------ ripper

        void TickRipper(float dt, BikeSim sim)
        {
            Ripping = false;
            BikeState s = sim.Cur;
            float want = RipperDown && !dozer.Reversing && s.OnGround ? 1 : 0;
            ripShown += GameMath.Clamp(want - ripShown, -dt * 1.6f, dt * 1.6f);
            Rip = ripShown;
            if (ripShown < 0.9f) return;
            float moved = Math.Abs(s.Speed) * dt;
            bool hard = false;
            double hx = Math.Sin(s.Yaw), hz = Math.Cos(s.Yaw);
            IBlockAccessor ba = capi.World.BlockAccessor;
            for (int t = -1; t <= 1; t++)
            {
                double w = t * 0.8;
                int x = (int)Math.Floor(s.X - hx * Spec.RipperBehind + hz * w), z = (int)Math.Floor(s.Z - hz * Spec.RipperBehind - hx * w);
                EarthColumn c = ground.Column(x, z, s.WheelRearY);
                if (!c.Loaded || c.Wall || Math.Abs(c.Top - s.WheelRearY) > 0.8) continue;
                tmp.SetDimension(vehicle.Pos.Dimension);
                tmp.Set(x, (int)Math.Ceiling(c.Top - 1e-6) - 1, z);
                Block b = ba.GetBlock(tmp, BlockLayersAccess.Solid);
                // under up to half a block of dirt lies the rock too
                if (ground.Blocks.KindOf(b, ba, tmp) == EarthBlocks.Kind.Dirt && ground.Blocks.HeightOf(b) <= 0.5f) { tmp.Y--; b = ba.GetBlock(tmp, BlockLayersAccess.Solid); }
                int into = ground.Blocks.Ripped(b);
                if (into == 0) { hard |= ground.Blocks.IsHardRock(b); continue; }
                if (!Allowed(tmp)) continue;
                Ripping = true;
                long key = Key(x, z);
                ripped.TryGetValue(key, out float done);
                done += moved;
                if (done < 0.45f) { ripped[key] = done; continue; }
                ripped.Remove(key);
                Report(DozerWorkMsg.Rip, tmp, into);
                capi.World.SpawnCubeParticles(tmp, new Vec3d(tmp.X + 0.5, tmp.InternalY + 1.05, tmp.Z + 0.5), 0.6f, 14, 0.8f);
                ba.SetBlock(into, tmp);
                capi.World.PlaySoundAt(RipSound(capi.World), tmp.X + 0.5, tmp.InternalY + 1, tmp.Z + 0.5, null, true, 40, 0.8f);
                dozer.Pile.Refresh(x, z);
            }
            if (ripped.Count > 300) ripped.Clear();
            if (hard && !Ripping) Hint("modernvehicles:hud-dozer-hardrock");
            // teeth in the rock hold the machine back like a good load on the blade
            if (Ripping) { sim.BladeDrag = Math.Max(sim.BladeDrag, 0.72f); Load = Math.Max(Load, 0.8f); }
            if (ripShown > 0.5f) sim.RoadGear = false;
        }

        // ------------------------------------------------------------------ drawing

        /// <summary>From the server: how somebody else's looks.</summary>
        public void OnRemote(DozerWorkMsg msg)
        {
            if (working) return;
            remoteArm = msg.Arm; remoteRip = msg.Ripper; Load = msg.Load; Ripping = msg.Ripping;
            FaceMaterial = 0; double most = 0;      // what the clods and the dust are made of
            far.Clear();
            int n = (msg.Tile?.Length ?? 0) / 4;
            if ((msg.Loose?.Length ?? 0) < n * 16) n = 0;
            for (int i = 0; i < n; i++)
            {
                var t = new HeapTile { X = msg.Tile[i * 4], Z = msg.Tile[i * 4 + 1], Top = msg.Tile[i * 4 + 2] / 16.0, Material = msg.Tile[i * 4 + 3], H = new double[16] };
                double sum = 0;
                for (int k = 0; k < 16; k++) sum += t.H[k] = msg.Loose[i * 16 + k] / 32.0;
                if (sum > most) { most = sum; FaceMaterial = t.Material; }
                far[Key(t.X, t.Z)] = t;
            }
        }
        float remoteArm = float.NaN, remoteRip;

        /// <summary>Loose dirt to draw this frame. dt lets a heap that arrives a few times a second move evenly.</summary>
        public List<HeapTile> Heap(float dt)
        {
            if (working)
            {
                tiles.Clear();
                foreach (var t in dozer.Pile.Tiles) if (t.Volume > 0.004) tiles.Add(new HeapTile { X = t.X, Z = t.Z, Top = t.Ground.Top, Material = t.Main, H = t.H });
                return tiles;
            }
            float k = 1 - (float)Math.Exp(-dt * 9);
            if (!float.IsNaN(remoteArm)) { Arm += (remoteArm - Arm) * k; Rip += (remoteRip - Rip) * k; }
            if (tiles.Count == 0 && far.Count == 0) return tiles;
            HeapVersion++;
            for (int i = tiles.Count - 1; i >= 0; i--)
            {
                HeapTile t = tiles[i];
                bool stays = far.Remove(Key(t.X, t.Z), out HeapTile want);
                double sum = 0;
                if (stays && ReferenceEquals(want.H, t.H) == false)
                {
                    for (int c = 0; c < 16; c++) { t.H[c] += (want.H[c] + want.Top - t.Top - t.H[c]) * k; sum += t.H[c]; }
                    t.Material = want.Material; tiles[i] = t;
                    keep.Add((Key(t.X, t.Z), want));
                }
                else { for (int c = 0; c < 16; c++) { t.H[c] *= 1 - k; sum += t.H[c]; } if (sum < 0.1) { tiles.RemoveAt(i); } }
            }
            foreach (var f in far) { HeapTile t = f.Value; t.H = new double[16]; tiles.Add(t); }
            foreach (var (key, t) in keep) far[key] = t;
            keep.Clear();
            return tiles;
        }
        readonly List<(long, HeapTile)> keep = new List<(long, HeapTile)>();

        // ------------------------------------------------------------------ the driver's line

        public string HudText()
        {
            if (!working) return null;
            if (hint != null && capi.InWorldEllapsedMilliseconds < hintUntil) return hint;
            string load = Lang.Get("modernvehicles:hud-dozer-load", (int)Math.Round(100 * Math.Min(1, dozer.Pile.Heap / dozer.HeapFull)));
            string rip = RipperDown ? "   " + Lang.Get("modernvehicles:hud-dozer-ripper") : "";
            if (dozer.Holding)
            {
                double g = dozer.Slope;
                string slope = g == 0 ? Lang.Get("modernvehicles:hud-dozer-level") : Lang.Get(g > 0 ? "modernvehicles:hud-dozer-up" : "modernvehicles:hud-dozer-down", (int)Math.Round(1 / Math.Abs(g)));
                return Lang.Get("modernvehicles:hud-dozer-hold", slope) + "   " + load + rip;
            }
            double l = Math.Round(dozer.Lift, 1);
            string blade = Math.Abs(l) < 0.05 ? Lang.Get("modernvehicles:hud-dozer-ground") : Lang.Get(l > 0 ? "modernvehicles:hud-dozer-above" : "modernvehicles:hud-dozer-below", Math.Abs(l).ToString("0.0"));
            return blade + "   " + load + rip;
        }

        public void ToggleHold() { if (working) dozer.ToggleHold(); }
        public void ToggleRipper() { if (working) RipperDown = !RipperDown; }
    }

    /// <summary>
    /// The bulldozer on the server: does what the driver's client reports, after checking it (who drives, how far away, land claims,
    /// real dirt, never more put down than dug), hands the heap on to the players around, keeps what was swept up, and
    /// puts the heap down by itself when the driver is gone without a word.
    /// </summary>
    public sealed class DozerServer
    {
        const double ReachAcross = 9, ReachUp = 7;
        const float EditsPerSecond = 260, EditBurst = 420;

        readonly ICoreServerAPI sapi;
        readonly EntityDirtBike vehicle;
        readonly EarthGround ground;
        readonly Dictionary<int, double> ledger = new Dictionary<int, double>();
        readonly List<ItemStack> swept = new List<ItemStack>();
        DozerWorkMsg last;
        /// <summary>0..1: how hard the blade works, as the driver's client says (0 = nobody drives).</summary>
        public float Load => last?.Load ?? 0;
        IServerPlayer driver; string driverUid;
        float tokens = EditBurst, fellRest, quiet, sweptAge, auditTimer;
        int audited;

        public DozerServer(ICoreServerAPI sapi, EntityDirtBike vehicle)
        {
            this.sapi = sapi; this.vehicle = vehicle;
            ground = new EarthGround(sapi.World) { Allowed = MayChange, Swept = Collect };
        }

        readonly Dictionary<BlockPos, (bool ok, long until)> access = new Dictionary<BlockPos, (bool, long)>();
        bool MayChange(BlockPos pos)
        {
            if (driver == null) return false;
            long now = sapi.World.ElapsedMilliseconds;
            if (access.TryGetValue(pos, out var a) && a.until > now) return a.ok;
            if (access.Count > 4000) access.Clear();
            bool ok = sapi.World.Claims.TestAccess(driver, pos, EnumBlockAccessFlags.BuildOrBreak) == EnumWorldAccessResponse.Granted && !DozerClient.Reinforced(sapi, pos);
            access[pos.Copy()] = (ok, now + 3000);
            return ok;
        }

        void Collect(BlockPos pos, Block b)
        {
            ItemStack[] drops = null;
            try { drops = b.GetDrops(sapi.World, pos, driver); } catch { }
            if (drops == null) return;
            foreach (ItemStack s in drops) Keep(s);
        }

        void Keep(ItemStack s)
        {
            if (s == null || s.StackSize <= 0) return;
            foreach (ItemStack h in swept)
                if (h.StackSize + s.StackSize <= h.Collectible.MaxStackSize && h.Equals(sapi.World, s, GlobalConstants.IgnoredStackAttributes)) { h.StackSize += s.StackSize; return; }
            swept.Add(s.Clone());
        }

        public void OnWork(IServerPlayer from, DozerWorkMsg msg)
        {
            bool drives = from.Entity?.MountedOn is DirtBikeSeat seat && seat.CanControl && seat.Entity == vehicle;
            if (drives) { if (driverUid != from.PlayerUID) access.Clear(); driverUid = from.PlayerUID; }
            // the last words of somebody who has just got off
            else if (!(msg.Done && from.PlayerUID == driverUid && last != null)) return;
            driver = from;
            quiet = 0;
            ground.Dimension = vehicle.Pos.Dimension;
            int n = Math.Min(msg.Op?.Length ?? 0, Math.Min((msg.At?.Length ?? 0) / 3, msg.Material?.Length ?? 0));
            for (int i = 0; i < n; i++) Apply(msg.Op[i], msg.At[i * 3], msg.At[i * 3 + 1], msg.At[i * 3 + 2], msg.Material[i]);

            msg.Op = null; msg.At = null; msg.Material = null;
            if ((msg.Tile?.Length ?? 0) > 4 * 400 || (msg.Loose?.Length ?? 0) < (msg.Tile?.Length ?? 0) * 4) { msg.Tile = null; msg.Loose = null; }
            msg.Arm = float.IsFinite(msg.Arm) ? GameMath.Clamp(msg.Arm, -2f, 2.5f) : 0;
            msg.Load = float.IsFinite(msg.Load) ? GameMath.Clamp(msg.Load, 0f, 1f) : 0;
            msg.Ripper = float.IsFinite(msg.Ripper) ? GameMath.Clamp(msg.Ripper, 0f, 1f) : 0;
            last = msg;
            if (msg.Done) { vehicle.WatchedAttributes.SetFloat("dozerArm", msg.Arm); DropSwept(true); last = null; }
            foreach (IPlayer p in sapi.World.AllOnlinePlayers)
                if (p != from && p.Entity != null && p.Entity.Pos.Dimension == vehicle.Pos.Dimension && p.Entity.Pos.SquareDistanceTo(vehicle.Pos) < 128 * 128)
                    vehicle.ModSys.SendDozerView(p as IServerPlayer, msg);
        }

        readonly BlockPos pos = new BlockPos(0, 0, 0, 0);

        void Apply(byte op, int x, int y, int z, int material)
        {
            pos.SetDimension(vehicle.Pos.Dimension);
            pos.Set(x, y, z);
            double dx = x + 0.5 - vehicle.Pos.X, dz = z + 0.5 - vehicle.Pos.Z;
            bool ok = tokens >= 1 && dx * dx + dz * dz < ReachAcross * ReachAcross && Math.Abs(y + 0.5 - vehicle.Pos.Y) < (op == DozerWorkMsg.Raise ? 26 : ReachUp);
            if (ok)
            {
                tokens--;
                switch (op)
                {
                    case DozerWorkMsg.Dig:
                        int m = ground.DigBlock(x, y, z, out double v);
                        ok = m != 0;
                        if (ok) { Add(m, v); audited++; }
                        break;
                    case DozerWorkMsg.Raise:
                        double all = 0; foreach (double q in ledger.Values) all += q;
                        bool dug = ledger.TryGetValue(material, out double of);    // only what has been dug can be put down
                        int replaced = 0;
                        ok = dug && all >= 0.24 && of > -2 && ground.RaiseBlock(x, y, z, material, out _, out replaced);
                        if (ok)
                        {
                            Add(material, -0.5);
                            if (replaced != 0) { Add(replaced, 0.5); Add(material, -0.5); }   // half of something else became part of this block
                            audited++; sweptAge = 0;
                            if (swept.Count > 0 && sapi.World.Rand.NextDouble() < 0.5) SpawnOne(x + 0.5, y + 1.1, z + 0.5);
                        }
                        break;
                    case DozerWorkMsg.Rip:
                    {
                        Block b = sapi.World.BlockAccessor.GetBlock(pos, BlockLayersAccess.Solid);
                        int into = ground.Blocks.Ripped(b);
                        ok = into != 0 && MayChange(pos);
                        if (ok)
                        {
                            sapi.World.BlockAccessor.SetBlock(into, pos); tokens -= 20; audited++;
                            sapi.World.PlaySoundAt(DozerClient.RipSound(sapi.World), pos.X + 0.5, pos.InternalY + 1, pos.Z + 0.5, driver, true, 40, 0.8f);
                        }
                        break;
                    }
                    case DozerWorkMsg.Clear:
                    {
                        Block b = sapi.World.BlockAccessor.GetBlock(pos, BlockLayersAccess.Solid);
                        if (b.Id == 0) return;
                        var k = ground.Blocks.KindOf(b, sapi.World.BlockAccessor, pos);
                        ok = (k == EarthBlocks.Kind.Soft || k == EarthBlocks.Kind.Sweep) && MayChange(pos);
                        if (ok) { Collect(pos, b); sapi.World.BlockAccessor.SetBlock(0, pos); }
                        break;
                    }
                    case DozerWorkMsg.Fell: Fell(); return;
                    default: return;
                }
            }
            if (!ok) sapi.World.BlockAccessor.MarkBlockDirty(pos.Copy());   // the driver's copy is put right
        }

        void Add(int m, double v) { ledger.TryGetValue(m, out double h); ledger[m] = h + v; }

        void Fell()
        {
            if (fellRest > 0) return;
            Block b = sapi.World.BlockAccessor.GetBlock(pos, BlockLayersAccess.Solid);
            bool log = DozerTrees.IsLog(b);
            if (!log && !DozerTrees.IsCrown(b) || !MayChange(pos)) return;
            fellRest = 0.15f;
            if (!(log ? DozerTrees.OfLog(sapi.World, pos, out var tree) : DozerTrees.OfLeaves(sapi.World, pos, out tree, out _))) return;
            foreach (BlockPos p in tree) if (!MayChange(p)) return;
            TreeFallMsg fall = DozerTrees.Message(sapi.World, tree, vehicle.EntityId, vehicle.Pos.Yaw, vehicle.Pos.X, vehicle.Pos.Z);
            if (fall != null)
                foreach (IPlayer p in sapi.World.AllOnlinePlayers)
                    if (p.Entity != null && p.Entity.Pos.Dimension == vehicle.Pos.Dimension && p.Entity.Pos.SquareDistanceTo(vehicle.Pos) < 128 * 128) vehicle.ModSys.SendTreeFall(p as IServerPlayer, fall);
            sapi.World.PlaySoundAt(new AssetLocation("game:sounds/effect/treefell"), pos.X + 0.5, pos.InternalY + 0.5, pos.Z + 0.5, null, true, 32, log ? 0.8f : 0.45f);
            if (log) sapi.World.PlaySoundAt(new AssetLocation("modernvehicles:sounds/dozer/crack" + (1 + sapi.World.Rand.Next(3))), pos.X + 0.5, pos.InternalY + 0.5, pos.Z + 0.5, null, true, 40, 0.9f);
            foreach (BlockPos p in tree)
            {
                Block t = sapi.World.BlockAccessor.GetBlock(p);
                if (t.Id == 0) continue;
                if (t.BlockMaterial == EnumBlockMaterial.Wood || sapi.World.Rand.NextDouble() < 0.4) Collect(p, t);
                sapi.World.BlockAccessor.SetBlock(0, p);
            }
            sapi.World.Logger.Audit("{0} pushed over a tree with a bulldozer at {1}.", driver?.PlayerName, pos);
        }

        void SpawnOne(double x, double y, double z)
        {
            ItemStack s = swept[swept.Count - 1];
            swept.RemoveAt(swept.Count - 1);
            sapi.World.SpawnItemEntity(s, new Vec3d(x, y + (vehicle.Pos.InternalY - vehicle.Pos.Y), z), new Vec3d(0, 0.05, 0));
        }

        /// <summary>What was swept up lands beside the blade.</summary>
        void DropSwept(bool all)
        {
            double hx = Math.Sin(vehicle.Pos.Yaw), hz = Math.Cos(vehicle.Pos.Yaw); int side = 1;
            while (swept.Count > 0)
            {
                double w = 3 * side; side = -side;
                SpawnOne(vehicle.Pos.X + hx * 2.6 + hz * w, vehicle.Pos.Y + 1.2, vehicle.Pos.Z + hz * 2.6 - hx * w);
                if (!all) break;
            }
            sweptAge = 0;
        }

        public void Tick(float dt)
        {
            tokens = Math.Min(EditBurst, tokens + EditsPerSecond * dt);
            fellRest -= dt;
            if (swept.Count > 0) { sweptAge += dt; if (sweptAge > 5) { DropSwept(false); sweptAge = 4.5f; } }
            auditTimer += dt;
            if (auditTimer > 20)
            {
                auditTimer = 0;
                if (audited > 0 && driver != null) sapi.World.Logger.Audit("{0} moved {1} half blocks of ground with a bulldozer around {2}.", driver.PlayerName, audited, vehicle.Pos.AsBlockPos);
                audited = 0;
            }
            if (last == null) return;
            quiet += dt;
            bool there = driver?.Entity?.MountedOn?.Entity == vehicle && driver.ConnectionState == EnumClientState.Playing;
            if (there ? quiet > 20 : quiet > 1.5f) PutDown();
        }

        /// <summary>This player leaves the game at the controls. It may be the server that stops, so there is no waiting for the next ticks.</summary>
        public void DriverLeaves(IServerPlayer player) { if (player != null && player.PlayerUID == driverUid) PutDown(player); }

        /// <summary>The driver has gone and did not say how it lies: the last heap that came becomes ground here.</summary>
        public void PutDown(IServerPlayer leaving = null)
        {
            DozerWorkMsg msg = last; last = null;
            if (msg == null) return;
            int n = (msg.Tile?.Length ?? 0) / 4;
            if (n > 0 && driver != null)
            {
                double all = 0; foreach (double q in ledger.Values) all += q;
                var pile = new DirtPile(ground);
                double sum = 0;
                for (int i = 0; i < n; i++) for (int k = 0; k < 16; k++) sum += msg.Loose[i * 16 + k] / 512.0;
                double share = sum > 0 ? Math.Min(1, Math.Max(0, all) / sum) : 0;
                for (int i = 0; i < n; i++)
                {
                    int x = msg.Tile[i * 4], z = msg.Tile[i * 4 + 1], m = msg.Tile[i * 4 + 3];
                    double dx = x + 0.5 - vehicle.Pos.X, dz = z + 0.5 - vehicle.Pos.Z, v = 0;
                    if (dx * dx + dz * dz > 14 * 14 || !ledger.ContainsKey(m) || ground.Blocks.Material(m) == null) continue;
                    for (int k = 0; k < 16; k++) v += msg.Loose[i * 16 + k] / 512.0;
                    pile.Drop(x, z, m, v * share, msg.Tile[i * 4 + 2] / 16.0);
                }
                // what the driver's client held back for the next half block is not in its heap; dug it was
                int main = 0; double most = 0;
                foreach (var q in ledger) if (q.Value > most) { most = q.Value; main = q.Key; }
                if (main != 0 && all > sum) pile.Keep(main, Math.Min(3, all - sum));
                pile.SettleAll();
                ledger.Clear();
                sapi.World.Logger.Audit("The bulldozer of {0} put down {1} half blocks of ground that lay before its blade around {2}.", driver.PlayerName, (int)Math.Round(pile.Placed * 2), vehicle.Pos.AsBlockPos);
            }
            vehicle.WatchedAttributes.SetFloat("dozerArm", msg.Arm);
            DropSwept(true);
            var clear = new DozerWorkMsg { VehicleId = vehicle.EntityId, Arm = msg.Arm, Done = true };
            foreach (IPlayer p in sapi.World.AllOnlinePlayers) if (p is IServerPlayer sp && sp != leaving && sp.ConnectionState == EnumClientState.Playing) vehicle.ModSys.SendDozerView(sp, clear);
        }
    }
}
