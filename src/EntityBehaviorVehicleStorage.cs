using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Config;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.GameContent;

namespace DirtBike
{
    /// <summary>
    /// Cargo space of a vehicle (0.500: golf cart bag well, UTV bed). Size, title and the part of the model that opens it
    /// come from <c>attributes.vehicle.storage</c> (<see cref="StorageSpec"/>); without that block the behavior does nothing.
    ///
    /// Server-authoritative: a right click on the storage box (<see cref="EntityDirtBike.IntersectsRay"/> reports it as
    /// selection box 1) reaches the server as an ordinary entity interaction. The server checks range and land claim, opens the
    /// inventory for that player and sends the contents; only then does the client show the dialog. From there on
    /// the engine's own inventory code does the work, the same as for a chest: every move is a packet the server validates,
    /// and slot changes go to everybody who has it open.
    ///
    /// Never lost, never doubled:
    ///   - the contents live in the entity's server-only Attributes, rewritten on every change (not only when the entity is
    ///     saved), so a chunk unload or an autosave at any moment has the current state;
    ///   - the engine routes inventory packets by inventory id alone, so the inventory itself refuses players that are not
    ///     in range any more (<see cref="VehicleInventory"/>);
    ///   - a viewer who walks off, dies or is driven away from is closed out by the server within half a second, a disconnect
    ///     closes it through the engine;
    ///   - the vehicle cannot be picked up while it holds anything, and drops the contents should it ever be killed.
    /// </summary>
    public class EntityBehaviorVehicleStorage : EntityBehavior
    {
        public const string Code = "modernvehiclesstorage";
        const string TreeKey = "dirtbikeStorage";
        /// <summary>Watched: the storage holds something (the renderers show the model's cargo then; what it is stays on the server).</summary>
        public const string LoadedKey = "dirtbikeLoaded";
        /// <summary>Watched: there is something on the bed (<see cref="StorageSpec.BedSlots"/>).</summary>
        public const string BedLoadedKey = "morvehiclesBedLoaded";
        /// <summary>Watched: somebody has it open (models with a lid show it).</summary>
        public const string OpenKey = "morvehiclesOpen";
        // entity packets; 1 and the inventory ids (7, 8, 9, 30) are the engine's
        const int PacketOpen = 5301, PacketClose = 5302;
        const string OpenSound = "game:sounds/block/chestopen", CloseSound = "game:sounds/block/chestclose";
        /// <summary>Blocks on top of the player's reach before an open storage closes (the vehicle may roll a little).</summary>
        const double RangeSlack = 1.0;

        VehicleInventory inv;
        CargoContainer container;
        ICoreServerAPI sapi;
        ICoreClientAPI capi;
        GuiDialogCreatureContents dialog;
        float watchTimer, perishTimer;
        readonly Dictionary<string, long> lastUse = new Dictionary<string, long>();

        public StorageSpec Spec { get; private set; }

        public EntityBehaviorVehicleStorage(Entity entity) : base(entity) { }

        public override string PropertyName() => Code;

        /// <summary>Nothing in it. Server only (clients know the contents just while the dialog is open).</summary>
        public bool IsEmpty => inv == null || inv.Empty;

        /// <summary>Something lies on the bed. Server only.</summary>
        public bool BedFull => AnyIn(true);

        /// <summary>Somebody sleeps in the bed: nothing can be put on it meanwhile (both sides).</summary>
        public Func<bool> BedTaken;

        bool AnyIn(bool bed)
        {
            for (int i = 0; inv != null && i < inv.Count; i++)
                if (IsBedSlot(i) == bed && !inv[i].Empty) return true;
            return false;
        }

        bool IsBedSlot(int slot) => slot >= Spec.Slots && slot < Spec.TotalSlots;

        public override void Initialize(EntityProperties properties, JsonObject attributes)
        {
            base.Initialize(properties, attributes);
            Spec = VehicleProfile.For(properties, entity.Api.Logger).Storage;
            capi = entity.Api as ICoreClientAPI;
            sapi = entity.Api as ICoreServerAPI;
            if (Spec == null || sapi == null) return;

            ITreeAttribute saved = entity.Attributes.GetTreeAttribute(TreeKey);
            MakeInventory(Math.Max(Spec.TotalSlots, UsedSlots(saved)));
            if (saved != null) inv.FromTreeAttributes(saved);
            InitContainer();   // resolves the items
            inv.SlotModified += _ => { if (batching) batched = true; else Store(); };
            ShowLoaded();
            ShowOpen(false);
        }

        void ShowLoaded()
        {
            Show(LoadedKey, AnyIn(false));
            if (Spec.BedSlots > 0) Show(BedLoadedKey, AnyIn(true));
        }

        void ShowOpen(bool open)
        {
            if (Spec.Lid) Show(OpenKey, open);
        }

        void Show(string key, bool on)
        {
            if (entity.WatchedAttributes.GetBool(key) != on) entity.WatchedAttributes.SetBool(key, on);
        }

        /// <summary>Slots a saved inventory needs: an update that ships a smaller boot must not eat what is in the last slots.</summary>
        static int UsedSlots(ITreeAttribute saved)
        {
            int n = 0;
            ITreeAttribute slots = saved?.GetTreeAttribute("slots");
            for (int i = Math.Min(saved?.GetInt("qslots") ?? 0, StorageSpec.MaxSlots) - 1; i >= 0 && n == 0; i--)
                if (slots?.GetItemstack(i.ToString()) != null) n = i + 1;
            return n;
        }

        void MakeInventory(int slots)
        {
            inv = new VehicleInventory(this, slots, "dirtbikestorage", entity.EntityId.ToString(), entity.Api,
                (id, self) => IsBedSlot(id) ? new BedSlot(self, () => BedTaken?.Invoke() ?? false) : Spec.Accepts != null ? new OnlySlot(self, Spec.Accepts) : new ItemSlotSurvival(self));
            inv.BaseWeight = 1;   // as a chest: shift + click goes here before the player's own slots
            container = new CargoContainer(() => inv);
        }

        // ================================================================== for the implements (server)

        bool batching, batched;
        /// <summary>Many changes, written down once.</summary>
        internal void Batch(Action work)
        {
            batching = true; batched = false;
            try { work(); }
            finally { batching = false; if (batched) Store(); }
        }

        /// <summary>The first slot that holds such a thing, or null.</summary>
        internal ItemSlot First(System.Func<ItemStack, bool> what)
        {
            for (int i = 0; inv != null && i < inv.Count; i++) if (!inv[i].Empty && what(inv[i].Itemstack)) return inv[i];
            return null;
        }

        /// <summary>Puts it in; returns what found no place, or null.</summary>
        internal ItemStack Add(ItemStack stack)
        {
            if (inv == null) return stack;
            var from = new DummySlot(stack.Clone());
            // first where the same already lies
            for (int pass = 0; pass < 2; pass++)
                for (int i = 0; i < inv.Count && !from.Empty; i++)
                    if (inv[i].Empty == (pass == 1) && from.TryPutInto(entity.World, inv[i], from.StackSize) > 0) inv[i].MarkDirty();
            return from.Empty ? null : from.Itemstack;
        }

        /// <summary>At least one of these would find a place.</summary>
        internal bool Fits(ItemStack stack)
        {
            for (int i = 0; inv != null && i < inv.Count; i++)
                if (inv[i].Empty || inv[i].Itemstack.Collectible.GetMergableQuantity(inv[i].Itemstack, stack, EnumMergePriority.AutoMerge) > 0) return true;
            return false;
        }

        internal int ItemCount { get { int n = 0; for (int i = 0; inv != null && i < inv.Count; i++) n += inv[i].StackSize; return n; } }
        internal int UsedPercent
        {
            get
            {
                if (inv == null || inv.Count == 0) return 0;
                double n = 0;
                for (int i = 0; i < inv.Count; i++) if (!inv[i].Empty) n += Math.Min(1, (double)inv[i].StackSize / Math.Max(1, inv[i].Itemstack.Collectible.MaxStackSize));
                return n > 0 ? Math.Max(1, (int)(100 * n / inv.Count)) : 0;
            }
        }

        void InitContainer() => container.Init(entity.Api, () => entity.Pos.AsBlockPos, Store);

        /// <summary>Server: writes the contents into the saved attributes. A new tree every time: the old one may be being saved on another thread.</summary>
        void Store()
        {
            if (sapi == null || inv == null) return;
            var tree = new TreeAttribute();
            inv.ToTreeAttributes(tree);
            entity.Attributes[TreeKey] = tree;
            ShowLoaded();
            sapi.World.BlockAccessor.GetChunkAtBlockPos(entity.Pos.AsBlockPos)?.MarkModified();
        }

        // ================================================================== access

        /// <summary>The player is alive and close enough to reach into the vehicle.</summary>
        internal bool InReach(IPlayer player)
        {
            EntityPlayer ep = player?.Entity;
            if (ep == null || !ep.Alive || !entity.Alive) return false;
            if (capi != null) return true;   // the server decides
            if (ep.Pos.Dimension != entity.Pos.Dimension) return false;
            Vec3d eye = ep.LocalEyePos;
            double d = entity.SelectionBox.ToDouble().Translate(entity.Pos.X, entity.Pos.Y, entity.Pos.Z)
                .ShortestDistanceFrom(ep.Pos.X + eye.X, ep.Pos.Y + eye.Y, ep.Pos.Z + eye.Z);
            return d <= player.WorldData.PickingRange + RangeSlack;
        }

        /// <summary>
        /// A right click on the storage box. Runs on both sides; the client only has to not mount. Server: opens, or closes
        /// when this player has it open already.
        /// </summary>
        public void Use(EntityAgent byEntity)
        {
            if (sapi == null || Spec == null || inv == null || !entity.Alive) return;
            if (!(byEntity is EntityPlayer ep) || !(ep.Player is IServerPlayer player)) return;

            // a held mouse button repeats the interaction: that must not flap the dialog
            long now = entity.World.ElapsedMilliseconds;
            bool repeat = lastUse.TryGetValue(player.PlayerUID, out long last) && now - last < 400;
            lastUse[player.PlayerUID] = now;
            if (repeat) return;

            if (inv.HasOpened(player)) { CloseFor(player); return; }
            if (!InReach(player)) return;
            // tells the player itself when the land is claimed (the owner may always open their own)
            if (!VehicleAccess.Allowed(entity, player, EnumBlockAccessFlags.Use)) return;

            bool first = inv.openedByPlayerGUIds.Count == 0;
            player.InventoryManager.OpenInventory(inv);
            sapi.Network.SendEntityPacket(player, entity.EntityId, PacketOpen, Contents());
            if (first) Sound(OpenSound);
            ShowOpen(true);
            entity.World.Logger.Audit("{0} opened the storage of a {1} at {2}.", player.PlayerName, entity.Code, entity.Pos.AsBlockPos);
        }

        byte[] Contents()
        {
            var tree = new TreeAttribute();
            inv.ToTreeAttributes(tree);
            using (var ms = new MemoryStream())
            using (var w = new BinaryWriter(ms))
            {
                tree.ToBytes(w);
                w.Flush();
                return ms.ToArray();
            }
        }

        void Sound(string code) => entity.World.PlaySoundAt(new AssetLocation(code), entity, null, true, 12, 0.6f);

        /// <summary>Server: takes the storage away from a viewer and closes the dialog.</summary>
        void CloseFor(IServerPlayer player)
        {
            player.InventoryManager.CloseInventory(inv);
            if (player.ConnectionState == EnumClientState.Playing) sapi.Network.SendEntityPacket(player, entity.EntityId, PacketClose);
        }

        /// <summary>Server: closes it for everybody (pickup, death, despawn).</summary>
        public void CloseForAll()
        {
            if (sapi == null || inv == null) return;
            foreach (string uid in inv.openedByPlayerGUIds.ToArray())
            {
                if (entity.World.PlayerByUid(uid) is IServerPlayer p) CloseFor(p);
                else inv.openedByPlayerGUIds.Remove(uid);
            }
        }

        public override void OnGameTick(float dt)
        {
            if (sapi == null || inv == null) return;
            watchTimer += dt;
            if (watchTimer >= 0.5f)
            {
                watchTimer = 0;
                WatchViewers();
            }
            perishTimer += dt;
            if (perishTimer >= 5f)
            {
                perishTimer = 0;
                if (!inv.Empty) container.OnTick(5f);
            }
        }

        int viewers;

        void WatchViewers()
        {
            if (inv.openedByPlayerGUIds.Count > 0)
            {
                foreach (string uid in inv.openedByPlayerGUIds.ToArray())
                {
                    var p = entity.World.PlayerByUid(uid) as IServerPlayer;
                    if (p == null || p.ConnectionState != EnumClientState.Playing) inv.openedByPlayerGUIds.Remove(uid);
                    else if (!InReach(p)) CloseFor(p);
                }
            }
            int n = inv.openedByPlayerGUIds.Count;
            if (n == 0 && viewers > 0) { Sound(CloseSound); lastUse.Clear(); }
            ShowOpen(n > 0);
            viewers = n;
        }

        // ================================================================== packets

        public override void OnReceivedClientPacket(IServerPlayer player, int packetid, byte[] data, ref EnumHandling handled)
        {
            // the dialog wraps its slot packets (activate, move, flip) into entity packets with the engine's own ids
            if (inv == null || packetid < 7 || packetid > 9) return;
            handled = EnumHandling.PreventSubsequent;
            if (inv.CanPlayerModify(player, player.Entity?.Pos)) inv.InvNetworkUtil.HandleClientPacket(player, packetid, data);
            else Resync(player);
        }

        /// <summary>
        /// The player's client already moved the item on its side: send it the truth about its own slots. (The storage side
        /// needs nothing, the dialog is closing.)
        /// </summary>
        internal static void Resync(IPlayer player)
        {
            player.InventoryManager.MouseItemSlot?.MarkDirty();
            foreach (string name in new[] { GlobalConstants.hotBarInvClassName, GlobalConstants.backpackInvClassName })
                if (player.InventoryManager.GetOwnInventory(name) is InventoryBase own)
                    for (int i = 0; i < own.Count; i++) own.MarkSlotDirty(i);
        }

        public override void OnReceivedServerPacket(int packetid, byte[] data, ref EnumHandling handled)
        {
            if (capi == null || (packetid != PacketOpen && packetid != PacketClose)) return;
            handled = EnumHandling.PreventSubsequent;
            if (packetid == PacketClose) { dialog?.TryClose(); return; }
            if (Spec == null || data == null) return;

            var tree = new TreeAttribute();
            using (var ms = new MemoryStream(data))
            using (var r = new BinaryReader(ms)) tree.FromBytes(r);
            int slots = tree.GetInt("qslots");
            if (inv == null || inv.Count != slots)
            {
                dialog?.TryClose();
                MakeInventory(slots);
                InitContainer();   // perish rates shown in the tooltips
            }
            inv.FromTreeAttributes(tree);
            inv.ResolveBlocksOrItems();
            capi.World.Player.InventoryManager.OpenInventory(inv);
            if (dialog != null && dialog.IsOpened()) return;
            dialog = Spec.BedSlots > 0 && inv.Count == Spec.TotalSlots ? new GuiDialogSleeperStorage(inv, entity, capi, Code, Spec)
                : new GuiDialogCreatureContents(inv, entity, capi, Code, Lang.Get(Spec.Title));
            if (dialog.TryOpen())
            {
                dialog.OnClosed += () => dialog = null;   // it has closed the inventory and told the server
                return;
            }
            dialog = null;
            capi.World.Player.InventoryManager.CloseInventoryAndSync(inv);
        }

        // ================================================================== end of life

        public override void OnEntityDeath(DamageSource damageSourceForDeath)
        {
            if (sapi != null && inv != null)
            {
                CloseForAll();
                if (!inv.Empty)
                {
                    inv.DropAll(entity.Pos.XYZ.Add(0, 0.5, 0));
                    Store();
                }
            }
            base.OnEntityDeath(damageSourceForDeath);
        }

        public override void OnEntityDespawn(EntityDespawnData despawn)
        {
            CloseForAll();
            dialog?.TryClose();
            dialog = null;
            base.OnEntityDespawn(despawn);
        }

        public override void OnStoreCollectibleMappings(Dictionary<int, AssetLocation> blockIdMapping, Dictionary<int, AssetLocation> itemIdMapping)
        {
            if (inv != null) container.OnStoreCollectibleMappings(blockIdMapping, itemIdMapping);
        }

        public override void OnLoadCollectibleMappings(IWorldAccessor worldForNewMappings, Dictionary<int, AssetLocation> oldBlockIdMapping, Dictionary<int, AssetLocation> oldItemIdMapping, bool resolveImports)
        {
            if (inv == null) return;
            container.OnLoadCollectibleMappings(worldForNewMappings, oldBlockIdMapping, oldItemIdMapping, 0, resolveImports);
            Store();
        }

        /// <summary>Food spoils by the climate (and room) the vehicle stands in, as in a chest.</summary>
        sealed class CargoContainer : InWorldContainer
        {
            public CargoContainer(InventorySupplierDelegate supplier) : base(supplier, "inventory") { }
            /// <summary>The original looks for a block entity at the position: that would be somebody else's chest.</summary>
            protected override void OnInventoryClearedMidTick() { }
        }
    }

    /// <summary>A place on the bed of a sleeper trailer: takes nothing while somebody sleeps there.</summary>
    public sealed class BedSlot : ItemSlotSurvival
    {
        readonly Func<bool> taken;
        public BedSlot(InventoryBase inventory, Func<bool> taken) : base(inventory) { this.taken = taken; }
        public override bool CanHold(ItemSlot sourceSlot) => !taken() && base.CanHold(sourceSlot);
        public override bool CanTakeFrom(ItemSlot sourceSlot, EnumMergePriority priority = EnumMergePriority.AutoMerge) => !taken() && base.CanTakeFrom(sourceSlot, priority);
    }

    /// <summary>The hopper of an implement: takes only what that one works with.</summary>
    public sealed class OnlySlot : ItemSlotSurvival
    {
        readonly string what;
        public OnlySlot(InventoryBase inventory, string what) : base(inventory) { this.what = what; }
        public override bool CanHold(ItemSlot sourceSlot) => FieldWorker.Accepts(what, sourceSlot?.Itemstack) && base.CanHold(sourceSlot);
        public override bool CanTakeFrom(ItemSlot sourceSlot, EnumMergePriority priority = EnumMergePriority.AutoMerge) => FieldWorker.Accepts(what, sourceSlot?.Itemstack) && base.CanTakeFrom(sourceSlot, priority);
    }

    /// <summary>The inventory of a vehicle: only for players who can reach it, whatever way their packets take.</summary>
    public sealed class VehicleInventory : InventoryGeneric
    {
        readonly EntityBehaviorVehicleStorage owner;

        public VehicleInventory(EntityBehaviorVehicleStorage owner, int slots, string className, string instanceId, ICoreAPI api, NewSlotDelegate newSlot)
            : base(slots, className, instanceId, api, newSlot)
        {
            this.owner = owner;
        }

        public override bool CanPlayerAccess(IPlayer player, EntityPos position) => owner.InReach(player);

        public override object ActivateSlot(int slotId, ItemSlot sourceSlot, ref ItemStackMoveOperation op)
        {
            // a click on a slot is the one packet the engine does not run past CanPlayerModify
            if (Api.Side == EnumAppSide.Server && (slotId < 0 || slotId >= Count || !CanPlayerModify(op.ActingPlayer, null)))
            {
                if (op.ActingPlayer != null) EntityBehaviorVehicleStorage.Resync(op.ActingPlayer);
                return null;
            }
            return base.ActivateSlot(slotId, sourceSlot, ref op);
        }
    }
}
