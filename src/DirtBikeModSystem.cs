using System;
using System.Collections.Generic;
using System.IO;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Config;
using Vintagestory.API.Server;

namespace DirtBike
{
    public class DirtBikeModSystem : ModSystem
    {
        public const string ConfigFile = "modernvehicles.json";
        public const string ChannelName = "modernvehicles";
        /// <summary>
        /// Earlier mod ids: dirtbike up to 0.500, morvehicles from 0.600 to 0.700. Old worlds are converted by the game from
        /// config/remaps.json (items and blocks) and config/remapentities.json (placed vehicles). What a saved vehicle or
        /// block carries besides its code must keep its name: the entity classes EntityDirtBike / EntityTrailer, the block
        /// and block entity classes MorvTravel*, the mountable class morvehiclesbunk, the dirtbike* and morvehicles*
        /// attributes, the world options morv* and the hotkey morvehicles-hitch (players' key bindings).
        /// </summary>
        public static readonly string[] OldModIds = { "morvehicles", "dirtbike" };

        DirtBikeConfig config = new DirtBikeConfig();

        /// <summary>Active config for this side. On clients it is replaced by the server's copy on join.</summary>
        public DirtBikeConfig Config
        {
            get => config;
            private set { config = value ?? new DirtBikeConfig(); config.SanitizePresentation(); ConfigRevision++; }
        }

        /// <summary>Changes whenever <see cref="Config"/> is replaced (physics hosts re-read their SimTuning then).</summary>
        public int ConfigRevision { get; private set; }

        readonly Dictionary<string, long> dismountLast = new Dictionary<string, long>();
        IServerNetworkChannel serverChannel;
        ICoreServerAPI sapiRef;

        static readonly object configCopyLock = new object();

        /// <summary>First start after the mod id changed: the settings tuned under the old name go on under the new one (the old file stays).</summary>
        static void AdoptOldConfig(ICoreAPI api, string oldName, string newName)
        {
            string from = Path.Combine(GamePaths.ModConfig, oldName), to = Path.Combine(GamePaths.ModConfig, newName);
            lock (configCopyLock)   // single player: client and server start on two threads
            {
                try
                {
                    if (File.Exists(to) || !File.Exists(from)) return;
                    File.Copy(from, to);
                    api.Logger.Notification("[modernvehicles] Copied ModConfig/{0} to {1} (new mod id).", oldName, newName);
                }
                catch (Exception e) { api.Logger.Warning("[modernvehicles] Could not copy ModConfig/{0} to {1}: {2}", oldName, newName, e.Message); }
            }
        }

        static string OldModInstalled(ICoreAPI api) => Array.Find(OldModIds, api.ModLoader.IsModEnabled);

        public override void Start(ICoreAPI api)
        {
            foreach (string old in OldModIds)   // the newest old file wins: the copy happens only while the new one is missing
            {
                AdoptOldConfig(api, old + ".json", ConfigFile);
                if (api.Side == EnumAppSide.Client) AdoptOldConfig(api, old + "-client.json", DirtBikeClientConfig.FileName);
            }
            string oldMod = OldModInstalled(api);
            if (oldMod != null) api.Logger.Error("[modernvehicles] An old version of this mod (mod id {0}) is installed as well. Remove the {0}_*.zip from the Mods folder.", oldMod);
            api.RegisterEntity("EntityDirtBike", typeof(EntityDirtBike));
            api.RegisterEntity("EntityTrailer", typeof(EntityTrailer));
            api.RegisterEntityBehaviorClass("modernvehiclesphysics", typeof(EntityBehaviorDirtBikePhysics));
            api.RegisterEntityBehaviorClass(EntityBehaviorVehicleStorage.Code, typeof(EntityBehaviorVehicleStorage));
            api.RegisterItemClass("ItemDirtBike", typeof(ItemDirtBike));
            api.RegisterBlockClass("MorvTravelShell", typeof(BlockTravelShell));
            api.RegisterBlockClass("MorvTravelStove", typeof(BlockTravelStove));
            api.RegisterBlockClass("MorvTravelLamp", typeof(BlockTravelLamp));
            api.RegisterBlockEntityClass("MorvTravelShell", typeof(BlockEntityTravelShell));
            api.RegisterBlockEntityClass("MorvTravelStove", typeof(BlockEntityTravelStove));
            api.RegisterBlockClass("ModernVehiclesEarthSlab", typeof(BlockEarthSlab));
            api.RegisterBlockClass("ModernVehiclesSoilSlab", typeof(BlockSoilEarthSlab));
            api.RegisterMountable(DirtBikeSeat.MountableClassName, DirtBikeSeat.ResolveMountable);
            api.RegisterMountable(SleeperBunk.MountableClassName, SleeperBunk.Resolve);
            SleeperPatches.Apply(api);

            // same types in the same order on both sides
            api.Network.RegisterChannel(ChannelName)
                .RegisterMessageType<DirtBikeConfig>()
                .RegisterMessageType<ObstacleBreakMsg>()
                .RegisterMessageType<DismountRequestMsg>()
                .RegisterMessageType<LightModeMsg>()
                .RegisterMessageType<HitchMsg>()
                .RegisterMessageType<MountRefusedMsg>()
                .RegisterMessageType<DozerWorkMsg>()
                .RegisterMessageType<TreeFallMsg>()
                .RegisterMessageType<ImplementMsg>();
        }

        /// <summary>Server: tells the rider's client about the blocks its bike just broke (it plays the sound / debris itself).</summary>
        public void SendBreaks(IServerPlayer rider, ObstacleBreakMsg msg)
        {
            if (rider == null || serverChannel == null || rider.ConnectionState != EnumClientState.Playing) return;
            serverChannel.SendPacket(msg, rider);
        }

        /// <summary>Server: the driver's seat of a vehicle in a claim was refused (DirtBikeSeat): the client, which has mounted
        /// already, gets off again and says why.</summary>
        public void SendMountRefused(IServerPlayer player, long vehicleId)
        {
            if (player == null || serverChannel == null || player.ConnectionState != EnumClientState.Playing) return;
            serverChannel.SendPacket(new MountRefusedMsg { VehicleId = vehicleId }, player);
        }

        void OnMountRefused(MountRefusedMsg msg)
        {
            EntityPlayer self = capi?.World?.Player?.Entity;
            if (self?.MountedOn?.Entity?.EntityId == msg.VehicleId) self.TryUnmount();
            capi?.TriggerIngameError(this, "noaccess", Lang.Get("modernvehicles:drive-claimed"));
        }

        /// <summary>Rider client: the bike is under water, ask the server to unmount everyone.</summary>
        public void SendDismountRequest(long bikeId)
        {
            var ch = capi?.Network.GetChannel(ChannelName);
            if (ch != null && ch.Connected) ch.SendPacket(new DismountRequestMsg { BikeId = bikeId });
        }

        /// <summary>Driver's client: the light switch (VehicleLights) was turned.</summary>
        public void SendLightMode(long bikeId, int mode)
        {
            var ch = capi?.Network.GetChannel(ChannelName);
            if (ch != null && ch.Connected) ch.SendPacket(new LightModeMsg { BikeId = bikeId, Mode = mode });
        }

        /// <summary>Driver's client: the hitch key. False when there is no vehicle to hitch to, so that the key is free for others.</summary>
        bool SendHitch()
        {
            IMountableSeat seat = capi?.World?.Player?.Entity?.MountedOn;
            var ch = capi?.Network.GetChannel(ChannelName);
            if (seat == null || !seat.CanControl || seat.Entity is not EntityDirtBike v || ch == null || !ch.Connected) return false;
            ch.SendPacket(new HitchMsg { VehicleId = v.EntityId });
            return true;
        }

        /// <summary>Driver's client: what the bulldozer's blade did.</summary>
        public void SendDozerWork(DozerWorkMsg msg)
        {
            var ch = capi?.Network.GetChannel(ChannelName);
            if (ch != null && ch.Connected) ch.SendPacket(msg);
        }

        /// <summary>Driver's client: the tractor lowers or raises what it pulls.</summary>
        public void SendImplement(ImplementMsg msg)
        {
            var ch = capi?.Network.GetChannel(ChannelName);
            if (ch != null && ch.Connected) ch.SendPacket(msg);
        }

        TractorClient DrivenTractor()
        {
            IMountableSeat seat = capi?.World?.Player?.Entity?.MountedOn;
            return seat != null && seat.CanControl && seat.Entity is EntityDirtBike v ? v.TractorWork : null;
        }

        /// <summary>Server: how a bulldozer's blade and heap look now, for somebody near it.</summary>
        public void SendDozerView(IServerPlayer player, DozerWorkMsg msg)
        {
            if (player != null && serverChannel != null && player.ConnectionState == EnumClientState.Playing) serverChannel.SendPacket(msg, player);
        }

        /// <summary>Server: a tree goes over near this player.</summary>
        public void SendTreeFall(IServerPlayer player, TreeFallMsg msg)
        {
            if (player != null && serverChannel != null && player.ConnectionState == EnumClientState.Playing) serverChannel.SendPacket(msg, player);
        }

        /// <summary>Draws the trees that bulldozers have pushed over (client).</summary>
        DozerTreeRenderer fallingTrees;

        /// <summary>Draws the loose dirt of all bulldozers (client).</summary>
        public DozerHeapRenderer Heaps { get; private set; }

        DozerClient DrivenDozer()
        {
            IMountableSeat seat = capi?.World?.Player?.Entity?.MountedOn;
            return seat != null && seat.CanControl && seat.Entity is EntityDirtBike v ? v.DozerWork : null;
        }

        void OnDismountRequest(IServerPlayer from, DismountRequestMsg msg)
        {
            // only the DRIVER of that bike can ask for it, only while the bike really is in deep water (checked on the
            // server from the fluid column, not taken from the client), and not more than about once a second
            if (TryAcceptDismount(from?.Entity, from?.PlayerUID, from?.PlayerName, msg.BikeId)) sapiRef.World.GetEntityById(msg.BikeId).GetBehavior<EntityBehaviorDirtBikePhysics>().UnmountAll();
        }

        bool TryAcceptDismount(EntityAgent sender, string uid, string name, long bikeId)
        {
            var bike = sapiRef?.World.GetEntityById(bikeId) as EntityDirtBike;
            var phys = bike?.GetBehavior<EntityBehaviorDirtBikePhysics>();
            var seat = sender?.MountedOn;
            if (phys == null || seat == null || seat.Entity != bike || !seat.CanControl) return false;
            long now = Environment.TickCount64;
            if (dismountLast.TryGetValue(uid ?? "", out long last) && now - last < 1000) return false;
            dismountLast[uid ?? ""] = now;
            if (!bike.ProbeDeepWaterForRequest())
            {
                sapiRef.Logger.Debug("[modernvehicles] Ignored a dismount request from {0}: the bike is not in deep water.", name);
                return false;
            }
            return true;
        }

        public override void StartServerSide(ICoreServerAPI api)
        {
            _ = new StarterVehicle(api);
            DirtBikeConfig cfg;
            bool writable = true;
            try
            {
                cfg = api.LoadModConfig<DirtBikeConfig>(ConfigFile);
                if (cfg == null) cfg = new DirtBikeConfig { ConfigVersion = DirtBikeConfig.CurrentVersion };
                else if (cfg.Migrate()) api.Logger.Notification("[modernvehicles] Upgraded ModConfig/{0} to config version {1} (changed values were kept).", ConfigFile, DirtBikeConfig.CurrentVersion);
            }
            catch (Exception e)
            {
                // a typo must not cost the admin the tuned file: keep it (and a copy), run on defaults, never write over it
                writable = false;
                string path = Path.Combine(GamePaths.ModConfig, ConfigFile);
                string note;
                try { File.Copy(path, path + ".bak", true); note = "a copy was saved as " + ConfigFile + ".bak"; }
                catch (Exception e2) { note = "the backup copy failed (" + e2.Message + ")"; }
                api.Logger.Error("[modernvehicles] ModConfig/{0} is malformed ({1}). Running on DEFAULT values; the file is left untouched ({2}). Fix the file and restart.", ConfigFile, e.Message, note);
                cfg = new DirtBikeConfig { ConfigVersion = DirtBikeConfig.CurrentVersion };
            }
            Config = cfg;
            // Writes the file on first run and adds any new fields after an update
            if (writable)
            {
                try { api.StoreModConfig(Config, ConfigFile); }
                catch (Exception e) { api.Logger.Warning("[modernvehicles] Could not write ModConfig/{0}: {1}", ConfigFile, e.Message); }
            }

            sapiRef = api;
            serverChannel = api.Network.GetChannel(ChannelName);
            serverChannel.SetMessageHandler<DismountRequestMsg>(OnDismountRequest);
            serverChannel.SetMessageHandler<LightModeMsg>((from, msg) => VehicleLights.ApplyOnServer(api.World, from?.Entity, msg));
            serverChannel.SetMessageHandler<ImplementMsg>((from, msg) => FieldWorker.OnServer(api, from, msg));
            serverChannel.SetMessageHandler<HitchMsg>((from, msg) => TowHitch.OnServer(api, from, msg));
            serverChannel.SetMessageHandler<DozerWorkMsg>((from, msg) => { if (from?.Entity != null && msg != null) (api.World.GetEntityById(msg.VehicleId) as EntityDirtBike)?.DozerDuty?.OnWork(from, msg); });
            api.Event.PlayerJoin += player => serverChannel.SendPacket(Config, player);
            // the dirt before the blade becomes ground before the world is saved for the last time
            api.Event.PlayerDisconnect += player => { if (player?.Entity?.MountedOn?.Entity is EntityDirtBike v) v.DozerDuty?.DriverLeaves(player); };
            // whoever left the game in a sleeper trailer wakes up on coming back
            api.Event.PlayerNowPlaying += player => { if (player.Entity?.MountedOn is SleeperBunk) player.Entity.TryUnmount(); };
            string oldMod = OldModInstalled(api);
            if (oldMod != null)
                api.Event.PlayerNowPlaying += player => player.SendMessage(GlobalConstants.GeneralChatGroup, Lang.GetL(player.LanguageCode, "modernvehicles:old-mod-installed", oldMod), EnumChatType.Notification);
        }

        ICoreClientAPI capi;
        HudBikeSpeed speedometer;
        BikeRenderClock.EnterMarker enterMarker;
        BikeRenderClock.ExitMarker exitMarker;
        BikeRenderClock.FrameEndMarker frameEndMarker;
        BikeChaseCamera chaseCamera;
        OcclusionCutaway cutaway;
        /// <summary>Headlights and brake lamps of all vehicles (client).</summary>
        public VehicleLights Lights { get; private set; }

        public override void StartClientSide(ICoreClientAPI api)
        {
            capi = api;
            api.RegisterEntityRendererClass("DirtBikeRenderer", typeof(DirtBikeRenderer));
            api.RegisterEntityRendererClass("TrailerRenderer", typeof(TrailerRenderer));
            TravelMeshes.Hook(api);
            LoadClientConfig(api);
            api.Network.GetChannel(ChannelName).SetMessageHandler<DirtBikeConfig>(OnServerConfig);
            api.Network.GetChannel(ChannelName).SetMessageHandler<ObstacleBreakMsg>(OnObstacleBreaks);
            api.Network.GetChannel(ChannelName).SetMessageHandler<MountRefusedMsg>(OnMountRefused);

            api.Network.GetChannel(ChannelName).SetMessageHandler<DozerWorkMsg>(msg => (capi.World.GetEntityById(msg.VehicleId) as EntityDirtBike)?.DozerWork?.OnRemote(msg));
            Heaps = new DozerHeapRenderer(api);
            foreach (EnumRenderStage stage in DozerHeapRenderer.Stages) api.Event.RegisterRenderer(Heaps, stage, "modernvehicles-heaps");
            fallingTrees = new DozerTreeRenderer(api);
            foreach (EnumRenderStage stage in DozerTreeRenderer.Stages) api.Event.RegisterRenderer(fallingTrees, stage, "modernvehicles-trees");
            api.Network.GetChannel(ChannelName).SetMessageHandler<TreeFallMsg>(msg => fallingTrees?.Add(msg));

            // Markers around the engine's player physics tick loop (Before stage, RenderOrder 1.0), see BikeRenderClock
            BikeRenderClock.ResetState();
            enterMarker = new BikeRenderClock.EnterMarker(api);
            exitMarker = new BikeRenderClock.ExitMarker();
            frameEndMarker = new BikeRenderClock.FrameEndMarker();
            api.Event.RegisterRenderer(enterMarker, EnumRenderStage.Before, "dirtbike-physwindow-enter");
            api.Event.RegisterRenderer(exitMarker, EnumRenderStage.Before, "dirtbike-physwindow-exit");
            api.Event.RegisterRenderer(frameEndMarker, EnumRenderStage.Done, "dirtbike-frameend");

            // Riding camera: Before stage, order -1.0 (ahead of the vanilla camera at 0.0), see BikeChaseCamera
            CameraWallPatch.Apply(api);
            chaseCamera = new BikeChaseCamera(api, this);
            api.Event.RegisterRenderer(chaseCamera, EnumRenderStage.Before, "dirtbike-chasecam");
            // See-through riding camera: chunk-shader cut-away (hooks the shader load; the world-join shader reload
            // runs right after StartClientSide), uniforms from a Before-stage renderer at 0.1, see OcclusionCutaway
            OcclusionCutaway.Apply(api);
            cutaway = new OcclusionCutaway(api, this);
            api.Event.RegisterRenderer(cutaway, EnumRenderStage.Before, "dirtbike-cutaway");
            // Headlights: after the camera (0.0), before the game collects the dynamic lights (0.1), see VehicleLights
            Lights = new VehicleLights(api, this);
            api.Event.RegisterRenderer(Lights, EnumRenderStage.Before, "dirtbike-lights");
            api.Input.RegisterHotKey(VehicleLights.HotkeyCode, Lang.Get("modernvehicles:hotkey-lights"), GlKeys.L, HotkeyType.CharacterControls);
            api.Input.SetHotKeyHandler(VehicleLights.HotkeyCode, _ => Lights?.CycleMode() ?? false);
            api.Input.RegisterHotKey(TowHitch.HotkeyCode, Lang.Get("modernvehicles:hotkey-hitch"), GlKeys.U, HotkeyType.CharacterControls);
            api.Input.SetHotKeyHandler(TowHitch.HotkeyCode, _ => SendHitch());
            api.Input.RegisterHotKey("modernvehicles-gradehold", Lang.Get("modernvehicles:hotkey-gradehold"), GlKeys.R, HotkeyType.CharacterControls);
            api.Input.SetHotKeyHandler("modernvehicles-gradehold", _ =>
            {
                if (DrivenTractor() is TractorClient t) { t.ToggleRows(); return true; }
                DozerClient d = DrivenDozer(); d?.ToggleHold(); return d != null;
            });
            api.Input.RegisterHotKey("modernvehicles-ripper", Lang.Get("modernvehicles:hotkey-ripper"), GlKeys.N, HotkeyType.CharacterControls);
            api.Input.SetHotKeyHandler("modernvehicles-ripper", _ => { DozerClient d = DrivenDozer(); d?.ToggleRipper(); return d != null; });
            api.Event.LeaveWorld += OnLeaveWorld;

            api.Event.RegisterGameTickListener(UpdateSpeedometer, 50);
            api.Event.RegisterGameTickListener(UpdateHitchHint, 150);
        }

        // ---- client-local presentation settings (ModConfig/modernvehicles-client.json)
        DirtBikeClientConfig clientCfg;

        void LoadClientConfig(ICoreClientAPI api)
        {
            try
            {
                clientCfg = api.LoadModConfig<DirtBikeClientConfig>(DirtBikeClientConfig.FileName);
            }
            catch (Exception e)
            {
                // leave a malformed file alone; this session just uses the server's values
                api.Logger.Error("[modernvehicles] ModConfig/{0} is malformed ({1}); using the server's presentation values this session. The file was not changed.", DirtBikeClientConfig.FileName, e.Message);
                clientCfg = null;
                clientCfgBroken = true;
                return;
            }
            if (clientCfg != null)
            {
                if (clientCfg.Migrate()) StoreClientConfig(api);
                return;
            }
            // First run. Single player: carry over the keys tuned in dirtbike.json. Otherwise the server's values
            // seed the file when they arrive (OnServerConfig).
            try
            {
                var legacy = api.LoadModConfig<DirtBikeConfig>(ConfigFile);
                if (legacy != null)
                {
                    legacy.Migrate();
                    clientCfg = DirtBikeClientConfig.From(legacy);
                    StoreClientConfig(api);
                }
            }
            catch (Exception e) { api.Logger.Debug("[modernvehicles] No usable {0} to seed {1} from: {2}", ConfigFile, DirtBikeClientConfig.FileName, e.Message); }
        }

        bool clientCfgBroken;

        void StoreClientConfig(ICoreClientAPI api)
        {
            try { api.StoreModConfig(clientCfg, DirtBikeClientConfig.FileName); }
            catch (Exception e) { api.Logger.Warning("[modernvehicles] Could not write ModConfig/{0}: {1}", DirtBikeClientConfig.FileName, e.Message); }
        }

        void OnServerConfig(DirtBikeConfig server)
        {
            if (server == null) return;
            if (clientCfg == null && !clientCfgBroken)
            {
                clientCfg = DirtBikeClientConfig.From(server); // first run: start from what the server hands out
                StoreClientConfig(capi);
            }
            clientCfg?.ApplyTo(server);
            Config = server;
        }

        void OnObstacleBreaks(ObstacleBreakMsg msg)
        {
            // only the rider's client receives these; the bike may have despawned meanwhile
            (capi?.World.GetEntityById(msg.BikeId) as EntityDirtBike)?.Effects?.OnBreaks(msg);
        }

        void UpdateSpeedometer(float dt)
        {
            IMountableSeat seat = capi.World?.Player?.Entity?.MountedOn;
            bool riding = Config.ShowSpeedometer && seat != null && seat.CanControl && seat.Entity is EntityDirtBike;
            if (riding)
            {
                var phys = ((EntityDirtBike)seat.Entity).Physics;
                if (phys == null) return;
                speedometer ??= new HudBikeSpeed(capi);
                if (!speedometer.IsOpened()) speedometer.TryOpen();
                speedometer.SetSpeed(phys.Speed, phys.Boosting);
                VehicleFuel fuel = ((EntityDirtBike)seat.Entity).Fuel;
                bool counts = fuel != null && fuel.Active && capi.World.Player.WorldData.CurrentGameMode != EnumGameMode.Creative;
                speedometer.SetFuel(counts ? fuel.Share : -1, counts && fuel.Dry, ((EntityDirtBike)seat.Entity).Profile.Fuel.Battery, seat.Entity.EntityId);
            }
            else if (speedometer != null && speedometer.IsOpened())
            {
                speedometer.TryClose();
            }
        }

        HudHitchHint hitchHint;
        long hintHitched, hintUntil;

        void UpdateHitchHint(float dt)
        {
            IMountableSeat seat = capi.World?.Player?.Entity?.MountedOn;
            string text = seat != null && seat.CanControl && seat.Entity is EntityDirtBike v ? TowHitch.Hint(capi, v, ref hintHitched, ref hintUntil) : null;
            if (seat?.Entity is EntityDirtBike d && seat.CanControl && d.Physics?.EasingOff == true) text = Lang.Get("modernvehicles:hud-roadend");
            text = text ?? DrivenDozer()?.HudText() ?? DrivenTractor()?.HudText();
            if (text == null && hitchHint == null) return;
            (hitchHint ??= new HudHitchHint(capi)).Show(text);
        }

        void OnLeaveWorld()
        {
            // gives back the camera mode, FOV and zoom before the world goes away
            chaseCamera?.Shutdown();
            cutaway?.Shutdown();
            Lights?.Shutdown();
        }

        public override void Dispose()
        {
            if (capi != null)
            {
                if (chaseCamera != null)
                {
                    capi.Event.UnregisterRenderer(chaseCamera, EnumRenderStage.Before);
                    chaseCamera.Dispose();
                    chaseCamera = null;
                }
                CameraWallPatch.Remove();
                if (cutaway != null)
                {
                    capi.Event.UnregisterRenderer(cutaway, EnumRenderStage.Before);
                    cutaway.Dispose();
                    cutaway = null;
                }
                OcclusionCutaway.Remove();
                if (Lights != null)
                {
                    capi.Event.UnregisterRenderer(Lights, EnumRenderStage.Before);
                    Lights.Dispose();
                    Lights = null;
                }
                capi.Event.LeaveWorld -= OnLeaveWorld;
                if (enterMarker != null) capi.Event.UnregisterRenderer(enterMarker, EnumRenderStage.Before);
                if (exitMarker != null) capi.Event.UnregisterRenderer(exitMarker, EnumRenderStage.Before);
                if (frameEndMarker != null) capi.Event.UnregisterRenderer(frameEndMarker, EnumRenderStage.Done);
                enterMarker = null; exitMarker = null; frameEndMarker = null;
                BikeRenderClock.ResetState();
            }
            speedometer?.Dispose();
            speedometer = null;
            if (capi != null && Heaps != null)
            {
                foreach (EnumRenderStage stage in DozerHeapRenderer.Stages) capi.Event.UnregisterRenderer(Heaps, stage);
                Heaps.Dispose();
                Heaps = null;
            }
            if (capi != null && fallingTrees != null)
            {
                foreach (EnumRenderStage stage in DozerTreeRenderer.Stages) capi.Event.UnregisterRenderer(fallingTrees, stage);
                fallingTrees.Dispose();
                fallingTrees = null;
            }
            EarthBlocks.Reset(capi != null ? EnumAppSide.Client : EnumAppSide.Server);
            hitchHint?.Dispose();
            hitchHint = null;
            SurfaceMaterials.Reset();
            ObstacleClassifier.Reset();
            VehicleProfile.ClearCache();   // the next world (or server) may patch attributes.vehicle differently
            SleeperPatches.Remove(capi != null ? EnumAppSide.Client : EnumAppSide.Server);
            sapiRef = null;
            base.Dispose();
        }
    }
}
