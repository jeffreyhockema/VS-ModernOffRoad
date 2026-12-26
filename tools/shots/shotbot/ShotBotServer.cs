using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using HarmonyLib;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.GameContent;

namespace ShotBot;

/// <summary>
/// Server half of the VS Cycle ShotBot fork: staging commands for screenshots, as the chat command /shot.
///   /shot place code dx dy|g dz yaw     spawns an entity at the player's block + (dx, dy, dz); dy "g" = on the ground there.
///                                       yaw in degrees, the game's convention (0 faces +Z south, 90 faces +X east)
///   /shot rider radius [skin] [hair] [haircolor] [outfit]   puts a seraph bot on every vehicle within radius whose
///                                       driver seat is empty (outfit: rider, red, blue, green, hunter, merchant, none)
///   /shot drive radius ms keys          drives the vehicles within radius server-side for ms (0 = until /shot stop);
///                                       keys: any of f b l r j s (forward back left right jump sprint)
///   /shot stop radius                   lets go of the controls
///   /shot yaw radius degrees            turns the vehicles within radius to a heading
///   /shot clear radius                  removes vehicles and bots within radius
///   /shot mow radius height             clears grass, flowers and loose stones around the player (not leaves, not crops)
///   /shot info radius                   lists the vehicles within radius
///   /shot fill code|air dx1 dy1 dz1 dx2 dy2 dz2   fills a box relative to the player's block (ramps, clearing)
///   /shot cover code radius             swaps the top solid block of every column within radius (snow over the land; trees, water stay)
///   /shot cargo radius code n           puts n of an item or block into the storage of every vehicle within radius (info lists it);
///                                       n 0 empties, a fifth word names the slot
///   /shot me [tired|temp|wet value]     the player's state (bed, tiredness, body temperature, wetness), and sets one of them
///   /shot field radius                  counts farmland, crops, tall grass and loose items within radius, with water and slow-release nutrients
///   /shot hitch radius                  hitches the loose trailers within radius to the vehicles in front of them
///   /shot wear radius DressType code|none   dresses every bot within radius (e.g. Face game:clothes-face-snow-goggles)
/// Bots may ride the vehicles because a Harmony patch lets DirtBikeSeat.CanMount accept a bot (screenshot rig only).
/// </summary>
public class ShotBotServerSystem : ModSystem
{
    ICoreServerAPI sapi;
    Harmony harmony;

    public override bool ShouldLoad(EnumAppSide side) => side == EnumAppSide.Server;

    public override void StartServerSide(ICoreServerAPI api)
    {
        sapi = api;
        harmony = new Harmony("shotbot.vscycle");
        Type seat = AppDomain.CurrentDomain.GetAssemblies()
            .Select(a => { try { return a.GetType("DirtBike.DirtBikeSeat"); } catch { return null; } })
            .FirstOrDefault(t => t != null);
        MethodInfo canMount = seat?.GetMethod("CanMount", BindingFlags.Public | BindingFlags.Instance);
        if (canMount != null)
        {
            harmony.Patch(canMount, prefix: new HarmonyMethod(typeof(ShotBotServerSystem).GetMethod(nameof(CanMountPrefix), BindingFlags.Static | BindingFlags.NonPublic)));
            api.Logger.Notification("[shotbot] bots may ride DirtBikeSeat");
        }
        else api.Logger.Warning("[shotbot] DirtBike.DirtBikeSeat not found: bots cannot ride");

        api.ChatCommands.Create("shot")
            .WithDescription("ShotBot staging commands (VS Cycle screenshots)")
            .RequiresPrivilege(Privilege.controlserver)
            .WithArgs(api.ChatCommands.Parsers.OptionalAll("args"))
            .HandleWith(Handle);
    }

    public override void Dispose() => harmony?.UnpatchAll("shotbot.vscycle");

    static bool CanMountPrefix(EntityAgent entityAgent, ref bool __result)
    {
        if (entityAgent is EntityPlayer) return true;
        __result = true;
        return false;
    }

    TextCommandResult Handle(TextCommandCallingArgs args)
    {
        string[] w = ((args[0] as string) ?? "").Split(' ', StringSplitOptions.RemoveEmptyEntries);
        Entity me = args.Caller.Entity;
        if (w.Length > 3 && w[0] == "dirt") return Dirt(w);
        if (w.Length == 0 || me == null) return TextCommandResult.Error("usage: /shot place|rider|drive|stop|yaw|clear|mow|info ...");
        try
        {
            switch (w[0])
            {
                case "place": return Place(me, w);
                case "rider": return Rider(me, w);
                case "drive": return Drive(me, w);
                case "stop": return Drive(me, new[] { "drive", Arg(w, 1, "30"), "0", "-" });
                case "yaw": return Yaw(me, w);
                case "clear": return Clear(me, w);
                case "mow": return Mow(me, w);
                case "info": return Info(me, w);
                case "wear": return Wear(me, w);
                case "fill": return Fill(me, w);
                case "cover": return Cover(me, w);
                case "cargo": return Cargo(me, w);
                case "hitch": return Hitch(me, w);
                case "me": return Me(me, w);
                case "fuel": return Fuel(me, w);
                case "field": return Field(me, w);
                case "flat": return Flat(me, w);
                case "box": return Box(me, w);
                case "set": return SetBlocks(me, w);
                case "room": return RoomAt(me, w);
                case "reinforce": return Reinforce(me, w);
                case "off": { bool was = (me as EntityAgent)?.TryUnmount() ?? false; return TextCommandResult.Success("off " + was); }
            }
        }
        catch (Exception e)
        {
            sapi.Logger.Error("[shotbot] /shot {0}: {1}", string.Join(" ", w), e);
            return TextCommandResult.Error("shot error: " + e.Message);
        }
        return TextCommandResult.Error("unknown /shot " + w[0]);
    }

    static string Arg(string[] w, int i, string def) => i < w.Length ? w[i] : def;
    static double D(string s) => double.Parse(s, CultureInfo.InvariantCulture);

    // ------------------------------------------------------------------ helpers

    static bool IsVehicle(Entity e) => Physics(e) != null;
    static bool IsTrailer(Entity e) => e.GetType().Name == "EntityTrailer";

    static object Physics(Entity e) => e.SidedProperties?.Behaviors?.FirstOrDefault(b => b.GetType().Name == "EntityBehaviorDirtBikePhysics");

    List<Entity> Around(Entity me, string[] w, int idx, System.Func<Entity, bool> pred)
    {
        float r = (float)D(Arg(w, idx, "30"));
        return sapi.World.GetEntitiesAround(me.Pos.XYZ, r, r, e => e != me && pred(e)).ToList();
    }

    double GroundY(double x, double startY, double z)
    {
        IBlockAccessor ba = sapi.World.BlockAccessor;
        var pos = new BlockPos((int)Math.Floor(x), (int)startY + 24, (int)Math.Floor(z), 0);
        for (int i = 0; i < 80; i++, pos.Y--)
        {
            Block b = ba.GetBlock(pos);
            Cuboidf[] boxes = b.GetCollisionBoxes(ba, pos);
            if (b.Id != 0 && boxes != null && boxes.Length > 0 && !b.IsLiquid())
            {
                return pos.Y + boxes.Max(c => c.Y2);
            }
        }
        return startY;
    }

    // ------------------------------------------------------------------ commands

    TextCommandResult Place(Entity me, string[] w)
    {
        if (w.Length < 6) return TextCommandResult.Error("usage: /shot place code dx dy|g dz yaw");
        EntityProperties type = sapi.World.GetEntityType(new AssetLocation(w[1]));
        if (type == null) return TextCommandResult.Error("unknown entity " + w[1]);
        double x = Math.Floor(me.Pos.X) + 0.5 + D(w[2]);
        double z = Math.Floor(me.Pos.Z) + 0.5 + D(w[4]);
        double y = w[3] == "g" ? GroundY(x, me.Pos.Y, z) : Math.Floor(me.Pos.Y) + D(w[3]);
        Entity e = sapi.World.ClassRegistry.CreateEntity(type);
        e.Pos.SetPos(x, y, z);
        e.Pos.Yaw = (float)(D(w[5]) * GameMath.DEG2RAD);
        e.PositionBeforeFalling.Set(x, y, z);
        sapi.World.SpawnEntity(e);
        return TextCommandResult.Success($"placed {w[1]} id {e.EntityId} at {x:0.0} {y:0.0} {z:0.0}");
    }

    static readonly Dictionary<string, string[]> Outfits = new()
    {
        ["rider"] = new[] { "UpperBody game:clothes-upperbody-woolen-shirt", "LowerBody game:clothes-lowerbody-commoner-trousers", "Foot game:clothes-foot-soldier-boots", "Hand game:clothes-hand-heavy-leather-gloves" },
        ["merchant"] = new[] { "UpperBodyOver game:clothes-upperbodyover-spice-merchants-coat", "UpperBody game:clothes-upperbody-woolen-shirt", "LowerBody game:clothes-lowerbody-commoner-trousers", "Foot game:clothes-foot-soldier-boots", "Hand game:clothes-hand-heavy-leather-gloves" },
        ["herder"] = new[] { "UpperBodyOver game:clothes-upperbodyover-emeraldreindeerherder", "LowerBody game:clothes-lowerbody-commoner-trousers", "Foot game:clothes-foot-soldier-boots", "Hand game:clothes-hand-heavy-leather-gloves" },
        ["hunter"] = new[] { "UpperBodyOver game:clothes-upperbodyover-hunter-coat", "UpperBody game:clothes-upperbody-woolen-shirt", "LowerBody game:clothes-lowerbody-commoner-trousers", "Foot game:clothes-foot-soldier-boots", "Hand game:clothes-hand-heavy-leather-gloves" },
        ["arctic"] = new[] { "UpperBodyOver game:clothes-upperbodyover-arctichunter", "LowerBody game:clothes-lowerbody-commoner-trousers", "Foot game:clothes-foot-soldier-boots", "Hand game:clothes-hand-heavy-leather-gloves" },
        ["none"] = new string[0],
    };

    TextCommandResult Rider(Entity me, string[] w)
    {
        string skin = Arg(w, 2, "skin11"), hair = Arg(w, 3, "short"), hairColor = Arg(w, 4, "liver"), outfit = Arg(w, 5, "rider");
        EntityProperties type = sapi.World.GetEntityType(new AssetLocation("game:playerbot"));
        if (type == null) return TextCommandResult.Error("no game:playerbot");
        int n = 0;
        var notes = new List<string>();
        foreach (Entity bike in Around(me, w, 1, IsVehicle))
        {
            IMountable m = bike.GetInterface<IMountable>();
            IMountableSeat seat = m?.Seats?.FirstOrDefault(s => s != null && s.CanControl);
            if (seat == null || seat.Passenger != null) continue;
            var bot = (EntityAgent)sapi.World.ClassRegistry.CreateEntity(type);
            bot.Pos.SetFrom(bike.Pos);
            bot.Pos.Y += 0.2;
            bot.PositionBeforeFalling.Set(bot.Pos.X, bot.Pos.Y, bot.Pos.Z);
            SetSkin(bot, skin, hair, hairColor);
            sapi.World.SpawnEntity(bot);
            Dress(bot, outfit, notes);
            SetSkin(bot, skin, hair, hairColor);
            bool ok = bot.TryMount(seat);
            if (!ok) notes.Add($"bot {bot.EntityId} could not mount {bike.Code}");
            else n++;
        }
        return TextCommandResult.Success($"riders {n}" + (notes.Count > 0 ? "; " + string.Join("; ", notes) : ""));
    }

    static void SetSkin(Entity bot, string skin, string hair, string hairColor)
    {
        ITreeAttribute cfg = bot.WatchedAttributes.GetOrAddTreeAttribute("skinConfig");
        ITreeAttribute parts = cfg.GetOrAddTreeAttribute("appliedParts");
        parts.SetString("baseskin", skin);
        if (hair != "-") parts.SetString("hairbase", hair);
        if (hairColor != "-") parts.SetString("haircolor", hairColor);
        parts.SetString("hairextra", "none");
        parts.SetString("mustache", "none");
        parts.SetString("beard", "none");
        parts.SetString("eyecolor", "midnight");
        bot.WatchedAttributes.MarkPathDirty("skinConfig");
    }

    void Dress(EntityAgent bot, string outfit, List<string> notes)
    {
        if (bot.RightHandItemSlot != null) { bot.RightHandItemSlot.Itemstack = null; bot.RightHandItemSlot.MarkDirty(); }
        if (bot.LeftHandItemSlot != null) { bot.LeftHandItemSlot.Itemstack = null; bot.LeftHandItemSlot.MarkDirty(); }
        // the seraph inventory behaviour (EntityBehaviorSeraphInventory, an EntityBehaviorContainer) holds the clothes
        IInventory gear = GearOf(bot);
        if (gear == null) { notes.Add("no gear inventory"); return; }
        for (int i = 0; i < gear.Count; i++) { if (gear[i].Itemstack != null) { gear[i].Itemstack = null; gear[i].MarkDirty(); } }
        // outfit: a named outfit, then any extra DressType=code pieces, joined by '+' (rider+Face=game:clothes-face-snow-goggles)
        string[] parts = outfit.Split('+');
        if (!Outfits.TryGetValue(parts[0], out string[] named)) { notes.Add("unknown outfit " + parts[0]); named = new string[0]; }
        foreach (string it in named.Concat(parts.Skip(1).Select(x => x.Replace('=', ' '))))
        {
            string[] kv = it.Split(' ');
            if (!Enum.TryParse(kv[0], true, out EnumCharacterDressType dt) || (int)dt >= gear.Count) continue;
            Item item = sapi.World.GetItem(new AssetLocation(kv[1]));
            if (item == null) { notes.Add("no item " + kv[1]); continue; }
            gear[(int)dt].Itemstack = new ItemStack(item);
            gear.MarkSlotDirty((int)dt);
        }
    }

    readonly Dictionary<long, long> stopTimers = new();

    TextCommandResult Drive(Entity me, string[] w)
    {
        if (w.Length < 4) return TextCommandResult.Error("usage: /shot drive radius ms keys");
        int ms = (int)D(w[2]);
        string keys = w[3];
        int n = 0;
        foreach (Entity bike in Around(me, w, 1, IsVehicle))
        {
            object phys = Physics(bike);
            FieldInfo fi = phys?.GetType().GetField("ScriptedInput");
            if (fi == null) continue;
            SetInput(phys, fi, keys);
            if (stopTimers.TryGetValue(bike.EntityId, out long old)) { sapi.Event.UnregisterCallback(old); stopTimers.Remove(bike.EntityId); }
            if (ms > 0 && keys != "-")
            {
                long id = bike.EntityId;
                stopTimers[id] = sapi.Event.RegisterCallback(_ => { SetInput(phys, fi, "-"); stopTimers.Remove(id); }, ms);
            }
            n++;
        }
        return TextCommandResult.Success($"driving {n} ({keys}, {ms} ms)");
    }

    static void SetInput(object phys, FieldInfo fi, string keys)
    {
        if (keys == "-") { fi.SetValue(phys, null); return; }
        Type t = Nullable.GetUnderlyingType(fi.FieldType) ?? fi.FieldType;
        object input = Activator.CreateInstance(t);
        void Set(string name, bool v) => t.GetField(name)?.SetValue(input, v);
        Set("Forward", keys.Contains('f'));
        Set("Backward", keys.Contains('b'));
        Set("Left", keys.Contains('l'));
        Set("Right", keys.Contains('r'));
        Set("Jump", keys.Contains('j'));
        Set("Sprint", keys.Contains('s'));
        fi.SetValue(phys, input);
    }

    TextCommandResult Yaw(Entity me, string[] w)
    {
        if (w.Length < 3) return TextCommandResult.Error("usage: /shot yaw radius degrees");
        float yaw = (float)(D(w[2]) * GameMath.DEG2RAD);
        int n = 0;
        foreach (Entity bike in Around(me, w, 1, IsVehicle))
        {
            bike.Pos.Yaw = yaw;
            bike.Pos.X += 1e-4;  // seen as an outside move: the sim hands over from Pos, heading included
            n++;
        }
        return TextCommandResult.Success($"turned {n}");
    }

    TextCommandResult Clear(Entity me, string[] w)
    {
        var list = Around(me, w, 1, e => IsVehicle(e) || IsTrailer(e) || e.Code?.Path == "playerbot");
        foreach (Entity e in list)
        {
            if (e is EntityAgent ea && ea.MountedOn != null) ea.TryUnmount();
        }
        foreach (Entity e in list) e.Die(EnumDespawnReason.Removed);
        return TextCommandResult.Success($"removed {list.Count}");
    }

    /// <summary>field radius: what is on the fields around the player.</summary>
    TextCommandResult Field(Entity me, string[] w)
    {
        int r = (int)D(Arg(w, 1, "20"));
        BlockPos c = me.Pos.AsBlockPos;
        var n = new SortedDictionary<string, int>();
        void Add(string k, int d = 1) { n.TryGetValue(k, out int h); n[k] = h + d; }
        int fields = 0; double wet = 0, sn = 0, sp = 0, sk = 0;
        // field x0 z0 x1 z1: a box in world coordinates
        bool box = w.Length > 4;
        BlockPos lo = box ? new BlockPos((int)D(w[1]), c.Y - 6, (int)D(w[2]), c.dimension) : c.AddCopy(-r, -4, -r), hi = box ? new BlockPos((int)D(w[3]), c.Y + 6, (int)D(w[4]), c.dimension) : c.AddCopy(r, 4, r);
        if (box) r = 40;
        sapi.World.BlockAccessor.WalkBlocks(lo, hi, (b, x, y, z) =>
        {
            string p = b.Code?.Path ?? "";
            if (p.StartsWith("crop-") || p.StartsWith("tallgrass") || p.StartsWith("deadcrop") || p.StartsWith("loosestones") || p.StartsWith("flower") || box && (p.StartsWith("soil") || p.StartsWith("sapling") || p.StartsWith("snowlayer"))) Add(p);
            if (sapi.World.BlockAccessor.GetBlockEntity(new BlockPos(x, y, z, c.dimension)) is not Vintagestory.GameContent.BlockEntityFarmland f) return;
            fields++; wet += f.MoistureLevel;
            var t = new Vintagestory.API.Datastructures.TreeAttribute(); f.ToTreeAttributes(t);
            sn += t.GetFloat("slowN"); sp += t.GetFloat("slowP"); sk += t.GetFloat("slowK");
        });
        foreach (Entity e in sapi.World.GetEntitiesAround(me.Pos.XYZ, r, 6, e => e is EntityItem)) { var s = ((EntityItem)e).Itemstack; Add("item:" + s?.Collectible?.Code?.Path, s?.StackSize ?? 0); }
        return TextCommandResult.Success(string.Format(CultureInfo.InvariantCulture, "farmland {0} wet {1:0.00} slow {2:0}/{3:0}/{4:0} | ", fields, wet / Math.Max(1, fields), sn, sp, sk) + string.Join(", ", n.Select(k => k.Key + " " + k.Value)));
    }

    /// <summary>fuel litres [r]: sets the tank level (or pack charge) of the vehicles around.</summary>
    TextCommandResult Fuel(Entity me, string[] w)
    {
        var all = Around(me, w, 2, e => IsVehicle(e) && !IsTrailer(e));
        foreach (Entity e in all) if (Arg(w, 1, "?") != "?") e.WatchedAttributes.SetFloat("morvFuel", (float)D(w[1]));
        return TextCommandResult.Success(string.Join("; ", all.Select(e => e.Code + " " + e.WatchedAttributes.GetFloat("morvFuel", -1).ToString("0.00", CultureInfo.InvariantCulture) + " " + e.WatchedAttributes.GetString("morvPack", ""))));
    }

    /// <summary>box [put code n | list]: puts a stack into (or lists) every container block within 8 blocks.</summary>
    TextCommandResult Box(Entity me, string[] w)
    {
        BlockPos c = me.Pos.AsBlockPos;
        var lines = new List<string>();
        sapi.World.BlockAccessor.WalkBlocks(c.AddCopy(-8, -3, -8), c.AddCopy(8, 4, 8), (b, x, y, z) =>
        {
            if (b.EntityClass == null || sapi.World.BlockAccessor.GetBlockEntity(new BlockPos(x, y, z, c.dimension)) is not BlockEntityContainer be) return;
            if (Arg(w, 1, "list") == "put")
            {
                var loc = new AssetLocation(w[2]);
                CollectibleObject o = (CollectibleObject)sapi.World.GetItem(loc) ?? sapi.World.GetBlock(loc);
                foreach (ItemSlot s in be.Inventory) if (s.Empty && s is not ItemSlotOutput) { s.Itemstack = new ItemStack(o, (int)D(Arg(w, 3, "1"))); s.MarkDirty(); break; }
                be.MarkDirty(true);
            }
            lines.Add($"{b.Code.Path} @{x - c.X},{y - c.Y},{z - c.Z}: " + string.Join(",", be.Inventory.Where(s => !s.Empty).Select(s => s.StackSize + "x" + s.Itemstack.Collectible.Code.Path)));
        });
        return TextCommandResult.Success(string.Join("\n", lines));
    }

    /// <summary>room: what the game thinks of the room the player is in.</summary>
    TextCommandResult RoomAt(Entity me, string[] w)
    {
        Room r = sapi.ModLoader.GetModSystem<RoomRegistry>().GetRoomForPosition(me.Pos.AsBlockPos);
        return TextCommandResult.Success(r == null ? "no room" : $"exits {r.ExitCount} cooling {r.CoolingWallCount} noncooling {r.NonCoolingWallCount} skylight {r.SkylightCount}/{r.NonSkylightCount} size {r.Location.SizeX}x{r.Location.SizeY}x{r.Location.SizeZ}");
    }

    /// <summary>flat [r] [block]: a level place around the player, at the height of their feet, with nothing on it.</summary>
    TextCommandResult Flat(Entity me, string[] w)
    {
        int r = (int)D(Arg(w, 1, "14"));
        Block ground = sapi.World.GetBlock(new AssetLocation(Arg(w, 2, "game:soil-medium-normal")));
        IBulkBlockAccessor ba = sapi.World.GetBlockAccessorBulkUpdate(true, true);
        BlockPos c = me.Pos.AsBlockPos;
        var pos = new BlockPos(0, 0, 0, c.dimension);
        for (int x = -r; x <= r; x++) for (int z = -r; z <= r; z++) for (int y = -3; y <= 14; y++)
        {
            pos.Set(c.X + x, c.Y + y, c.Z + z);
            ba.SetBlock(0, pos, BlockLayersAccess.Fluid);
            ba.SetBlock(y < 0 ? ground.Id : 0, pos);
        }
        ba.Commit();
        return TextCommandResult.Success("flat " + r + " at " + c);
    }

    /// <summary>dirt x z r [y0 y1]: half blocks of ground (soil, sand, gravel, slabs) and all blocks by code around absolute x z; also from the server console,
    /// loading the land first. The answer goes to the server log ("[shotbot] dirt ...").</summary>
    TextCommandResult Dirt(string[] w)
    {
        int cx = (int)D(w[1]), cz = (int)D(w[2]), r = (int)D(w[3]), y0 = (int)D(Arg(w, 4, "100")), y1 = (int)D(Arg(w, 5, "130"));
        void Count()
        {
            var by = new SortedDictionary<string, int>(); int halves = 0; var pos = new BlockPos(0, 0, 0, 0);
            for (int x = cx - r; x <= cx + r; x++) for (int z = cz - r; z <= cz + r; z++) for (int y = y0; y <= y1; y++)
            {
                pos.Set(x, y, z);
                Block b = sapi.World.BlockAccessor.GetBlock(pos, BlockLayersAccess.Solid);
                if (b.Id == 0) continue;
                string c = b.Code.Path.Split('-')[0];
                by[c] = by.GetValueOrDefault(c) + 1;
                halves += c is "soil" or "sand" or "gravel" ? 2 : c is "soilslab" or "sandslab" or "gravelslab" ? 1 : 0;
            }
            foreach (Entity e in sapi.World.LoadedEntities.Values.Where(e => IsVehicle(e) || IsTrailer(e)))
                sapi.Logger.Notification("[shotbot] veh {0} tow {1} lowered {2} litres {3} fuel {4} cargo {5}", e.Code, e.WatchedAttributes.GetLong("dirtbikeTow", 0), e.WatchedAttributes.GetBool("morvLowered"),
                    e.WatchedAttributes.GetFloat("morvTank", -1), e.WatchedAttributes.GetFloat("morvFuel", -1), CargoText(e));
            sapi.Logger.Notification("[shotbot] dirt {0} half blocks; {1}", halves, string.Join(", ", by.Select(k => k.Key + " " + k.Value)));
        }
        sapi.WorldManager.LoadChunkColumnPriority((cx - r) / 32, (cz - r) / 32, (cx + r) / 32, (cz + r) / 32, new ChunkLoadOptions { OnLoaded = () => sapi.Event.RegisterCallback(_ => Count(), 300) });
        return TextCommandResult.Success("counting");
    }

    /// <summary>reinforce x y z x2 y2 z2: strengthens the blocks there (relative to the player) as plumb and square do, in the player's name.</summary>
    TextCommandResult Reinforce(Entity me, string[] w)
    {
        int[] v = w.Skip(1).Select(s => (int)D(s)).ToArray();
        BlockPos c = me.Pos.AsBlockPos; int n = 0;
        ModSystem sys = sapi.ModLoader.GetModSystem("Vintagestory.GameContent.ModSystemBlockReinforcement");
        MethodInfo mi = sys.GetType().GetMethods().First(m => m.Name == "StrengthenBlock");
        for (int x = v[0]; x <= v[3]; x++) for (int y = v[1]; y <= v[4]; y++) for (int z = v[2]; z <= v[5]; z++)
        {
            object[] a = mi.GetParameters().Select(p => p.ParameterType == typeof(BlockPos) ? c.AddCopy(x, y, z) : typeof(IPlayer).IsAssignableFrom(p.ParameterType) ? (me as EntityPlayer).Player : p.ParameterType == typeof(int) && !p.HasDefaultValue ? 100 : p.DefaultValue).ToArray();
            if (mi.Invoke(sys, a) is true) n++;
        }
        return TextCommandResult.Success("reinforced " + n);
    }

    /// <summary>set code x y z [x2 y2 z2]: blocks relative to the player's.</summary>
    TextCommandResult SetBlocks(Entity me, string[] w)
    {
        Block b = sapi.World.GetBlock(new AssetLocation(w[1]));
        if (b == null) return TextCommandResult.Error("no block " + w[1]);
        int[] v = w.Skip(2).Select(s => (int)D(s)).ToArray();
        if (v.Length == 3) v = v.Concat(v).ToArray();
        BlockPos c = me.Pos.AsBlockPos;
        for (int x = Math.Min(v[0], v[3]); x <= Math.Max(v[0], v[3]); x++) for (int y = v[1]; y <= v[4]; y++) for (int z = Math.Min(v[2], v[5]); z <= Math.Max(v[2], v[5]); z++)
            sapi.World.BlockAccessor.SetBlock(b.Id, c.AddCopy(x, y, z));
        return TextCommandResult.Success("set " + b.Code);
    }

    TextCommandResult Mow(Entity me, string[] w)
    {
        int r = (int)D(Arg(w, 1, "12")), h = (int)D(Arg(w, 2, "8"));
        IBlockAccessor ba = sapi.World.BlockAccessor;
        BlockPos c = me.Pos.AsBlockPos;
        var pos = new BlockPos(0, 0, 0, c.dimension);
        int n = 0;
        for (int dx = -r; dx <= r; dx++)
        for (int dz = -r; dz <= r; dz++)
        {
            if (dx * dx + dz * dz > r * r) continue;
            for (int dy = -h; dy <= h; dy++)
            {
                pos.Set(c.X + dx, c.Y + dy, c.Z + dz);
                Block b = ba.GetBlock(pos);
                if (b.Id == 0) continue;
                string p = b.Code?.Path ?? "";
                bool loose = p.StartsWith("loosestones") || p.StartsWith("looseboulders") || p.StartsWith("looseflints") || p.StartsWith("stick");
                if (!loose && (b.BlockMaterial != EnumBlockMaterial.Plant || b.Replaceable < 5000)) continue;
                if (p.StartsWith("crop") || p.StartsWith("sapling") || p.Contains("leaves")) continue;
                ba.SetBlock(0, pos);
                n++;
            }
        }
        return TextCommandResult.Success($"mowed {n}");
    }

    TextCommandResult Wear(Entity me, string[] w)
    {
        if (w.Length < 4) return TextCommandResult.Error("usage: /shot wear radius DressType code|none");
        var notes = new List<string>();
        int n = 0;
        foreach (Entity e in Around(me, w, 1, e => e.Code?.Path == "playerbot"))
        {
            IInventory gear = GearOf(e);
            if (gear == null || !Enum.TryParse(w[2], true, out EnumCharacterDressType dt) || (int)dt >= gear.Count) { notes.Add("no slot " + w[2]); continue; }
            Item item = w[3] == "none" ? null : sapi.World.GetItem(new AssetLocation(w[3]));
            if (w[3] != "none" && item == null) return TextCommandResult.Error("unknown item " + w[3]);
            gear[(int)dt].Itemstack = item == null ? null : new ItemStack(item);
            gear.MarkSlotDirty((int)dt);
            e.MarkShapeModified();
            n++;
        }
        return TextCommandResult.Success($"dressed {n}" + (notes.Count > 0 ? "; " + string.Join("; ", notes.Distinct()) : ""));
    }

    /// <summary>Swaps the top solid block of every column: a snowy land without waiting for the weather. Loose plants on it go.</summary>
    TextCommandResult Cover(Entity me, string[] w)
    {
        Block b = sapi.World.GetBlock(new AssetLocation(w[1]));
        if (b == null || b.Id == 0) return TextCommandResult.Error("unknown block " + w[1]);
        int r = (int)D(w[2]), n = 0;
        BlockPos c = me.Pos.AsBlockPos;
        IBulkBlockAccessor ba = sapi.World.GetBlockAccessorBulkUpdate(true, true);
        var pos = new BlockPos(0, 0, 0, c.dimension);
        for (int x = -r; x <= r; x++)
        for (int z = -r; z <= r; z++)
        {
            if (x * x + z * z > r * r) continue;
            pos.Set(c.X + x, 0, c.Z + z);
            int top = sapi.World.BlockAccessor.GetRainMapHeightAt(pos);
            for (int y = top + 1; y > top - 40 && y > 1; y--)
            {
                pos.Y = y;
                if (ba.GetBlock(pos, BlockLayersAccess.Fluid).Id != 0) break;
                Block at = ba.GetBlock(pos, BlockLayersAccess.Solid);
                if (at.Id == 0 || at.BlockMaterial is EnumBlockMaterial.Leaves or EnumBlockMaterial.Wood) continue;
                if (at.BlockMaterial is EnumBlockMaterial.Plant or EnumBlockMaterial.Snow || !at.SideSolid[BlockFacing.UP.Index]) { ba.SetBlock(0, pos); continue; }
                ba.SetBlock(b.Id, pos);
                n++;
                break;
            }
        }
        ba.Commit();
        return TextCommandResult.Success($"covered {n}");
    }

    TextCommandResult Fill(Entity me, string[] w)
    {
        if (w.Length < 8) return TextCommandResult.Error("usage: /shot fill code|air dx1 dy1 dz1 dx2 dy2 dz2");
        int id = 0;
        if (w[1] != "air")
        {
            Block b = sapi.World.GetBlock(new AssetLocation(w[1]));
            if (b == null || b.Id == 0) return TextCommandResult.Error("unknown block " + w[1]);
            id = b.Id;
        }
        int[] v = w.Skip(2).Take(6).Select(x => (int)D(x)).ToArray();
        BlockPos c = me.Pos.AsBlockPos;
        IBlockAccessor ba = sapi.World.BlockAccessor;
        var pos = new BlockPos(0, 0, 0, c.dimension);
        int n = 0;
        for (int x = Math.Min(v[0], v[3]); x <= Math.Max(v[0], v[3]); x++)
        for (int y = Math.Min(v[1], v[4]); y <= Math.Max(v[1], v[4]); y++)
        for (int z = Math.Min(v[2], v[5]); z <= Math.Max(v[2], v[5]); z++)
        {
            pos.Set(c.X + x, c.Y + y, c.Z + z);
            ba.SetBlock(id, pos);
            n++;
        }
        return TextCommandResult.Success($"filled {n}");
    }

    static IInventory CargoOf(Entity e)
    {
        object b = e.SidedProperties?.Behaviors?.FirstOrDefault(x => x.GetType().Name == "EntityBehaviorVehicleStorage");
        return b?.GetType().GetField("inv", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)?.GetValue(b) as IInventory;
    }

    TextCommandResult Me(Entity me, string[] w)
    {
        var tired = me.GetBehavior<EntityBehaviorTiredness>();
        var body = me.GetBehavior<EntityBehaviorBodyTemperature>();
        if (w.Length > 2)
        {
            float v = (float)D(w[2]);
            if (w[1] == "tired") tired.Tiredness = v;
            if (w[1] == "temp") body.CurBodyTemperature = v;
            if (w[1] == "wet") body.Wetness = v;
        }
        var on = (me as EntityAgent)?.MountedOn;
        return TextCommandResult.Success(FormattableString.Invariant($"on {on?.GetType().Name ?? "-"} {on?.SeatId} at {me.Pos.X:0.00} {me.Pos.Y:0.00} {me.Pos.Z:0.00} tired {tired?.Tiredness:0.00} asleep {tired?.IsSleeping} temp {body?.CurBodyTemperature:0.0} wet {body?.Wetness:0.00} hour {sapi.World.Calendar.TotalHours:0.0}"));
    }

    TextCommandResult Cargo(Entity me, string[] w)
    {
        if (w.Length < 4) return TextCommandResult.Error("usage: /shot cargo radius code n");
        var loc = new AssetLocation(w[2]);
        CollectibleObject c = (CollectibleObject)sapi.World.GetItem(loc) ?? sapi.World.GetBlock(loc);
        if (c == null) return TextCommandResult.Error("unknown item " + w[2]);
        int n = 0;
        foreach (Entity e in Around(me, w, 1, e => IsVehicle(e) || IsTrailer(e)))
        {
            IInventory inv = CargoOf(e);
            ItemSlot slot = w.Length > 4 ? inv?[(int)D(w[4])] : inv?.FirstOrDefault(s => s.Empty);
            if (slot == null) continue;
            slot.Itemstack = w[3] == "0" ? null : new ItemStack(c, (int)D(w[3]));
            slot.MarkDirty();
            n++;
        }
        return TextCommandResult.Success($"loaded {n}");
    }

    /// <summary>Hitches every loose trailer within radius to the nearest vehicle that takes it, as a right click on its drawbar would.</summary>
    TextCommandResult Hitch(Entity me, string[] w)
    {
        int n = 0;
        var notes = new List<string>();
        foreach (Entity e in Around(me, w, 1, IsTrailer))
        {
            if (e.WatchedAttributes.GetLong("dirtbikeTow", 0) != 0) continue;
            object[] a = { null };
            object tow = e.GetType().GetMethod("FindVehicle", BindingFlags.Instance | BindingFlags.NonPublic).Invoke(e, a);
            if (tow == null) { notes.Add(e.Code + ": " + a[0]); continue; }
            e.GetType().GetMethod("Hitch").Invoke(e, new[] { tow });
            n++;
        }
        return TextCommandResult.Success($"hitched {n}" + (notes.Count > 0 ? "; " + string.Join("; ", notes) : ""));
    }

    static string CargoText(Entity e)
    {
        IInventory inv = CargoOf(e);
        return inv == null ? "-" : inv.Count + " slots: " + string.Join(", ", inv.Where(s => !s.Empty).Select(s => s.StackSize + " " + s.Itemstack.Collectible?.Code));
    }

    static IInventory GearOf(Entity e) => e.SidedProperties?.Behaviors?
        .Select(b => b.GetType().GetProperty("Inventory", BindingFlags.Public | BindingFlags.Instance)?.GetValue(b) as IInventory)
        .FirstOrDefault(i => i != null);

    TextCommandResult Info(Entity me, string[] w)
    {
        var lines = Around(me, w, 1, e => IsVehicle(e) || IsTrailer(e)).Select(e =>
        {
            IMountableSeat seat = e.GetInterface<IMountable>()?.Seats?.FirstOrDefault(s => s != null && s.CanControl);
            return $"{e.Code} id {e.EntityId} at {e.Pos.X:0.0} {e.Pos.Y:0.0} {e.Pos.Z:0.0} yaw {e.Pos.Yaw * GameMath.RAD2DEG:0} rider {seat?.Passenger?.Code?.Path ?? "-"} cargo {CargoText(e)}" + (IsTrailer(e) ? $" tow {e.WatchedAttributes.GetLong("dirtbikeTow", 0)} pitch {e.Pos.Pitch * GameMath.RAD2DEG:0}" : "");
        });
        return TextCommandResult.Success(string.Join("\n", lines.DefaultIfEmpty("no vehicles")));
    }
}
