using System;
using System.Linq;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;

namespace ShotBot;

/// <summary>
/// Measures how much world there is ahead of a fast traveller. The shotbot line <c>flyline heading speed seconds</c> carries the player
/// in a straight line through the air; twice a second server and client write how many chunk columns in a row are loaded, received and
/// drawn in that direction (and the same 3 columns to either side, the worst of the seven) to vscycle-shots/probe_s.csv and probe_c.csv.
/// </summary>
public class ChunkProbe : ModSystem, IRenderer
{
    const BindingFlags Any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
    static readonly string Root = Path.Combine(Environment.GetEnvironmentVariable("LOCALAPPDATA") ?? ".", "vscycle-shots");
    public static ChunkProbe Client;
    ICoreClientAPI capi; ICoreServerAPI sapi;
    double vx, vz, left; Vec3d at;
    readonly Dictionary<string, Vec3d> last = new();
    public double RenderOrder => 0; public int RenderRange => 0;

    static void Write(string file, FormattableString s) { try { File.AppendAllText(Path.Combine(Root, file), s.ToString(CultureInfo.InvariantCulture) + "\n"); } catch { } }

    public override void StartClientSide(ICoreClientAPI api)
    {
        capi = api; Client = this;
        api.Event.RegisterRenderer(this, EnumRenderStage.Before, "chunkprobe");
        api.Event.RegisterGameTickListener(_ => Sample(), 500);
    }

    public void Fly(double heading, double speed, double secs, bool on)
    {
        Type t = Ahead(capi); t?.GetField("Everyone").SetValue(null, on); roadLeft = t?.GetProperty("RoadLeft");
        double a = heading * Math.PI / 180;
        at = capi.World.Player.Entity.Pos.XYZ; vx = Math.Sin(a) * speed; vz = -Math.Cos(a) * speed; left = secs;
    }

    int frames, lastRec; long since;
    public void OnRenderFrame(float dt, EnumRenderStage stage)
    {
        frames++;
        if (left <= 0) return;
        left -= dt;
        at.X += vx * dt; at.Z += vz * dt;
        var p = capi.World.Player.Entity.Pos;
        p.SetPos(at); p.Motion.Set(left > 0 ? vx / 60 : 0, 0, left > 0 ? vz / 60 : 0);
    }

    /// <summary>Columns in a row, straight ahead and at worst within 3 to either side, for which <paramref name="ok"/> holds.</summary>
    static (int mid, int worst) Ahead(Vec3d p, double dx, double dz, System.Func<int, int, bool> ok)
    {
        double l = Math.Sqrt(dx * dx + dz * dz); dx /= l; dz /= l;
        int mid = 0, worst = 99;
        for (int s = -3; s <= 3; s++)
        {
            int n = 0;
            while (n < 26 && ok((int)(p.X / 32 + dx * (n + 1) - dz * s), (int)(p.Z / 32 + dz * (n + 1) + dx * s))) n++;
            if (s == 0) mid = n;
            worst = Math.Min(worst, n);
        }
        return (mid, worst);
    }

    long Per(ref int n) => n * 1000L / Math.Max(1, Environment.TickCount64 - since);
    static int Stat(string f) => (int)Convert.ToInt64(HarmonyLib.AccessTools.TypeByName("Vintagestory.Client.RuntimeStats").GetField(f, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic).GetValue(null));
    static int Received() => Stat("chunksReceived");
    static int Unloaded() => Stat("chunksUnloaded");
    int Loaded() { object map = capi.World.GetType().GetField("WorldMap", Any).GetValue(capi.World); object c = map.GetType().GetField("chunks", Any).GetValue(map); return (int)c.GetType().GetProperty("Count").GetValue(c); }
    static Type Ahead(ICoreAPI api)
    {
        foreach (var m in api.ModLoader.Systems) if (m.GetType().Assembly.GetType("DirtBike.RoadAhead", false) is Type t) return t;
        return null;
    }

    FieldInfo drawn, uploading; PropertyInfo roadLeft;
    void Sample()
    {
        if (left <= 0) return;
        var p = capi.World.Player.Entity.Pos.XYZ;
        int h = capi.World.BlockAccessor.MapSizeY / 32;
        IWorldChunk C(int x, int y, int z) => capi.World.BlockAccessor.GetChunk(x, y, z);
        var got = Ahead(p, vx, vz, (x, z) => { for (int y = 0; y < h; y++) if (C(x, y, z) == null) return false; return true; });
        var seen = Ahead(p, vx, vz, (x, z) =>
        {
            for (int y = 0; y < h; y++)
            {
                var c = C(x, y, z); if (c == null) return false;
                drawn ??= c.GetType().GetField("quantityDrawn", Any);
                uploading ??= c.GetType().GetField("queuedForUpload", Any);
                int n = (int)drawn.GetValue(c);
                if (!c.Empty && (n == 0 || n == 1 && (bool)uploading.GetValue(c))) return false;
            }
            return true;
        });
        // the chunks at the height of the ground only: what the driver sees
        var surf = Ahead(p, vx, vz, (x, z) =>
        {
            var m = capi.World.BlockAccessor.GetMapChunk(x, z); if (m?.RainHeightMap == null) return false;
            var c = C(x, m.RainHeightMap[16 * 32 + 16] / 32, z); if (c == null) return false;
            int n = (int)drawn.GetValue(c);
            return c.Empty || n > 1 || n == 1 && !(bool)uploading.GetValue(c);
        });
        object game = capi.World; int Count(string f) { try { object q = game.GetType().GetField(f, Any).GetValue(game); return (int)q.GetType().GetProperty("Count").GetValue(q); } catch { return -1; } }
        Write("probe_c.csv", $"{DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()},{p.X:0},{p.Z:0},{got.mid},{got.worst},{seen.mid},{seen.worst},{Count("dirtyChunks")},{Count("dirtyChunksPriority")},{surf.mid},{surf.worst},{roadLeft?.GetValue(null) ?? 0},{Per(ref frames)},{Received()},{Unloaded()},{Loaded()}");
        frames = 0; since = Environment.TickCount64;
    }

    static int Sent(IServerPlayer p)
    {
        object c = p.GetType().GetField("client", Any).GetValue(p);
        return (int)c.GetType().GetField("CurrentChunkSentRadius", Any).GetValue(c);
    }

    public override void StartServerSide(ICoreServerAPI api)
    {
        sapi = api;
        Type t = Ahead(api);
        api.ChatCommands.Create("probeahead").WithDescription("ShotBot: treat everyone who is fast as a driver (on / off)").RequiresPrivilege(Privilege.chat).WithArgs(api.ChatCommands.Parsers.Bool("on"))
            .HandleWith(a => { t?.GetField("Everyone")?.SetValue(null, (bool)a[0]); return TextCommandResult.Success("everyone " + (t == null ? "no such class" : a[0])); });
        // stops the server sending chunks (what a server that cannot keep up looks like)
        int normal = -1;
        api.ChatCommands.Create("chunkstop").WithDescription("ShotBot: send no chunks (on / off)").RequiresPrivilege(Privilege.chat).WithArgs(api.ChatCommands.Parsers.Bool("on"))
            .HandleWith(a =>
            {
                var f = AppDomain.CurrentDomain.GetAssemblies().Select(q => q.GetType("Vintagestory.Server.MagicNum")).First(q => q != null).GetField("ChunksToSendPerTick");
                if (normal < 0) normal = (int)f.GetValue(null);
                f.SetValue(null, (bool)a[0] ? 0 : normal);
                return TextCommandResult.Success("chunks per tick " + f.GetValue(null));
            });
        api.Event.RegisterGameTickListener(_ =>
        {
            foreach (IServerPlayer pl in api.World.AllOnlinePlayers)
            {
                var p = pl.Entity?.Pos?.XYZ; if (p == null) continue;
                last.TryGetValue(pl.PlayerUID, out Vec3d q); last[pl.PlayerUID] = p;
                if (q == null) continue;
                double dx = p.X - q.X, dz = p.Z - q.Z, v = Math.Sqrt(dx * dx + dz * dz) * 2;
                if (v < 5 || v > 150) continue;
                var a = Ahead(p, dx, dz, (x, z) => api.WorldManager.GetChunk(x, 0, z) != null);
                int queue = -1;
                try
                {
                    object th = api.World.GetType().GetField("chunkThread", Any).GetValue(api.World);
                    object r = th.GetType().GetField("requestedChunkColumns", Any).GetValue(th);
                    queue = (int)r.GetType().GetProperty("Count", Any).GetValue(r);
                }
                catch { }
                Write("probe_s.csv", $"{DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()},{p.X:0},{p.Z:0},{v:0},{a.mid},{a.worst},{queue},{api.WorldManager.CurrentGeneratingChunkCount},{api.World.LoadedMapChunkIndices.Length},{Sent(pl)}");
            }
        }, 500);
    }
}
