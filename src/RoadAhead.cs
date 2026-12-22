using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using System.Reflection.Emit;
using System.Threading;
using HarmonyLib;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Common.Entities;
using Vintagestory.API.Datastructures;
using Vintagestory.API.MathTools;
using Vintagestory.API.Server;
using Vintagestory.API.Util;
using Vintagestory.Client.NoObf;
using Vintagestory.Server;

namespace DirtBike
{
    /// <summary>
    /// Keeps the land in front of a fast vehicle there. The game loads, sends and draws the world in rings around the player, oldest
    /// request first, whichever way he goes. At 40 blocks a second that ends in one of two ways (measured in a Real World map, view
    /// distance 768): over new land the server makes the sides first and the land ahead shrinks to 4 chunks and less; over land that
    /// exists everything arrives in time, but the client has 25,000 chunks waiting to be drawn and gets to those ahead after they
    /// have been passed. Both have the capacity for the way ahead, only not in that order. So for whoever drives fast:
    ///  - server, sending: first a strip in the direction of travel, then the rings, without what lies behind;
    ///  - server, generating and loading: the queue is sorted by what the driver reaches first;
    ///  - client, drawing: the same for the queue of chunks to be drawn.
    /// Nothing is loaded that the view distance does not cover anyway. When the driver slows down the normal order fills the rest.
    ///
    /// It also measures how far the drawn land reaches (<see cref="RoadLeft"/>): the vehicle eases off before its end (BikeSim.RoadCap).
    /// </summary>
    public class RoadAhead : ModSystem
    {
        /// <summary>Test hook: everyone who is fast counts as a driver.</summary>
        public static bool Everyone;

        /// <summary>Speeds (blocks/s) at which it begins and ends.</summary>
        const double On = 10, Off = 6;
        /// <summary>Half width of the strip, chunks.</summary>
        const double Strip = 4;

        public override double ExecuteOrder() => 0.9;

        /// <summary>What matters how soon to someone at 0,0 who goes towards (hx, hz): chunks to go, more off the strip, a lot more behind.</summary>
        static double Cost(double dx, double dz, double hx, double hz)
        {
            double along = dx * hx + dz * hz, side = Math.Abs(dx * hz - dz * hx), dist = Math.Sqrt(dx * dx + dz * dz);
            if (dist < 2.5) return 0;
            if (along < -1.5) return 100 + dist;
            return Math.Max(0, along) + 3 * Math.Max(0, side - Strip);
        }

        /// <summary>Watches one traveller: direction and speed, smoothed.</summary>
        sealed class Course
        {
            double x, z, vx, vz, slowFor; bool known;
            public double Hx, Hz = 1, Speed; public bool Fast;

            public void Step(double nx, double nz, double dt, bool driving)
            {
                double dx = nx - x, dz = nz - z; x = nx; z = nz;
                if (!known || dx * dx + dz * dz > 150 * dt * 150 * dt) { known = true; vx = vz = 0; return; }
                double k = 1 - Math.Exp(-dt / 0.35);
                vx += (dx / dt - vx) * k; vz += (dz / dt - vz) * k;
                Speed = Math.Sqrt(vx * vx + vz * vz);
                if (Speed > 3) { Hx = vx / Speed; Hz = vz / Speed; }
                slowFor = driving && Speed > Off ? 0 : slowFor + dt;
                if (driving && Speed > On) Fast = true;
                else if (slowFor > 1.5) Fast = false;
            }
        }

        static bool Drives(Entity e) => Everyone || e is EntityAgent a && a.MountedOn?.Entity is EntityDirtBike;

        bool Enabled => modSys?.Config?.LoadAhead ?? true;
        DirtBikeModSystem modSys;

        // ================================================================== server

        const string ServerId = "modernvehicles.roadahead";
        static RoadAhead server;
        static Harmony harmony;
        ICoreServerAPI sapi;
        long listener;

        sealed class Driver
        {
            public readonly Course Course = new Course();
            public ConnectedClient Client;
            public double RingHx, RingHz; public bool Was, Seen;
            // read by the chunk thread
            public volatile Way Way;
        }
        /// <summary>Where a driver is (chunks) and where he goes.</summary>
        sealed class Way { public double X, Z, Hx, Hz; }

        readonly Dictionary<string, Driver> drivers = new Dictionary<string, Driver>();
        readonly Dictionary<int, HashSet<Vec2i>> discs = new Dictionary<int, HashSet<Vec2i>>();
        volatile Way[] ways = Array.Empty<Way>();
        static readonly AccessTools.FieldRef<ServerPlayer, ConnectedClient> clientOf = AccessTools.FieldRefAccess<ServerPlayer, ConnectedClient>("client");

        public override void StartServerSide(ICoreServerAPI api)
        {
            sapi = api; server = this;
            modSys = api.ModLoader.GetModSystem<DirtBikeModSystem>();
            var h = new Harmony(ServerId);
            try
            {
                var send = AccessTools.Method(AccessTools.TypeByName("Vintagestory.Server.ServerSystemSendChunks"), "loadSendableChunksAtCurrentRadius") ?? throw new MissingMethodException("loadSendableChunksAtCurrentRadius");
                var make = AccessTools.Method(AccessTools.TypeByName("Vintagestory.Server.ServerSystemSupplyChunks"), "tryLoadOrGenerateChunkColumnsInQueue") ?? throw new MissingMethodException("tryLoadOrGenerateChunkColumnsInQueue");
                h.Patch(send, transpiler: new HarmonyMethod(typeof(RoadAhead), nameof(SendTranspiler)));
                h.Patch(make, prefix: new HarmonyMethod(typeof(RoadAhead), nameof(BeforeMaking)));
                harmony = h;
                listener = api.Event.RegisterGameTickListener(ServerTick, 100);
            }
            catch (Exception e)
            {
                try { h.UnpatchAll(ServerId); } catch { }
                api.Logger.Warning("[modernvehicles] The land ahead of fast vehicles is loaded in the game's normal order ({0}).", e.Message);
            }
        }

        void ServerTick(float dt)
        {
            foreach (Driver d in drivers.Values) d.Seen = false;
            var now = new List<Way>();
            foreach (IPlayer p in sapi.World.AllOnlinePlayers)
            {
                if (p is not ServerPlayer sp || p.Entity == null || clientOf(sp) is not ConnectedClient client) continue;
                if (!drivers.TryGetValue(p.PlayerUID, out Driver d)) drivers[p.PlayerUID] = d = new Driver();
                d.Seen = true; d.Client = client;
                EntityPos pos = p.Entity.Pos;
                Course c = d.Course;
                c.Step(pos.X, pos.Z, dt, Enabled && pos.Dimension == 0 && Drives(p.Entity));
                if (c.Fast)
                {
                    var w = new Way { X = pos.X / 32 - 0.5, Z = pos.Z / 32 - 0.5, Hx = c.Hx, Hz = c.Hz };
                    d.Way = w; now.Add(w);
                    // start over with the strip when he turns (the game itself starts over with every new chunk)
                    if (!d.Was || c.Hx * d.RingHx + c.Hz * d.RingHz < 0.97) { d.RingHx = c.Hx; d.RingHz = c.Hz; client.CurrentChunkSentRadius = 0; }
                }
                else if (d.Was) { d.Way = null; client.CurrentChunkSentRadius = 0; }     // now what was left out behind him
                d.Was = c.Fast;
            }
            List<string> gone = null;
            foreach (var kv in drivers) if (!kv.Value.Seen) (gone ??= new List<string>()).Add(kv.Key);
            if (gone != null) foreach (string k in gone) drivers.Remove(k);
            ways = now.ToArray();
        }

        /// <summary>loadSendableChunksAtCurrentRadius asks for the columns of one ring: it gets ours, and with them does everything as always.</summary>
        static IEnumerable<CodeInstruction> SendTranspiler(IEnumerable<CodeInstruction> code)
        {
            var ring = AccessTools.Method(typeof(ShapeUtil), nameof(ShapeUtil.GetOctagonPoints));
            int found = 0;
            foreach (CodeInstruction i in code)
            {
                if (!i.Calls(ring)) { yield return i; continue; }
                found++;
                var first = new CodeInstruction(OpCodes.Ldarg_1);
                first.MoveLabelsFrom(i);
                yield return first;
                yield return new CodeInstruction(OpCodes.Call, AccessTools.Method(typeof(RoadAhead), nameof(Ring)));
            }
            if (found != 1) throw new InvalidOperationException("expected one ring of chunks, found " + found);
        }

        static Vec2i[] Ring(int x, int z, int r, ConnectedClient client)
        {
            Vec2i[] ring = ShapeUtil.GetOctagonPoints(x, z, r);
            RoadAhead me = server;
            if (me == null || client?.Player == null || !me.drivers.TryGetValue(client.Player.PlayerUID, out Driver d) || d.Client != client) return ring;
            Way w = d.Way;
            return w == null ? ring : me.Columns(x, z, r, client, w, ring);
        }

        /// <summary>Radius 0: the strip ahead and the closest surroundings, nearest first, all at once (the game goes on to the next ring only when it is there).
        /// The other rings: what is not behind.</summary>
        Vec2i[] Columns(int x, int z, int r, ConnectedClient client, Way w, Vec2i[] ring)
        {
            var list = new List<(double, Vec2i)>();
            if (r == 0)
            {
                int view = Math.Min(sapi.Server.Config.MaxChunkRadius, (int)Math.Ceiling(client.WorldData.Viewdistance / 32f));
                // the outermost ring is left out: it is sent and taken away again with every chunk he crosses
                foreach (Vec2i p in Disc(Math.Max(2, view - 1)))
                {
                    double along = p.X * w.Hx + p.Y * w.Hz, side = Math.Abs(p.X * w.Hz - p.Y * w.Hx);
                    if (p.X * p.X + p.Y * p.Y <= 9 || along > 0 && side <= Strip + 0.5) list.Add((Cost(p.X, p.Y, w.Hx, w.Hz), new Vec2i(x + p.X, z + p.Y)));
                }
            }
            else
            {
                foreach (Vec2i p in ring)
                {
                    double dx = p.X - x, dz = p.Y - z;
                    if (dx * w.Hx + dz * w.Hz > -3) list.Add((Cost(dx, dz, w.Hx, w.Hz), p));
                }
            }
            list.Sort((a, b) => a.Item1.CompareTo(b.Item1));
            var result = new Vec2i[list.Count];
            for (int i = 0; i < result.Length; i++) result[i] = list[i].Item2;
            return result;
        }

        /// <summary>The columns the game itself sends within this many rings, relative.</summary>
        HashSet<Vec2i> Disc(int rings)
        {
            if (discs.TryGetValue(rings, out var set)) return set;
            set = new HashSet<Vec2i>();
            for (int i = 0; i <= rings; i++) foreach (Vec2i p in ShapeUtil.GetOctagonPoints(0, 0, i)) set.Add(p);
            return discs[rings] = set;
        }

        // ---- the queue of columns to load or generate (chunk thread)

        static long sortedAt;
        static FieldInfo threadField, queueField, elementsField, startField, endField;

        static void BeforeMaking(object __instance)
        {
            RoadAhead me = server;
            Way[] now = me?.ways;
            if (now == null || now.Length == 0 || Environment.TickCount64 - sortedAt < 200) return;
            sortedAt = Environment.TickCount64;
            try { SortQueue(__instance, now); }
            catch (Exception e)
            {
                me.ways = Array.Empty<Way>();
                sortedAt = long.MaxValue / 2;
                me.sapi.Logger.Warning("[modernvehicles] Could not sort the chunk queue: {0}", e);
            }
        }

        /// <summary>
        /// The game's queue is a ring buffer that every thread may add to at its end and only this thread takes from. So the waiting
        /// requests can change places: others at most see one twice or not at all in one pass over it. If a request is just being
        /// added (an empty place) it is left for the next time.
        /// </summary>
        static void SortQueue(object system, Way[] now)
        {
            threadField ??= AccessTools.Field(system.GetType(), "chunkthread");
            object thread = threadField.GetValue(system);
            queueField ??= AccessTools.Field(thread.GetType(), "requestedChunkColumns");
            object queue = queueField.GetValue(thread);
            elementsField ??= AccessTools.Field(queue.GetType(), "elements");
            startField ??= AccessTools.Field(queue.GetType(), "startBleedingEdge");
            endField ??= AccessTools.Field(queue.GetType(), "end");
            var slots = (ChunkColumnLoadRequest[])elementsField.GetValue(queue);
            uint start = (uint)startField.GetValue(queue), end = (uint)endField.GetValue(queue);
            int n = (int)(end - start);
            if (n < 8 || n > slots.Length) return;
            var items = new ChunkColumnLoadRequest[n];
            var keys = new double[n];
            for (int i = 0; i < n; i++)
            {
                ChunkColumnLoadRequest q = slots[(ushort)(start + i) % slots.Length];
                if (q == null) return;
                items[i] = q;
                double best = double.MaxValue;
                foreach (Way w in now) best = Math.Min(best, Cost(q.ChunkX - w.X, q.ChunkZ - w.Z, w.Hx, w.Hz));
                // ones that only wait for a neighbour to need them have nothing to do
                if (q.CurrentIncompletePass_AsInt >= (int)q.GenerateUntilPass) best += 1000;
                keys[i] = best + i * 1e-6;
            }
            Array.Sort(keys, items);
            for (int i = 0; i < n; i++) slots[(ushort)(start + i) % slots.Length] = items[i];
        }

        // ================================================================== client

        ICoreClientAPI capi;
        ClientMain game;
        readonly Course own = new Course();
        double sinceSort, sinceLook;
        int sorting;
        bool drove;
        static AccessTools.FieldRef<ClientMain, UniqueQueue<long>> dirty;
        static AccessTools.FieldRef<ClientMain, object> dirtyLock;
        static AccessTools.FieldRef<ClientChunk, int> drawn;
        static AccessTools.FieldRef<ClientChunk, bool> uploading;

        /// <summary>Client: blocks of drawn land ahead of the own vehicle, as far as it matters at its speed; infinite = enough.</summary>
        public static double RoadLeft { get; private set; } = double.PositiveInfinity;

        public override void StartClientSide(ICoreClientAPI api)
        {
            capi = api;
            modSys = api.ModLoader.GetModSystem<DirtBikeModSystem>();
            RoadLeft = double.PositiveInfinity;
            try
            {
                game = (ClientMain)api.World;
                dirty ??= AccessTools.FieldRefAccess<ClientMain, UniqueQueue<long>>("dirtyChunks");
                dirtyLock ??= AccessTools.FieldRefAccess<ClientMain, object>("dirtyChunksLock");
                drawn ??= AccessTools.FieldRefAccess<ClientChunk, int>("quantityDrawn");
                uploading ??= AccessTools.FieldRefAccess<ClientChunk, bool>("queuedForUpload");
                api.Event.RegisterGameTickListener(ClientTick, 50);
            }
            catch (Exception e) { api.Logger.Warning("[modernvehicles] The land ahead of fast vehicles is drawn in the game's normal order ({0}).", e.Message); }
        }

        void ClientTick(float dt)
        {
            Entity self = capi.World.Player?.Entity;
            if (self == null || !(dt > 0)) return;
            Entity on = (self as EntityAgent)?.MountedOn?.Entity ?? self;
            own.Step(on.Pos.X, on.Pos.Z, dt, Enabled && on.Pos.Dimension == 0 && Drives(self));

            sinceLook += dt;
            if (!own.Fast) RoadLeft = double.PositiveInfinity;
            else if (sinceLook > 0.1) { sinceLook = 0; Look(on.Pos); }

            // after a stop the rest is still sorted until the pile is gone, or what is next to him would come last
            drove |= own.Fast;
            sinceSort += dt;
            if (!drove || sinceSort < 0.3 || sorting != 0) return;
            sinceSort = 0;
            int waiting = dirty(game).Count;
            if (waiting < 48) { drove = own.Fast; return; }
            var w = new Way { X = on.Pos.X / 32 - 0.5, Z = on.Pos.Z / 32 - 0.5, Hx = own.Hx, Hz = own.Hz };
            bool ahead = own.Fast;
            int level = capi.World.BlockAccessor.GetRainMapHeightAt((int)on.Pos.X, (int)on.Pos.Z) / 32, view = Math.Max(ClientSettings.ViewDistance, capi.World.Player.WorldData.LastApprovedViewDistance) / 32 + 3;
            sorting = 1;
            TyronThreadPool.QueueTask(() =>
            {
                try { SortDrawing(w, ahead, level, view); }
                catch (Exception e) { capi.Logger.Warning("[modernvehicles] Could not sort the chunks to draw: {0}", e.Message); }
                finally { Volatile.Write(ref sorting, 0); }
            }, "roadahead");
        }

        void SortDrawing(Way w, bool ahead, int level, int view)
        {
            UniqueQueue<long> queue = dirty(game);
            object gate = dirtyLock(game);
            long[] items;
            lock (gate)
            {
                items = new long[queue.Count];
                int k = 0;
                foreach (long i in queue) { if (k == items.Length) break; items[k++] = i; }
                queue.Clear();
            }
            int n = 0;
            try
            {
                var keys = new double[items.Length];
                var at = new Vec3i();
                int mx = game.WorldMap.index3dMulX, mz = game.WorldMap.index3dMulZ;
                for (int i = 0; i < items.Length; i++)
                {
                    MapUtil.PosInt3d(items[i] & long.MaxValue, mx, mz, at);
                    double dx = at.X - w.X, dz = at.Z - w.Z;
                    // the game has taken away what is further off than the view distance: nothing to draw, only in the way
                    if (Math.Max(Math.Abs(dx), Math.Abs(dz)) > view) continue;
                    double c = ahead ? Cost(dx, dz, w.Hx, w.Hz) : Math.Sqrt(dx * dx + dz * dz);
                    // the ground he rides on before the caves below it, and new chunks before the seams of old ones
                    int dy = at.Y - level;
                    if (dy < -1) c += 30 - dy; else if (dy > 2) c += dy;
                    if (items[i] < 0) c += 6;
                    items[n] = items[i];
                    keys[n] = c + n * 1e-6;
                    n++;
                }
                Array.Sort(keys, items, 0, n);
            }
            catch { n = items.Length; throw; }
            finally
            {
                // what has been added meanwhile goes to the end; in portions, nobody waits long for the lock
                var added = new List<long>();
                lock (gate) while (queue.Count > 0) added.Add(queue.Dequeue());
                for (int i = 0; i < n; i += 4000)
                    lock (gate)
                        for (int k = i; k < Math.Min(n, i + 4000); k++) queue.Enqueue(items[k]);
                lock (gate) foreach (long i in added) queue.Enqueue(i);
            }
        }

        /// <summary>How far the land is drawn in the direction of travel, up to the distance needed to roll to a stop gently.</summary>
        void Look(EntityPos p)
        {
            IBlockAccessor ba = capi.World.BlockAccessor;
            // (what lies beyond the view distance is not missing)
            double need = Math.Min(Need(own.Speed) + 32, ClientSettings.ViewDistance - 48);
            for (double s = 16; s < need; s += 16)
            {
                int x = (int)(p.X + own.Hx * s), z = (int)(p.Z + own.Hz * s);
                if (x < 0 || z < 0 || x >= ba.MapSizeX || z >= ba.MapSizeZ) break;
                if (Shown(ba, x, z)) continue;
                RoadLeft = s - 16;
                return;
            }
            RoadLeft = double.PositiveInfinity;
        }

        static bool Shown(IBlockAccessor ba, int x, int z)
        {
            IMapChunk m = ba.GetMapChunk(x / 32, z / 32);
            if (m?.RainHeightMap == null) return false;
            int y = m.RainHeightMap[z % 32 * 32 + x % 32];
            if (ba.GetChunk(x / 32, y / 32, z / 32) is not ClientChunk c) return false;
            int n = drawn(c);
            return c.Empty || n > 1 || n == 1 && !uploading(c);
        }

        /// <summary>Easing off (blocks/s²), and the distance kept to the end of the land.</summary>
        const double Ease = 5, Margin = 24;
        static double Need(double v) => Margin + v * v / (2 * Ease);
        /// <summary>The speed for that much land ahead.</summary>
        public static float CapFor(double left) => double.IsPositiveInfinity(left) ? float.PositiveInfinity : (float)Math.Max(6, Math.Sqrt(2 * Ease * Math.Max(0, left - Margin)));

        public override void Dispose()
        {
            if (sapi != null)
            {
                sapi.Event.UnregisterGameTickListener(listener);
                try { harmony?.UnpatchAll(ServerId); } catch { }
                harmony = null;
                if (server == this) server = null;
                sortedAt = 0;   // a sort that failed in this world must not switch sorting off for the next one
            }
            RoadLeft = double.PositiveInfinity;
            base.Dispose();
        }
    }
}
