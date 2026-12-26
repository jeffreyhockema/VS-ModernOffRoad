using System;
using System.Collections.Generic;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// What the renderer has to know about a vehicle's loaded shape: which joints it has, where the wheels are and where the
    /// lamps are (tools/vkit/README.md describes the names). Client only, read once per shape; everything is in blocks with the
    /// model origin (8, 0, 8) at zero: front = -x, up = +y, left = +z, as in <see cref="BikePose"/>.
    /// </summary>
    public sealed class VehicleRig
    {
        /// <summary>The shape this was read from.</summary>
        public readonly Shape Shape;
        /// <summary>Wheel travel each way from ride height; 0 when the shape has no suspension joints (rigid wheels).</summary>
        public readonly float TravelFront, TravelRear;
        public readonly bool IndependentFront, IndependentRear;
        /// <summary>Distance of the wheel centres from the centre line (0 = a single wheel on it).</summary>
        public readonly float HalfTrackFront, HalfTrackRear;
        /// <summary>2 (a bike: one wheel behind the other) or 4 (wheels, skis beside each other: it stands by itself).</summary>
        public readonly int WheelCount;

        /// <summary>One place where the vehicle touches the ground.</summary>
        public struct Contact
        {
            /// <summary>0 front / front left, 1 front right, 2 rear / rear left, 3 rear right.</summary>
            public int Index;
            /// <summary>+1 left, -1 right, 0 centre.</summary>
            public int Side;
            /// <summary>Half width of the track it leaves, blocks.</summary>
            public float Half;
            /// <summary>Glides instead of rolling.</summary>
            public bool Ski;
        }

        public readonly Contact[] Contacts;
        /// <summary>Centre of the headlamps and of the brake lamps.</summary>
        public readonly Vec3f HeadLamp, BrakeLamp;

        public VehicleRig(Shape shape, VehicleProfile profile, float wheelFront, float wheelRear)
        {
            Shape = shape;
            var codes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            if (shape.Animations != null) foreach (Animation a in shape.Animations) if (a?.Code != null) codes.Add(a.Code);

            IndependentFront = codes.Contains("suspfl") && codes.Contains("suspfr");
            IndependentRear = codes.Contains("susprl") && codes.Contains("susprr");
            // without the joints the wheels cannot move: the pose must stay on the rigid rule, whatever the profile says
            TravelFront = IndependentFront || codes.Contains("suspfront") ? Math.Max(0, profile.SuspensionFront) / 16f : 0;
            TravelRear = IndependentRear || codes.Contains("susprear") ? Math.Max(0, profile.SuspensionRear) / 16f : 0;

            HashSet<string> spinF = Moved(shape, "wheelspinfront"), spinR = Moved(shape, "wheelspinrear");
            var tyreF = new Tyres(); var tyreR = new Tyres();
            var head = new Box(); var brake = new Box();
            void Walk(ShapeElement[] els, float[] parent, Tyres wheel, float px, float py, bool lights, bool brakes)
            {
                if (els == null) return;
                foreach (ShapeElement e in els)
                {
                    if (e?.From == null || e.To == null || e.Name == null) continue;
                    float[] m = Mat4f.Mul(Mat4f.Create(), parent, e.GetLocalTransformMatrix(0));
                    // centre of the box; a vkit joint is a box of size 0, i.e. its pivot
                    float cx = (float)(e.To[0] - e.From[0]) / 32f, cy = (float)(e.To[1] - e.From[1]) / 32f, cz = (float)(e.To[2] - e.From[2]) / 32f;
                    float x = m[0] * cx + m[4] * cy + m[8] * cz + m[12] - 0.5f;
                    float y = m[1] * cx + m[5] * cy + m[9] * cz + m[13];
                    float z = m[2] * cx + m[6] * cy + m[10] * cz + m[14] - 0.5f;
                    Tyres w = wheel; float ax = px, ay = py;
                    if (spinF.Contains(e.Name)) { w = tyreF; ax = x; ay = y; }
                    else if (spinR.Contains(e.Name)) { w = tyreR; ax = x; ay = y; }
                    bool l = lights || e.Name.StartsWith("LightsOn", StringComparison.Ordinal), b = brakes || e.Name.StartsWith("BrakeOn", StringComparison.Ordinal);
                    if (cx != 0 || cy != 0 || cz != 0)
                    {
                        w?.Boxes.Add((MathF.Sqrt((x - ax) * (x - ax) + (y - ay) * (y - ay)), Math.Abs(z)));
                        if (l && x < 0) head.Add(x, y, z); // LightsOn also holds the running tail light
                        if (b) brake.Add(x, y, z);
                    }
                    Walk(e.Children, m, w, ax, ay, l, b);
                }
            }
            Walk(shape.Elements, Mat4f.Create(), null, 0, 0, false, false);
            float halfF = tyreF.Half(), halfR = tyreR.Half();

            // the knobs of a bike's tyre are a little off the centre line too
            HalfTrackFront = !float.IsNaN(profile.TrackFront) ? profile.TrackFront / 16f : halfF > 0.15f ? halfF : 0;
            HalfTrackRear = !float.IsNaN(profile.TrackRear) ? profile.TrackRear / 16f : halfR > 0.15f ? halfR : 0;
            bool four = HalfTrackFront > 0 || HalfTrackRear > 0;
            WheelCount = four ? 4 : 2;

            float tread = four ? Math.Max(0.09f, 0.6f * profile.WheelRadius - 0.03f) : 0.085f;
            var contacts = new List<Contact>();
            void Axle(int first, float half, float px, bool ski)
            {
                float w = px > 0 ? px / 16f : tread;
                if (half > 0)
                {
                    contacts.Add(new Contact { Index = first, Side = 1, Half = w, Ski = ski });
                    contacts.Add(new Contact { Index = first + 1, Side = -1, Half = w, Ski = ski });
                }
                else contacts.Add(new Contact { Index = first, Half = w, Ski = ski });
            }
            // (a bulldozer's track is drawn once, behind it)
            if (profile.Trailer == null && profile.Dozer == null) Axle(0, HalfTrackFront, profile.TreadFront, profile.CrawlerPitch > 0);
            Axle(2, HalfTrackRear, profile.TreadRear, false);
            Contacts = contacts.ToArray();

            LightSpec ls = profile.Lights;
            Vec3f h = head.Centre(-wheelFront - 0.1f, 0.9f);
            HeadLamp = new Vec3f(Pick(ls.X, 8, h.X), Pick(ls.Y, 0, h.Y), Pick(ls.Z, 8, h.Z));
            BrakeLamp = brake.Centre(-wheelRear + 0.15f, 0.8f);
        }

        /// <summary>A profile coordinate in model px if given, else the one read from the model.</summary>
        static float Pick(float px, float origin, float fromModel) => float.IsNaN(px) ? fromModel : (px - origin) / 16f;

        static HashSet<string> Moved(Shape shape, string code)
        {
            var names = new HashSet<string>();
            if (shape.Animations == null) return names;
            foreach (Animation a in shape.Animations)
            {
                if (a?.KeyFrames == null || !string.Equals(a.Code, code, StringComparison.OrdinalIgnoreCase)) continue;
                foreach (AnimationKeyFrame k in a.KeyFrames)
                    if (k?.Elements != null) foreach (string n in k.Elements.Keys) names.Add(n);
            }
            return names;
        }

        /// <summary>Boxes of the spinning groups of one axle: distance from the axle and from the centre line.</summary>
        sealed class Tyres
        {
            public readonly List<(float radius, float z)> Boxes = new List<(float, float)>();

            /// <summary>Where the tread is. Not the group's pivot: a solid axle is one group with both wheels in it.</summary>
            public float Half()
            {
                float max = 0, sum = 0; int n = 0;
                foreach (var b in Boxes) max = Math.Max(max, b.radius);
                foreach (var b in Boxes) if (b.radius >= 0.8f * max) { sum += b.z; n++; }
                return n == 0 ? 0 : sum / n;
            }
        }

        struct Box
        {
            bool any;
            float x0, y0, z0, x1, y1, z1;

            public void Add(float x, float y, float z)
            {
                if (!any) { any = true; x0 = x1 = x; y0 = y1 = y; z0 = z1 = z; return; }
                x0 = Math.Min(x0, x); y0 = Math.Min(y0, y); z0 = Math.Min(z0, z);
                x1 = Math.Max(x1, x); y1 = Math.Max(y1, y); z1 = Math.Max(z1, z);
            }

            public readonly Vec3f Centre(float defX, float defY) => any ? new Vec3f((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) : new Vec3f(defX, defY, 0);
        }
    }
}
