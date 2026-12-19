using System;

namespace DirtBike
{
    /// <summary>
    /// Where the wheels sit relative to the drawn body (blocks along the body's up axis, 0 = ride height). Presentation
    /// only. No engine types: an offline check drives it with synthetic poses.
    ///
    /// The body is drawn at the chassis line of the sim (BikePose); the sim also says how high each axle's contact line is.
    /// The difference is the exact wheel position of a loaded axle, taken over unfiltered, so the tyres never leave their
    /// contact height however fast the suspension works. On top of it lies one small filtered offset per wheel:
    ///   loaded wheel:   how much higher or lower the ground under THIS wheel is than the axle's contact line (left / right
    ///                   on uneven ground, small steps the sim's smooth ground line glides over)
    ///   unloaded wheel: the droop. The sim's suspension extends by its static sag only (a few cm); the drawn wheel hangs
    ///                   down to the end of the model's travel, but never into the ground under it.
    /// </summary>
    public sealed class SuspensionMath
    {
        public struct Axle
        {
            /// <summary>World height of the axle's contact line (wheel bottoms on the centre line).</summary>
            public double Contact;
            /// <summary>World height of the point of the drawn body where the wheel bottom is at ride height (centre line).</summary>
            public double Body;
            /// <summary>0 = carries load .. 1 = in the air.</summary>
            public double Unload;
            /// <summary>Travel of the model each way (blocks); 0 = rigid.</summary>
            public double Travel;
            /// <summary>Distance of the wheel centres from the centre line (blocks; 0 = one wheel).</summary>
            public double Half;
            /// <summary>The wheels of this axle move separately (otherwise both get the mean: a solid axle).</summary>
            public bool Independent;
        }

        /// <summary>Wheel movement along the body's up axis (blocks, + = compressed): front left / front, front right, rear left / rear, rear right.</summary>
        public readonly double[] Rise = new double[4];
        readonly double[] offset = new double[4];

        // 1/s: following uneven ground, hanging down, being pushed back up
        const double FollowRate = 20, DroopRate = 9, TouchRate = 30;
        /// <summary>A wheel climbs at most this far onto something its axle's contact line does not know about.</summary>
        const double MaxClimb = 0.35;

        /// <param name="ground">Ground height under each wheel (NaN = unknown).</param>
        /// <param name="crossTan">Slope of the ground across the heading, left side up (used where the ground is unknown).</param>
        /// <param name="follow">0..1: how much of the ground's deviation from the contact line the loaded wheels show.</param>
        /// <param name="snap">Start from the targets (first frame, or not drawn for a while).</param>
        public void Update(in Axle front, in Axle rear, double pitch, double lean, double[] ground, double crossTan, double follow, double dt, bool snap)
        {
            double cos = Math.Max(0.3, Math.Cos(pitch) * Math.Cos(lean)), sinL = Math.Sin(lean);
            Side(front, 0, cos, sinL, ground, crossTan, follow, dt, snap);
            Side(rear, 2, cos, sinL, ground, crossTan, follow, dt, snap);
        }

        void Side(in Axle a, int i0, double cos, double sinL, double[] ground, double crossTan, double follow, double dt, bool snap)
        {
            if (!(a.Travel > 0))
            {
                Rise[i0] = Rise[i0 + 1] = 0;
                offset[i0] = offset[i0 + 1] = 0;
                return;
            }
            double w = a.Contact, u = a.Unload < 0 ? 0 : a.Unload > 1 ? 1 : a.Unload;
            for (int k = 0; k < 2; k++)
            {
                int j = i0 + k;
                double z = k == 0 ? a.Half : -a.Half;       // left = +z
                double body = a.Body - z * sinL;            // positive lean: the left side goes down
                double h = ground[j];
                if (double.IsNaN(h) && a.Half > 0) h = w + z * crossTan;
                bool known = !double.IsNaN(h);

                double dev = known ? Clamp(h - w, -a.Travel, Math.Min(a.Travel, MaxClimb)) * follow : 0;
                double floor = known ? Math.Min(0, h - w) : double.NegativeInfinity;
                double hang = Math.Min(0, Math.Max(body - a.Travel * cos - w, floor));
                double target = (1 - u) * dev + u * hang;

                double rate = u > 0.5 ? (target < offset[j] ? DroopRate : TouchRate) : FollowRate;
                offset[j] = snap ? target : offset[j] + (target - offset[j]) * (1 - Math.Exp(-dt * rate));
                // the ground pushes a hanging wheel up at once: a filter would let it sink in just before every landing
                if (u > 0.5 && offset[j] < floor) offset[j] = floor;
                Rise[j] = Clamp((w + offset[j] - body) / cos, -a.Travel, a.Travel);
            }
            if (!a.Independent) Rise[i0] = Rise[i0 + 1] = 0.5 * (Rise[i0] + Rise[i0 + 1]);
        }

        /// <summary>
        /// Share of a wheel movement <paramref name="x"/> a model with <paramref name="travel"/> can show: x itself while it is
        /// small, rounding off into the stop. The rest has to move the body (the wheel stays on the ground either way).
        /// </summary>
        public static double SoftLimit(double x, double travel)
        {
            if (!(travel > 0)) return 0;
            double q = x / travel;
            q *= q;
            return x / Math.Sqrt(Math.Sqrt(1 + q * q));
        }

        /// <summary>Frame of a 21-frame suspension animation (0 = extended, 10 = ride height, 20 = compressed).</summary>
        public static float Frame(double rise, double travel) => travel > 0 ? (float)Clamp(10 + 10 * rise / travel, 0, 20) : 10f;

        static double Clamp(double v, double lo, double hi) => v < lo ? lo : v > hi ? hi : v;
    }
}
