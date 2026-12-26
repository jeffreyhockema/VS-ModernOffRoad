using System;

namespace DirtBike.Sim
{
    /// <summary>
    /// How a small tree goes over in front of the blade: first the blade leans it, round its foot, then the roots give way and its own weight takes
    /// it down; the blade pushes the foot along if it catches up. Blocks, seconds; along = the way it falls.
    /// </summary>
    public sealed class TreeFall
    {
        /// <summary>Leaning this far, the roots give way.</summary>
        public const double RootsHold = 0.6;
        /// <summary>Height at which the blade pushes against the stem.</summary>
        const double Contact = 1.0;

        /// <summary>Angle from upright, how fast it grows, and the angle at which the crown lies on the ground.</summary>
        public double Angle, Rate, Rest;
        /// <summary>How far the foot has been pushed.</summary>
        public double Foot;
        /// <summary>Seconds since it hit the ground, -1 = still falling.</summary>
        public double Down = -1;
        public readonly double Height;

        public TreeFall(double height, double rest) { Height = Math.Max(1.5, height); Rest = Math.Max(0.3, rest); }

        /// <summary>One frame. blade: how far the blade's face is past the near side of the stem (negative = it has not got there).
        /// True = it has just hit the ground.</summary>
        public bool Step(double dt, double blade)
        {
            if (!(dt > 0)) return false;
            dt = Math.Min(dt, 0.1);
            if (blade > 0) Foot = Math.Max(Foot, blade - Contact * Math.Tan(RootsHold));
            if (Down >= 0) { Down += dt; return false; }
            for (double left = dt; left > 1e-9; left -= 0.01)
            {
                double h = Math.Min(left, 0.01);
                // a uniform rod on its foot; the roots and the air in the leaves hold it back a little
                Rate += (1.5 * 9.8 / Height * Math.Sin(Angle) - 0.5 * Rate) * h;
                Rate = Math.Max(Rate, 0.3);
                Angle += Rate * h;
                if (blade > Foot)
                {
                    double lean = Math.Min(RootsHold, Math.Atan((blade - Foot) / Contact));
                    if (lean > Angle) Angle = Math.Min(lean, Angle + 2.2 * h);
                }
                if (Angle >= Rest) { Angle = Rest; Rate = 0; Down = 0; return true; }
            }
            return false;
        }
    }
}
