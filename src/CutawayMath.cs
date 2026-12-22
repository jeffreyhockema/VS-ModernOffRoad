using System;

namespace DirtBike
{
    /// <summary>The uniforms of the cut-away (see <see cref="CutawayShader.Tail"/> for their meaning).</summary>
    public struct CutawayShape
    {
        public float Ax, Ay, Az, Aw;
        public float Bx, By, Bz, Bw;
        public float Cx, Cy, Cz, Cw;
        public float Dx, Dy, Dz, Dw;
        public bool Valid;
    }

    /// <summary>
    /// Geometry of the see-through cut (pure, no engine types). The cut is a truncated cone around the line from
    /// the camera eye to the bike's centre: <see cref="NearRadius"/> wide at the eye (so a leaf block the camera
    /// sits in is cut too), growing to the configured radius at the bike, and ending <see cref="EndGap"/> blocks
    /// in front of the bike centre (measured along the view line), so the bike's own block, the ground it stands on
    /// and everything beside or behind it stay. A cone (not a cylinder) keeps the hole about the size of the bike
    /// on screen: near the camera it is narrow, so the ground under the camera is never touched. The outer
    /// <see cref="RimFeather"/> of the radius and the last <see cref="EndFade"/> blocks before the end are dithered.
    ///
    /// All positions are in the render-origin frame (relative to the player camera position, EntityPlayer.CameraPos),
    /// which is what the chunk shaders' worldPos is: small numbers, so float precision is fine anywhere in the world.
    /// </summary>
    public static class CutawayMath
    {
        public const double NearRadius = 0.5;
        public const double EndGap = 0.8;
        public const double EndFade = 0.6;
        public const double RimFeather = 0.3;
        public const double MinRadius = 0.6, MaxRadius = 3.0;
        /// <summary>The cut needs at least this much room between the eye and its end.</summary>
        public const double MinLength = 0.3;
        /// <summary>Ground kept around the bike: nothing lower than <see cref="GroundKeepHeight"/> above the
        /// wheel-bottom line and within this horizontal distance of the bike centre is cut (with a low camera the
        /// cone's lower edge would otherwise nibble the ground right behind the rear wheel).</summary>
        public const double GroundKeepRadius = 2.5, GroundKeepHeight = 0.1;
        /// <summary>Height of the cut's aim point above the wheel-bottom line: the middle of bike and rider
        /// (wheels at 0, seat top 1.01, rider's head about 2.0).</summary>
        public const double SubjectHeight = 1.0;

        /// <summary>The cut from eye (ex, ey, ez) towards the subject (sx, sy, sz) = the bike centre at
        /// <see cref="SubjectHeight"/> above its wheel-bottom line; radius at the subject, strength 0..1.</summary>
        public static CutawayShape Build(double ex, double ey, double ez, double sx, double sy, double sz, double radius, double strength)
        {
            var s = new CutawayShape();
            double vx = sx - ex, vy = sy - ey, vz = sz - ez;
            double len = Math.Sqrt(vx * vx + vy * vy + vz * vz);
            double end = len - EndGap;
            if (double.IsNaN(len) || end < MinLength || double.IsNaN(radius) || double.IsNaN(strength)) return s;
            double r = radius < MinRadius ? MinRadius : radius > MaxRadius ? MaxRadius : radius;
            double r0 = Math.Min(NearRadius, r);
            double st = strength < 0 ? 0 : strength > 1 ? 1 : strength;
            s.Ax = (float)ex; s.Ay = (float)ey; s.Az = (float)ez; s.Aw = (float)st;
            s.Bx = (float)(vx / len); s.By = (float)(vy / len); s.Bz = (float)(vz / len); s.Bw = (float)end;
            s.Cx = (float)r0; s.Cy = (float)((r - r0) / len); s.Cz = (float)(1.0 / EndFade); s.Cw = (float)RimFeather;
            s.Dx = (float)sx; s.Dy = (float)(sy - SubjectHeight + GroundKeepHeight); s.Dz = (float)sz;
            s.Dw = (float)(GroundKeepRadius * GroundKeepRadius);
            s.Valid = st > 0;
            return s;
        }
    }
}
