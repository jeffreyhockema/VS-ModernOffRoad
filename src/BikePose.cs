using System;
using DirtBike.Sim;
using Vintagestory.API.Client;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// One drawable pose of the bike: everything the renderer and the seats need, and nothing else. Both the bike
    /// model and its riders are placed from the SAME pose instance, so they can never drift apart.
    ///
    /// Positions are world doubles; the two matrices only hold bike-relative rotations/offsets (floats are fine
    /// there). Model space (blocks, origin = wheel-bottom line under the bike centre): front = -X, up = +Y,
    /// left = +Z, the same convention the shape and EntityShapeRenderer use (yaw is applied as yaw + 90°).
    ///
    /// Geometry (checked against tools/vehicles/dirtbike.py): axles 0.78 ahead / 0.72 behind the centre, tyre radius 5.6 px
    /// = 0.35 blocks, so both wheel bottoms are at model y = 0. Footpegs top at 0.36, seat top at 1.01.
    /// </summary>
    public sealed class BikePose
    {
        /// <summary>Drawn tyre radius (blocks) of this vehicle: pivot of lean and pitch (set by the owner before FromState / FromEntity).</summary>
        public float WheelRadius = 0.35f;
        /// <summary>Wheel travel of the model each way from ride height (blocks, 0 = rigid wheels), set by the owner like
        /// <see cref="WheelRadius"/>. With travel the body is drawn at the real chassis line and the renderer moves the wheels
        /// to the contact heights (SuspensionMath).</summary>
        public float TravelFront, TravelRear;
        /// <summary>Rigid wheels: share of the suspension travel shown as the model sinking/rising against the wheel contact
        /// line (showing all of it would push the tyres up to 0.28 blocks into the ground).</summary>
        public const float SuspensionShare = 0.35f;

        /// <summary>Centre of the wheel-bottom line (world).</summary>
        public double X, BaseY, Z;
        /// <summary>Rider line (world): the rider's feet sit at SeatY + the seat's riderPos offset.</summary>
        public double SeatY;
        /// <summary>Displayed wheel bottoms (world): the contact line (rigid wheels: plus the visible suspension share).</summary>
        public double WheelFrontY, WheelRearY;
        public float Yaw, Lean, BodyPitch, SeatPitch;
        public float Speed, Steer, Throttle, RearSlip, VelY, SlipAngle;
        /// <summary>Suspension compression per wheel (blocks, 0 = fully extended) and the load above static sag,
        /// 0 (at sag or extended) .. 1 (bottomed out). Locally simulated bikes only (0 otherwise).</summary>
        public float CompFront, CompRear, Load;
        /// <summary>0 = the wheel carries load .. 1 = hangs free. Simulated poses: from the compression; otherwise the ground flag.</summary>
        public float UnloadFront, UnloadRear;
        /// <summary>Slope of the ground across the heading (radians, left side up); 0 when not simulated here.</summary>
        public float CrossSlope;
        /// <summary>The rider is on the brake (simulated poses only; remote vehicles are estimated by VehicleLights).</summary>
        public bool Braking;
        public bool Airborne, OnWater, Boosting, AtRest;
        /// <summary>2.1 water / engine state of a locally simulated bike (remote and server poses: 0 / false).
        /// Skimming = planing across deep water; InDeepWater = submerged beyond fording depth; EngineLoad 0..1.</summary>
        public bool Skimming, InDeepWater;
        public float EngineLoad, WaterDepth;
        /// <summary>Angle to the trailer on the ball (BikeState.Fold); NaN = none, or not known here.</summary>
        public float Fold = float.NaN;
        public SurfaceKind Kind;
        /// <summary>False until the pose was computed once.</summary>
        public bool Valid;

        /// <summary>Model space -> offset from (X, BaseY, Z).</summary>
        public readonly Matrixf Body = new Matrixf();
        /// <summary>Rider-local (model axes) -> offset from (X, SeatY, Z).</summary>
        public readonly Matrixf SeatFrame = new Matrixf();

        /// <summary>From a simulation snapshot (interpolated or committed).</summary>
        public void FromState(in BikeState s, SimTuning t)
        {
            float armF = t.WheelFront, armR = t.WheelRear;
            double sinP = Math.Sin(s.Pitch);
            // chassis wheel line at each wheel (where the wheel bottom is at static sag) vs. the actual wheel bottom
            double lf = s.Y + armF * sinP, lr = s.Y + armR * sinP;
            X = s.X; Z = s.Z;
            SeatY = s.SeatY;
            Yaw = s.Yaw; Lean = s.Lean; SeatPitch = s.SeatPitch; SlipAngle = s.SlipAngle;
            Speed = s.Speed; Steer = s.Steer; Throttle = s.Throttle; RearSlip = s.RearSlip; VelY = s.VelY;
            Airborne = s.Airborne; OnWater = s.OnWater; Boosting = s.Boosting; AtRest = s.AtRest;
            Skimming = s.Skimming; InDeepWater = s.InDeepWater; EngineLoad = s.EngineLoad; WaterDepth = s.WaterDepth;
            Kind = s.Surface.Kind; Fold = s.Fold;
            CompFront = s.CompFront; CompRear = s.CompRear;
            // static sag of the sim's suspension (BikeSim.Sag = g / (2 pi f)^2), so a bike at rest reads 0
            double w = 2 * Math.PI * Math.Max(0.1, t.SuspensionFrequency);
            double sag = t.Gravity / (w * w);
            double room = Math.Max(0.02, t.SuspensionTravel - sag);
            double load = (0.5 * (s.CompFront + s.CompRear) - sag) / room;
            Load = (float)(double.IsNaN(load) ? 0 : load < 0 ? 0 : load > 1 ? 1 : load);
            UnloadFront = Unloaded(s.CompFront, sag); UnloadRear = Unloaded(s.CompRear, sag);
            CrossSlope = s.CrossSlope; Braking = s.Braking;
            SetWheels(s.WheelFrontY, s.WheelRearY, lf, lr, armF, armR);
        }

        static float Unloaded(double comp, double sag)
        {
            double q = 1 - comp / Math.Max(1e-3, 0.5 * sag);
            q = q < 0 ? 0 : q > 1 ? 1 : q;
            return (float)(q * q * (3 - 2 * q));
        }

        /// <summary>From an entity position (remote bikes, server side): the wheel line follows the chassis.</summary>
        public void FromEntity(double x, double y, double z, float yaw, float pitch, float lean, float dip, float armF, float armR, bool airborne = false)
        {
            double sinP = Math.Sin(pitch);
            X = x; Z = z;
            SeatY = y;
            Yaw = yaw; Lean = lean; SeatPitch = pitch; SlipAngle = 0;
            CompFront = CompRear = Load = 0;
            Skimming = InDeepWater = false; EngineLoad = WaterDepth = 0;
            Airborne = airborne; UnloadFront = UnloadRear = airborne ? 1 : 0;
            CrossSlope = 0; Braking = false; Fold = float.NaN;
            // the landing dip moves the body; only a model with rigid wheels has to take the wheels along
            double lf = y + armF * sinP, lr = y + armR * sinP;
            SetWheels(TravelFront > 0 ? lf : lf + dip, TravelRear > 0 ? lr : lr + dip, lf + dip, lr + dip, armF, armR);
        }

        /// <summary>Height at which the model's wheel line is drawn at an axle, from the contact height and the chassis line.</summary>
        static double BodyLine(double wheel, double line, float travel) => travel > 0
            ? wheel + SuspensionMath.SoftLimit(line - wheel, travel)      // all of it, up to the end of the model's travel
            : wheel + SuspensionShare * (line - wheel);

        /// <param name="wf">Contact heights of the wheel bottoms.</param>
        /// <param name="lf">Chassis wheel line at the axles (where the bottoms are at ride height).</param>
        void SetWheels(double wf, double wr, double lf, double lr, float armF, float armR)
        {
            double yf = BodyLine(wf, lf, TravelFront), yr = BodyLine(wr, lr, TravelRear);
            WheelFrontY = TravelFront > 0 ? wf : yf; WheelRearY = TravelRear > 0 ? wr : yr;
            double span = Math.Max(0.1, armF - armR);
            double sl = (yf - yr) / span;
            if (double.IsNaN(sl)) sl = 0;
            sl = sl < -0.95 ? -0.95 : sl > 0.95 ? 0.95 : sl;
            BodyPitch = (float)Math.Asin(sl);
            BaseY = yr - armR * (yf - yr) / span;

            float r = WheelRadius;
            float rotY = Yaw + GameMath.PIHALF;
            // lean about the tyre contact line, pitch about the axle line (both wheel bottoms, at ride height, land on yf / yr)
            Body.Identity();
            Body.RotateY(rotY);
            Body.RotateX(Lean);
            Body.Translate(0f, r, 0f);
            Body.RotateZ(-BodyPitch);
            Body.Translate(0f, -r, 0f);

            SeatFrame.Identity();
            SeatFrame.RotateY(rotY);
            SeatFrame.RotateX(Lean);
            SeatFrame.Translate(0f, r, 0f);
            SeatFrame.RotateZ(-SeatPitch);
            SeatFrame.Translate(0f, -r, 0f);
            Valid = true;
        }

        /// <summary>World position of a rider point given in bike terms (forward, up, left from the rider line).</summary>
        public void SeatPoint(float forward, float up, float left, out double x, out double y, out double z)
        {
            float[] m = SeatFrame.Values;
            float px = -forward, py = up, pz = left;
            // column-major 4x4 (Matrixf / Mat4f layout)
            x = X + (m[0] * px + m[4] * py + m[8] * pz + m[12]);
            y = SeatY + (m[1] * px + m[5] * py + m[9] * pz + m[13]);
            z = Z + (m[2] * px + m[6] * py + m[10] * pz + m[14]);
        }

        /// <summary>World position of a point of the bike model (model axes, blocks, relative to the model origin).</summary>
        public void BodyPoint(float mx, float my, float mz, out double x, out double y, out double z)
        {
            float[] m = Body.Values;
            x = X + (m[0] * mx + m[4] * my + m[8] * mz + m[12]);
            y = BaseY + (m[1] * mx + m[5] * my + m[9] * mz + m[13]);
            z = Z + (m[2] * mx + m[6] * my + m[10] * mz + m[14]);
        }

        /// <summary>
        /// The rider's drawn transform relative to the seat position (IMountableSeat.RenderTransform): lean and
        /// optionally pitch about the rider's feet, plus - optionally - a vertical shift that keeps the drawn
        /// rider within <paramref name="maxGap"/> of the bike's peg point. The seat itself (camera, player Pos)
        /// stays on the calm rider line; only the model is dragged along when the bike moves further than that.
        /// </summary>
        public void RiderRotation(Matrixf m, bool withPitch, float forward = 0, float up = 0, float left = 0, float maxGap = -1)
        {
            float rotY = Yaw + GameMath.PIHALF;
            m.Identity();
            if (maxGap >= 0)
            {
                SeatPoint(forward, up, left, out _, out double sy, out _);
                BodyPoint(-forward, up, left, out _, out double by, out _);
                double dy = by - sy;
                double shift = dy > maxGap ? dy - maxGap : dy < -maxGap ? dy + maxGap : 0;
                if (shift != 0) m.Translate(0f, (float)shift, 0f);
            }
            m.RotateY(rotY);
            m.RotateX(Lean);
            if (withPitch) m.RotateZ(-SeatPitch);
            m.RotateY(-rotY);
        }

        public void CopyFrom(BikePose o)
        {
            X = o.X; BaseY = o.BaseY; Z = o.Z; SeatY = o.SeatY; WheelRadius = o.WheelRadius;
            TravelFront = o.TravelFront; TravelRear = o.TravelRear;
            UnloadFront = o.UnloadFront; UnloadRear = o.UnloadRear; CrossSlope = o.CrossSlope; Braking = o.Braking;
            WheelFrontY = o.WheelFrontY; WheelRearY = o.WheelRearY;
            Yaw = o.Yaw; Lean = o.Lean; BodyPitch = o.BodyPitch; SeatPitch = o.SeatPitch;
            Speed = o.Speed; Steer = o.Steer; Throttle = o.Throttle; RearSlip = o.RearSlip; VelY = o.VelY; SlipAngle = o.SlipAngle;
            CompFront = o.CompFront; CompRear = o.CompRear; Load = o.Load;
            Airborne = o.Airborne; OnWater = o.OnWater; Boosting = o.Boosting; AtRest = o.AtRest;
            Skimming = o.Skimming; InDeepWater = o.InDeepWater; EngineLoad = o.EngineLoad; WaterDepth = o.WaterDepth;
            Kind = o.Kind; Valid = o.Valid; Fold = o.Fold;
            Array.Copy(o.Body.Values, Body.Values, 16);
            Array.Copy(o.SeatFrame.Values, SeatFrame.Values, 16);
        }
    }
}
