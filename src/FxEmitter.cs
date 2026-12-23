using System;
using System.IO;
using Vintagestory.API.Client;
using Vintagestory.API.Common;
using Vintagestory.API.Config;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// One kind of particle of the vehicle effects. SimpleParticleProperties gives every particle of a call the same colour,
    /// a box of start positions and no drag; this provider draws a colour per particle from the ground's palette, starts
    /// the particles along the wheel's path of the frame (no clumps at speed), throws them in a cone or a ring and slows them down.
    ///
    /// The pool reads everything it needs while SpawnParticles runs (ParticlePoolQuads.SpawnParticles), so one instance
    /// is reused for every call. Only the wind vector and the drag array stay referenced: both are shared constants.
    ///
    /// Units: the pool multiplies LifeLength by 5 and counts about 1.6 s per second (1.0 to 1.8, with the frame rate), and
    /// gravity by 12 blocks/s². Life and Gravity here are seconds and blocks/s². A quad of size 1 is 1/4 block wide with
    /// its corner, not its middle, at the particle's position; a cube of size 1 is 1/16 block.
    /// </summary>
    public sealed class FxEmitter : IParticlePropertiesProvider
    {
        const float LifeUnit = 1.6f / 5f;
        static readonly Random Rnd = new Random();

        // ---- per kind
        readonly EnumParticleModel model;
        public float Life = 1f, LifeAdd, Gravity, SizeMin = 1f, SizeMax = 1f;
        /// <summary>Size units a particle grows over its life (quickly at first: it billows).</summary>
        public float Grow;
        /// <summary>Blocks/s of drift per unit of the game's wind vector (needs terrain collision).</summary>
        public float Wind;
        public bool Collide = true;

        // ---- per call
        /// <summary>The particles start on the line A..B (world, internal y).</summary>
        public double Ax, Ay, Az, Bx, By, Bz;
        public float JitterH, JitterV, RingRadius;
        /// <summary>Main throw (blocks/s), each particle at SpeedMin..SpeedMax times it, plus a random part per axis.</summary>
        public float Vx, Vy, Vz, SpeedMin = 1f, SpeedMax = 1f, SpreadH, SpreadV;
        /// <summary>Speed away from the start point in a random direction.</summary>
        public float RadialMin, RadialMax;
        public int[] Palette;
        public int Alpha = 255;
        /// <summary>Camera right (xz), to centre quads on their position.</summary>
        public float CamRightX, CamRightZ;

        float quantity, u, cos, sin;
        int seq;
        readonly Vec3d pos = new Vec3d();
        readonly Vec3f vel = new Vec3f();
        EvolvingNatFloat opacity = EvolvingNatFloat.NoValueSet, sizeEvolve = EvolvingNatFloat.NoValueSet;
        // what opacity and sizeEvolve were made for: a new curve only when Alpha, FadeOut or Grow changed (particles keep a
        // reference to the curve they were born with, so a curve is replaced, never changed)
        int madeAlpha = -1;
        float madeGrow = float.NaN;
        bool madeFade;

        public FxEmitter(EnumParticleModel model) { this.model = model; }

        /// <summary>Velocity share left after x of the life: 1 / (1 + factor * x).</summary>
        public static EvolvingNatFloat[] Drag(float factor)
        {
            var e = new EvolvingNatFloat(EnumTransformFunction.INVERSELINEAR, factor);
            return new[] { e, e, e };
        }

        /// <summary>Fades to nothing at the end of the life (slowly at first); cubes usually just disappear.</summary>
        public bool FadeOut = true;

        public void At(double x, double y, double z) { Ax = Bx = x; Ay = By = y; Az = Bz = z; }
        public void Throw(float x, float y, float z) { Vx = x; Vy = y; Vz = z; }

        public void Emit(ICoreClientAPI capi, int n)
        {
            if (n <= 0 || Palette == null || Alpha <= 0) return;
            quantity = n;
            if (Alpha != madeAlpha || FadeOut != madeFade)
            {
                opacity = FadeOut ? new EvolvingNatFloat(EnumTransformFunction.QUADRATIC, -(float)Math.Sqrt(Alpha)) : EvolvingNatFloat.NoValueSet;
                madeAlpha = Alpha; madeFade = FadeOut;
            }
            if (Grow != madeGrow)
            {
                sizeEvolve = Grow > 0 ? new EvolvingNatFloat(EnumTransformFunction.ROOT, Grow * Grow) : EvolvingNatFloat.NoValueSet;
                madeGrow = Grow;
            }
            ParentVelocityWeight = Wind;
            ParentVelocity = Wind > 0 ? GlobalConstants.CurrentWindSpeedClient : Still;
            capi.World.SpawnParticles(this);
        }

        static readonly Vec3f Still = new Vec3f();
        static float R() => (float)Rnd.NextDouble();

        // ================================================================== IParticlePropertiesProvider (call order as below)

        public float Quantity => quantity;

        public int GetRgbaColor(ICoreClientAPI capi) => (Palette[Rnd.Next(Palette.Length)] & 0x00ffffff) | (Alpha << 24);

        public void BeginParticle()
        {
            u = R();
            // golden-angle steps spread a small ring evenly, pure chance leaves holes in it
            float a = (seq++ % 987) * 2.3999632f + 0.5f * R();
            cos = (float)Math.Cos(a);
            sin = (float)Math.Sin(a);
        }

        public Vec3d Pos
        {
            get
            {
                double x = Ax + (Bx - Ax) * u + cos * RingRadius + JitterH * (2 * R() - 1);
                double y = Ay + (By - Ay) * u + JitterV * R();
                double z = Az + (Bz - Az) * u + sin * RingRadius + JitterH * (2 * R() - 1);
                if (model == EnumParticleModel.Quad)
                {
                    float half = 0.125f * (0.5f * (SizeMin + SizeMax) + 0.5f * Grow);
                    x -= CamRightX * half;
                    z -= CamRightZ * half;
                }
                return pos.Set(x, y, z);
            }
        }

        public Vec3f GetVelocity(Vec3d p)
        {
            float s = SpeedMin + (SpeedMax - SpeedMin) * R();
            float rad = RadialMin + (RadialMax - RadialMin) * R();
            return vel.Set(Vx * s + SpreadH * (2 * R() - 1) + cos * rad,
                           Vy * s + SpreadV * (2 * R() - 1),
                           Vz * s + SpreadH * (2 * R() - 1) + sin * rad);
        }

        public float Size => SizeMin + (SizeMax - SizeMin) * R();
        public float LifeLength => (Life + LifeAdd * R()) * LifeUnit;
        public float GravityEffect => Gravity / 12f;
        public EnumParticleModel ParticleModel => model;
        public EvolvingNatFloat OpacityEvolve => opacity;
        public EvolvingNatFloat SizeEvolve => sizeEvolve;
        public EvolvingNatFloat[] VelocityEvolve { get; set; }
        public EvolvingNatFloat RedEvolve => EvolvingNatFloat.NoValueSet;
        public EvolvingNatFloat GreenEvolve => EvolvingNatFloat.NoValueSet;
        public EvolvingNatFloat BlueEvolve => EvolvingNatFloat.NoValueSet;
        public float ParentVelocityWeight { get; private set; }
        public Vec3f ParentVelocity { get; private set; } = Still;
        public float Bounciness { get; set; }
        public int VertexFlags { get; set; }
        public int LightEmission { get; set; }
        public bool DieInLiquid { get; set; }
        public bool TerrainCollision => Collide;
        public bool SwimOnLiquid => false;
        public bool DieInAir => false;
        public bool DieOnRainHeightmap => false;
        public bool SelfPropelled => false;
        public bool RandomVelocityChange => false;
        public bool IgnoreUserConfig => false;
        public bool Async => false;             // the queue would read this object later, when it already holds another call
        public float SecondarySpawnInterval => 0;
        public IParticlePropertiesProvider[] SecondaryParticles => null;
        public IParticlePropertiesProvider[] DeathParticles => null;

        public void Init(ICoreAPI api) { }
        public void PrepareForSecondarySpawn(ParticleBase particleInstance) { }
        // client side only, never sent
        public void ToBytes(BinaryWriter writer) => throw new NotSupportedException();
        public void FromBytes(BinaryReader reader, IWorldAccessor resolver) => throw new NotSupportedException();
    }
}
