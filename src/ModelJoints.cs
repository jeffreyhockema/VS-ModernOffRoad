using System;
using Vintagestory.API.Common;
using Vintagestory.API.MathTools;

namespace DirtBike
{
    /// <summary>
    /// Drives the joints of a model (names and frames in tools/vkit/README.md) by setting the frame of permanently running
    /// animations of speed 0. Which ones exist is up to the shape; the others are ignored. ClientSide: the server never heard
    /// of them, and without the flag every animation packet for this entity would stop them.
    /// </summary>
    public sealed class ModelJoints
    {
        readonly string[] codes;
        readonly AnimationMetaData[] meta;
        readonly RunningAnimation[] states;
        IAnimator of;
        IAnimationManager am;

        public ModelJoints(params string[] codes)
        {
            this.codes = codes;
            meta = Array.ConvertAll(codes, c => new AnimationMetaData
            {
                Code = c, Animation = c, AnimationSpeed = 0, Weight = 1, BlendMode = EnumAnimationBlendMode.Add, ClientSide = true,
            }.Init());
            states = new RunningAnimation[codes.Length];
        }

        /// <summary>Once per frame before <see cref="Set"/>; false while the shape is not there yet.</summary>
        public bool Begin(IAnimationManager manager)
        {
            am = manager;
            IAnimator animator = am?.Animator;
            if (animator == null) return false;
            if (animator != of)
            {
                // new animator (shape loaded or reloaded): look the joints up once; null = the shape does not have it
                for (int i = 0; i < states.Length; i++) states[i] = animator.GetAnimationState(codes[i]);
                of = animator;
            }
            return true;
        }

        public bool Has(int joint) => states[joint] != null;

        /// <summary>The last frame of a joint's animation, 0 when the shape does not have it.</summary>
        public int Last(int joint) => states[joint] == null ? 0 : states[joint].Animation.QuantityFrames - 1;

        public void Set(int joint, float frame)
        {
            RunningAnimation state = states[joint];
            if (state == null) return;
            // Exactly the last frame is the last key frame (the blend towards the next key, which is frame 0 again, is 0
            // there); anything above it would already turn back.
            frame = GameMath.Clamp(frame, 0f, state.Animation.QuantityFrames - 1);
            if (!am.ActiveAnimationsByAnimCode.ContainsKey(codes[joint]))
            {
                // the animator resets the frame when it picks the animation up later this frame: hand it the right one
                meta[joint].StartFrameOnce = frame;
                am.StartAnimation(meta[joint]);
            }
            state.CurrentFrame = frame;
            state.BlendedWeight = 1f;
            state.EasingFactor = 1f;
        }
    }
}
