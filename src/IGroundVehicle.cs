using Vintagestory.API.Common.Entities;

namespace DirtBike
{
    /// <summary>Something that rolls or glides over the ground: what VehicleEffects needs to draw its dust and tracks.</summary>
    public interface IGroundVehicle
    {
        Entity Body { get; }
        VehicleRig Rig { get; }
        VehicleProfile Profile { get; }
        /// <summary>This client works out its motion (the pose has exact slip and throttle, nothing has to be guessed).</summary>
        bool Simulated { get; }
        /// <summary>Somebody is at the controls: the engine runs.</summary>
        bool Driven { get; }
        /// <summary>Driven, and there is something in the tank.</summary>
        bool EngineRuns { get; }
        /// <summary>World position of the bottom of a wheel as drawn (0 front / front left, 1 front right, 2 rear / rear left, 3 rear right).</summary>
        void WheelContact(int wheel, out double x, out double y, out double z, out bool grounded);
    }
}
