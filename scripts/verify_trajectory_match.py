"""
Verify that CPU simulation matches what GPU kernel would produce.
Tests a single shot through complete trajectory comparison.
"""
import numpy as np
import h5py
from visualize_results import simulate_shot_cpu, load_random_shots
from frc_shot_sim.config import HOOP_HEIGHT_Z, EFFECTIVE_RADIUS

def load_and_verify_shot(dataset_file='frc_shots_dataset.h5', shot_index=0):
    """Load a shot and verify CPU can reproduce GPU's result."""
    try:
        with h5py.File(dataset_file, 'r') as h5file:
            dataset = h5file['valid_shots']
            shot_data = dataset[shot_index]

            # Reconstruct shot dict
            from frc_shot_sim.config import DATASET_COLUMNS
            shot = {col: np.float32(shot_data[i]) for i, col in enumerate(DATASET_COLUMNS)}

            print(f"\n{'='*80}")
            print(f"Verifying Shot {shot_index}")
            print(f"{'='*80}")
            print(f"Parameters: v={shot['exit_velocity']:.2f}m/s, hood={shot['hood_angle']:.1f}°, turret={shot['turret_angle']:.1f}°")
            print(f"Robot: v={shot['robot_velocity']:.2f}m/s, heading={shot['robot_heading_angle']:.1f}°, distance={shot['distance_to_target']:.2f}m")

            # GPU stored values for this shot
            print(f"\nGPU Stored Data:")
            print(f"  Crossing X: {shot['crossing_x_coordinate']:.6f}")
            print(f"  Crossing Y: {shot['crossing_y_coordinate']:.6f}")
            print(f"  Distance from center: {shot['distance_from_center']:.6f}")
            print(f"  Edge clearance: {shot['edge_clearance']:.6f}")
            print(f"  Entry speed: {shot['entry_speed']:.2f} m/s")
            print(f"  Entry angle: {shot['entry_angle']:.1f}°")

            # CPU re-simulation
            trajectory, time_array, success = simulate_shot_cpu(shot)

            print(f"\nCPU Re-simulation:")
            print(f"  Success: {success}")
            print(f"  Trajectory steps: {len(trajectory)}")

            if success:
                print(f"  ✓ CPU marked shot as successful")
                # Try to find where CPU detected crossing
                for i in range(1, len(trajectory)):
                    if trajectory[i-1, 2] >= HOOP_HEIGHT_Z and trajectory[i, 2] <= HOOP_HEIGHT_Z:
                        t_cross = (HOOP_HEIGHT_Z - trajectory[i-1, 2]) / (trajectory[i, 2] - trajectory[i-1, 2])
                        cpu_crossing_x = trajectory[i-1, 0] + t_cross * (trajectory[i, 0] - trajectory[i-1, 0])
                        cpu_crossing_y = trajectory[i-1, 1] + t_cross * (trajectory[i, 1] - trajectory[i-1, 1])
                        cpu_dist = np.sqrt(cpu_crossing_x**2 + cpu_crossing_y**2)
                        print(f"  CPU Crossing at X={cpu_crossing_x:.6f}, Y={cpu_crossing_y:.6f}, dist={cpu_dist:.6f}")
                        break
            else:
                print(f"  ✗ CPU marked shot as FAILED")
                # Check if ball even reaches the hoop height
                max_z = np.max(trajectory[:, 2])
                print(f"  Max altitude reached: {max_z:.4f} m (hoop at {HOOP_HEIGHT_Z:.4f} m)")

                if max_z >= HOOP_HEIGHT_Z:
                    print(f"  WARNING: Ball reached hoop height but CPU didn't detect crossing!")
                    # Find closest approach to hoop plane
                    min_z_dist = np.min(np.abs(trajectory[:, 2] - HOOP_HEIGHT_Z))
                    print(f"  Closest approach to hoop plane: {min_z_dist:.6f} m")

            print(f"\n{'='*80}\n")
            return shot, trajectory, success

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

if __name__ == "__main__":
    # Test first few shots from dataset
    print("Loading and verifying shots from dataset...\n")

    with h5py.File('frc_shots_dataset.h5', 'r') as f:
        total_shots = f['valid_shots'].shape[0]
        print(f"Total shots in dataset: {total_shots}\n")

        if total_shots == 0:
            print("ERROR: No shots in dataset!")
        else:
            successes = 0
            failures = 0

            # Test 5 shots
            for i in range(min(5, total_shots)):
                shot, traj, success = load_and_verify_shot(shot_index=i)
                if success:
                    successes += 1
                else:
                    failures += 1

            print(f"\nSummary: {successes} passed, {failures} failed (out of {successes+failures} tested)")
