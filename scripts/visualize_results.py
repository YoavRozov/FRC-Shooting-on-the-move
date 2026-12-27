import numpy as np
import h5py
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random
from pathlib import Path

F32 = np.float32

# The dataset sits next to the repo folder, so this works from any working directory
DATASET_FILE = Path(__file__).resolve().parents[2] / 'frc_shots_dataset_fixed.h5'

from frc_shot_sim.reference_cpu_sim import touches_rim
from frc_shot_sim.config import (
    DATASET_COLUMNS, DRAG_COEFFICIENT, MAGNUS_COEFFICIENT, HOOP_HEIGHT_Z, 
    EFFECTIVE_RADIUS, AIR_DENSITY, BALL_CROSS_SECTIONAL_AREA, BALL_MASS, 
    GRAVITY_ACCELERATION, EXIT_VELOCITY_VALUES, HOOD_ANGLE_VALUES, 
    TURRET_ANGLE_VALUES, DISTANCE_VALUES, ROBOT_VELOCITY_VALUES, 
    ROBOT_HEADING_ANGLE_VALUES
)


def compute_acceleration_cpu(velocity, drag_constant, magnus_constant, turret_angle):
    """
    CPU-based physics acceleration computation (NumPy).
    Mirrors the physics.py compute_acceleration function exactly.
    
    Args:
        velocity: np.array of shape (3,)
        drag_constant: float
        magnus_constant: float
        turret_angle: float, radians
    
    Returns:
        acceleration: np.array of shape (3,)
    """
    # Compute velocity magnitude as a scalar
    velocity_magnitude = np.float32(np.linalg.norm(velocity))
    
    # Drag acceleration: -0.5 * rho * A * Cd * |v| * v / m
    acceleration_drag = (-0.5 * AIR_DENSITY * BALL_CROSS_SECTIONAL_AREA * drag_constant * velocity_magnitude / BALL_MASS) * velocity
    
    # Gravity acceleration
    acceleration_gravity = np.array([0.0, 0.0, -np.float32(GRAVITY_ACCELERATION)], dtype=np.float32)
    
    # Magnus effect (backspin): 0.5 * rho * A * Cl * |v| * (omega × v) / m
    rotation_axis = np.array([np.sin(turret_angle), np.cos(turret_angle), 0.0], dtype=np.float32)  # backspin axis
    cross_product = np.cross(rotation_axis, velocity)
    acceleration_magnus = (0.5 * AIR_DENSITY * BALL_CROSS_SECTIONAL_AREA * magnus_constant * velocity_magnitude / BALL_MASS) * cross_product
    
    return (acceleration_drag + acceleration_gravity + acceleration_magnus).astype(np.float32)


def simulate_shot_cpu(shot_params, time_step=0.005, max_steps=600):
    """
    Simulate a single shot on CPU using RK4 integration.
    
    Args:
        shot_params: dict with keys from DATASET_COLUMNS
        time_step: integration time step
        max_steps: maximum number of integration steps
    
    Returns:
        trajectory: np.array of shape (N, 3) with positions
        time_array: np.array of times
        success: bool indicating if shot was successful (landed in hoop)
    """
    time_step = np.float32(time_step)

    # Extract shot parameters
    exit_velocity = np.float32(shot_params['exit_velocity'])
    hood_angle = np.float32(np.deg2rad(shot_params['hood_angle']))
    turret_angle = np.float32(np.deg2rad(shot_params['turret_angle']))
    distance_to_target = np.float32(shot_params['distance_to_target'])
    robot_velocity = np.float32(shot_params['robot_velocity'])
    robot_heading_angle = np.float32(np.deg2rad(shot_params['robot_heading_angle']))
    
    # Initialize shot origin (robot position)
    position = np.array([distance_to_target, 0.0, 0.0], dtype=np.float32)
    
    # Robot base velocity
    velocity_robot_x = -robot_velocity * np.cos(robot_heading_angle)
    velocity_robot_y = robot_velocity * np.sin(robot_heading_angle)
    
    # Initial velocity of ball relative to robot (in robot's local frame)
    horizontal_speed = exit_velocity * np.cos(hood_angle)
    velocity_ball_robot_x = -horizontal_speed * np.cos(turret_angle)
    velocity_ball_robot_y = horizontal_speed * np.sin(turret_angle)
    velocity_ball_robot_z = exit_velocity * np.sin(hood_angle)
    
    # Total initial velocity in world frame
    velocity = np.array([
        velocity_robot_x + velocity_ball_robot_x,
        velocity_robot_y + velocity_ball_robot_y,
        velocity_ball_robot_z
    ], dtype=np.float32)
    
    # Storage for trajectory
    trajectory = [position.copy()]
    time_array = [np.float32(0.0)]
    current_time = np.float32(0.0)
    
    # Simulation loop with RK4 integration
    for step in range(max_steps):
        # Stop if ball hit the ground and moving downward
        if position[2] <= 0.0 and velocity[2] < 0.0 and step > 0:
            break
        
        previous_position = position.copy()
        previous_velocity = velocity.copy()
        
        # RK4 Integration
        accel = compute_acceleration_cpu(velocity, DRAG_COEFFICIENT, MAGNUS_COEFFICIENT, turret_angle)
        k1_vel = accel
        k1_pos = velocity.copy()  # velocity is updated in place below
        
        accel = compute_acceleration_cpu(velocity + np.float32(0.5) * time_step * k1_vel, DRAG_COEFFICIENT, MAGNUS_COEFFICIENT, turret_angle)
        k2_vel = accel
        k2_pos = velocity + np.float32(0.5) * time_step * k1_vel
        
        accel = compute_acceleration_cpu(velocity + np.float32(0.5) * time_step * k2_vel, DRAG_COEFFICIENT, MAGNUS_COEFFICIENT, turret_angle)
        k3_vel = accel
        k3_pos = velocity + np.float32(0.5) * time_step * k2_vel
        
        accel = compute_acceleration_cpu(velocity + np.float32(1.0) * time_step * k3_vel, DRAG_COEFFICIENT, MAGNUS_COEFFICIENT, turret_angle)
        k4_vel = accel
        k4_pos = velocity + np.float32(1.0) * time_step * k3_vel
        
        velocity += (time_step / np.float32(6.0)) * (k1_vel + np.float32(2.0)*k2_vel + np.float32(2.0)*k3_vel + k4_vel)
        position += (time_step / np.float32(6.0)) * (k1_pos + np.float32(2.0)*k2_pos + np.float32(2.0)*k3_pos + k4_pos)
        
        current_time += time_step
        trajectory.append(position.copy())
        time_array.append(current_time)
        
        # Touching the rim on the way in is a miss
        if touches_rim(previous_position, position):
            break

        # Check for crossing hoop plane at height = HOOP_HEIGHT_Z
        # This matches the GPU kernel logic exactly
        if previous_position[2] >= HOOP_HEIGHT_Z and position[2] <= HOOP_HEIGHT_Z and previous_position[2] != position[2]:
            # Linear interpolation to find exact crossing point
            t_cross = (HOOP_HEIGHT_Z - previous_position[2]) / (position[2] - previous_position[2])
            crossing_x = previous_position[0] + t_cross * (position[0] - previous_position[0])
            crossing_y = previous_position[1] + t_cross * (position[1] - previous_position[1])
            
            distance_from_center = np.float32(np.sqrt(crossing_x**np.float32(2) + crossing_y**np.float32(2)))
            
            # Check if ball is inside effective hoop radius (matching GPU: edge_clearance >= 0.0)
            if distance_from_center <= EFFECTIVE_RADIUS:
                # GPU kernel continues after successful shot, we can stop for visualization
                return np.array(trajectory, dtype=np.float32), np.array(time_array, dtype=np.float32), True
    
    return np.array(trajectory, dtype=np.float32), np.array(time_array, dtype=np.float32), False


def load_random_shots(dataset_file=DATASET_FILE, num_shots=10):
    """
    Load randomly selected shots from the HDF5 dataset.
    
    Args:
        dataset_file: path to HDF5 file
        num_shots: number of random shots to select
    
    Returns:
        list of dicts with shot parameters
    """
    try:
        with h5py.File(dataset_file, 'r') as h5file:
            dataset = h5file['valid_shots']
            total_shots = dataset.shape[0]
            
            if total_shots == 0:
                print(f"ERROR: Dataset is empty!")
                return []
            
            print(f"Total shots in dataset: {total_shots:,}")
            
            # DEBUG: Check dataset structure
            print(f"Dataset shape: {dataset.shape}")
            print(f"Expected columns: {len(DATASET_COLUMNS)}")
            print(f"DATASET_COLUMNS: {DATASET_COLUMNS}")
            if 'columns' in dataset.attrs:
                print(f"Stored columns in HDF5: {dataset.attrs['columns']}")
            
            if dataset.shape[1] != len(DATASET_COLUMNS):
                print(f"\n  WARNING: Dataset has {dataset.shape[1]} columns but DATASET_COLUMNS has {len(DATASET_COLUMNS)}")
                print(f"This will cause misalignment! Column mapping:")
                for i in range(min(dataset.shape[1], len(DATASET_COLUMNS))):
                    print(f"  Index {i}: File -> Code expects '{DATASET_COLUMNS[i]}'")
            
            # Randomly select shot indices
            selected_indices = np.random.choice(total_shots, size=min(num_shots, total_shots), replace=False)
            
            shots = []
            for idx in selected_indices:
                shot_data = dataset[idx]
                shot_dict = {col: np.float32(shot_data[i]) for i, col in enumerate(DATASET_COLUMNS)}
                shots.append(shot_dict)
                
                # Debug: print first shot's data to verify loading
                if idx == selected_indices[0]:
                    print(f"\nFirst loaded shot (index {idx}):")
                    print(f"  Raw data from file: {shot_data[:min(6, len(shot_data))]}")
                    print(f"  Exit Velocity: {shot_dict['exit_velocity']:.2f} m/s")
                    print(f"  Hood Angle: {shot_dict['hood_angle']:.1f}°")
                    print(f"  Distance to Target: {shot_dict['distance_to_target']:.2f} m")
                    print(f"  From dataset - Distance from center: {shot_dict['distance_from_center']:.4f} m")
                    print(f"  From dataset - Effective radius: {EFFECTIVE_RADIUS:.4f} m")
        
        return shots
    except FileNotFoundError:
        print(f"ERROR: Dataset file not found: {dataset_file}")
        print(f"Generate it with: python -m frc_shot_sim.simulate \"{dataset_file}\"")
        return []
    except Exception as e:
        print(f"ERROR loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return []


def visualize_shots(shots, trajectories):
    """
    Create a 3D visualization of the shot trajectories.
    
    Args:
        shots: list of shot parameter dicts
        trajectories: list of trajectory arrays (position over time)
    """
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot trajectories
    colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))
    
    for i, trajectory in enumerate(trajectories):
        shot = shots[i]
        ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 
                color=colors[i], label=f"Shot {i+1}", linewidth=2, alpha=0.8)
        
        # Mark starting point
        ax.scatter(trajectory[0, 0], trajectory[0, 1], trajectory[0, 2], 
                  color=colors[i], s=100, marker='o', edgecolors='black', linewidth=1)
        
        # Mark landing point (hoop crossing or ground impact)
        ax.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2], 
                  color=colors[i], s=100, marker='X', edgecolors='black', linewidth=1)
    
    # Draw hoop location at (0, 0, HOOP_HEIGHT_Z)
    theta = np.linspace(0, 2*np.pi, 100)
    hoop_x = EFFECTIVE_RADIUS * np.cos(theta)
    hoop_y = EFFECTIVE_RADIUS * np.sin(theta)
    hoop_z = np.full_like(theta, HOOP_HEIGHT_Z)
    ax.plot(hoop_x, hoop_y, hoop_z, 'r-', linewidth=3, label='Hoop (effective radius)')
    
    # Draw ground plane
    ground_range = 8.0
    ground_x = np.linspace(-ground_range, ground_range, 10)
    ground_y = np.linspace(-ground_range, ground_range, 10)
    ground_X, ground_Y = np.meshgrid(ground_x, ground_y)
    ground_Z = np.zeros_like(ground_X)
    ax.plot_surface(ground_X, ground_Y, ground_Z, alpha=0.2, color='brown')
    
    # Labels and formatting
    ax.set_xlabel('X (m) - Distance to Target')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m) - Height')
    ax.set_title('FRC Shot Trajectories - CPU Simulation Visualization')
    ax.legend(loc='upper left', fontsize=8)
    
    # Set aspect ratio
    ax.set_xlim([-2, 8])
    ax.set_ylim([-6, 6])
    ax.set_zlim([0, 3])
    
    plt.tight_layout()
    return fig


def print_shot_summary(shots, trajectories, successes):
    """
    Print a summary of the simulated shots.
    """
    print("\n" + "="*80)
    print("FRC SHOT SIMULATION RESULTS (CPU RE-SIMULATION)")
    print("="*80)
    
    for i, (shot, trajectory, success) in enumerate(zip(shots, trajectories, successes)):
        print(f"\nShot {i+1}:")
        print(f"  Parameters:")
        print(f"    Exit Velocity: {shot['exit_velocity']:.2f} m/s")
        print(f"    Hood Angle: {shot['hood_angle']:.1f}°")
        print(f"    Turret Angle: {shot['turret_angle']:.1f}°")
        print(f"    Distance to Target: {shot['distance_to_target']:.2f} m")
        print(f"    Robot Velocity: {shot['robot_velocity']:.2f} m/s")
        print(f"    Robot Heading Angle: {shot['robot_heading_angle']:.1f}°")
        print(f"  From Dataset (GPU Simulation):")
        print(f"    Time of Flight: {shot['time_of_flight']:.3f} s")
        print(f"    Distance from Center: {shot['distance_from_center']:.4f} m")
        print(f"    Entry Speed: {shot['entry_speed']:.2f} m/s")
        print(f"    Entry Angle: {shot['entry_angle']:.1f}°")
        print(f"  CPU Re-simulation:")
        print(f"    Result: {'✓ SCORED' if success else '✗ MISSED'}")
        if success:
            print(f"    Trajectory points: {len(trajectory)}")
            print(f"    Final position: ({trajectory[-1, 0]:.2f}, {trajectory[-1, 1]:.2f}, {trajectory[-1, 2]:.2f})")
        else:
            print(f"    Trajectory points: {len(trajectory)}")
            print(f"    Final position: ({trajectory[-1, 0]:.2f}, {trajectory[-1, 1]:.2f}, {trajectory[-1, 2]:.2f})")
            print(f"    MISMATCH: Dataset shows success but CPU simulation failed!")
    
    num_successes = sum(successes)
    num_mismatches = sum(1 for success in successes if not success)
    print(f"\n{'='*80}")
    print(f"CPU RE-SIMULATION: {num_successes}/{len(shots)} shots scored successfully")
    print(f"Success Rate: {100*num_successes/len(shots):.1f}%")
    if num_mismatches > 0:
        print(f"MISMATCHES: {num_mismatches} shots from valid dataset failed in CPU re-simulation")
        print(f"  This indicates a potential physics or numerical difference between GPU and CPU")
    print(f"{'='*80}\n")


def main():
    """
    Main execution function.
    """
    import os
    print(f"Working directory: {os.getcwd()}")
    print(f"Looking for dataset: {DATASET_FILE}\n")
    
    print("Loading random shots from dataset...")
    shots = load_random_shots(num_shots=10)
    
    if not shots:
        print("ERROR: No shots found in dataset. Have you run simulate.py first?")
        return
    
    print(f"\nLoaded {len(shots)} random shots. Starting CPU simulations...\n")
    
    # Simulate each shot on CPU
    trajectories = []
    successes = []
    
    for i, shot in enumerate(shots):
        print(f"Simulating shot {i+1}/{len(shots)}...", end='', flush=True)
        trajectory, time_array, success = simulate_shot_cpu(shot)
        trajectories.append(trajectory)
        successes.append(success)
        print(f" {'✓' if success else '✗'}")
    
    # Print summary
    print_shot_summary(shots, trajectories, successes)
    
    # Create visualization
    print("Creating 3D visualization...")
    fig = visualize_shots(shots, trajectories)
    
    # Save figure
    output_filename = 'shot_trajectories.png'
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {output_filename}")
    
    # Show plot
    plt.show()


if __name__ == "__main__":
    random.seed(42)  # For reproducibility
    np.random.seed(42)
    main()
