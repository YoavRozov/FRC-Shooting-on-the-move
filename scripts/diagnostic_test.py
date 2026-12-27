"""
Diagnostic script to compare GPU kernel output with CPU simulation
on identical shot parameters to identify divergence sources.
"""
import numpy as np
from frc_shot_sim.config import (
    DRAG_COEFFICIENT, MAGNUS_COEFFICIENT, HOOP_HEIGHT_Z, EFFECTIVE_RADIUS,
    AIR_DENSITY, BALL_CROSS_SECTIONAL_AREA, BALL_MASS, GRAVITY_ACCELERATION,
    EXIT_VELOCITY_VALUES, HOOD_ANGLE_VALUES, TURRET_ANGLE_VALUES,
    DISTANCE_VALUES, ROBOT_VELOCITY_VALUES, ROBOT_HEADING_ANGLE_VALUES
)

# Test with a single known shot
test_index = 0
exit_velocity = np.float32(EXIT_VELOCITY_VALUES[0])
hood_angle_rad = np.float32(HOOD_ANGLE_VALUES[0])
turret_angle_rad = np.float32(TURRET_ANGLE_VALUES[0])
distance = np.float32(DISTANCE_VALUES[0])
robot_vel = np.float32(ROBOT_VELOCITY_VALUES[0])
robot_heading_rad = np.float32(ROBOT_HEADING_ANGLE_VALUES[0])

print("="*80)
print("DIAGNOSTIC TEST: GPU vs CPU Physics Simulation")
print("="*80)
print(f"\nTest Shot Parameters:")
print(f"  Exit Velocity: {exit_velocity} m/s")
print(f"  Hood Angle: {np.rad2deg(hood_angle_rad)} deg ({hood_angle_rad} rad)")
print(f"  Turret Angle: {np.rad2deg(turret_angle_rad)} deg ({turret_angle_rad} rad)")
print(f"  Distance: {distance} m")
print(f"  Robot Velocity: {robot_vel} m/s")
print(f"  Robot Heading: {np.rad2deg(robot_heading_rad)} deg ({robot_heading_rad} rad)")

# Compute initial conditions using GPU logic
print(f"\n--- GPU Initialization Logic ---")
position_gpu = np.array([distance, 0.0, 0.0], dtype=np.float32)
velocity_robot_x_gpu = -robot_vel * np.cos(robot_heading_rad)
velocity_robot_y_gpu = robot_vel * np.sin(robot_heading_rad)
horizontal_speed_gpu = exit_velocity * np.cos(hood_angle_rad)
velocity_ball_robot_x_gpu = -horizontal_speed_gpu * np.cos(turret_angle_rad)
velocity_ball_robot_y_gpu = horizontal_speed_gpu * np.sin(turret_angle_rad)
velocity_ball_robot_z_gpu = exit_velocity * np.sin(hood_angle_rad)
velocity_gpu = np.array([
    velocity_robot_x_gpu + velocity_ball_robot_x_gpu,
    velocity_robot_y_gpu + velocity_ball_robot_y_gpu,
    velocity_ball_robot_z_gpu
], dtype=np.float32)

print(f"Position: {position_gpu}")
print(f"Velocity Robot: [{velocity_robot_x_gpu}, {velocity_robot_y_gpu}]")
print(f"Velocity Ball (robot frame): [{velocity_ball_robot_x_gpu}, {velocity_ball_robot_y_gpu}, {velocity_ball_robot_z_gpu}]")
print(f"Velocity (world frame): {velocity_gpu}")

# Compute initial conditions using CPU logic (should match)
print(f"\n--- CPU Initialization Logic ---")
hood_angle_cpu = np.float32(np.deg2rad(np.rad2deg(hood_angle_rad)))
turret_angle_cpu = np.float32(np.deg2rad(np.rad2deg(turret_angle_rad)))
robot_heading_cpu = np.float32(np.deg2rad(np.rad2deg(robot_heading_rad)))

position_cpu = np.array([distance, 0.0, 0.0], dtype=np.float32)
velocity_robot_x_cpu = -robot_vel * np.cos(robot_heading_cpu)
velocity_robot_y_cpu = robot_vel * np.sin(robot_heading_cpu)
horizontal_speed_cpu = exit_velocity * np.cos(hood_angle_cpu)
velocity_ball_robot_x_cpu = -horizontal_speed_cpu * np.cos(turret_angle_cpu)
velocity_ball_robot_y_cpu = horizontal_speed_cpu * np.sin(turret_angle_cpu)
velocity_ball_robot_z_cpu = exit_velocity * np.sin(hood_angle_cpu)
velocity_cpu = np.array([
    velocity_robot_x_cpu + velocity_ball_robot_x_cpu,
    velocity_robot_y_cpu + velocity_ball_robot_y_cpu,
    velocity_ball_robot_z_cpu
], dtype=np.float32)

print(f"Position: {position_cpu}")
print(f"Velocity Robot: [{velocity_robot_x_cpu}, {velocity_robot_y_cpu}]")
print(f"Velocity Ball (robot frame): [{velocity_ball_robot_x_cpu}, {velocity_ball_robot_y_cpu}, {velocity_ball_robot_z_cpu}]")
print(f"Velocity (world frame): {velocity_cpu}")

print(f"\nInitialization Differences:")
print(f"  Position delta: {np.max(np.abs(position_gpu - position_cpu))}")
print(f"  Velocity delta: {np.max(np.abs(velocity_gpu - velocity_cpu))}")

# Test physics computation
print(f"\n--- Physics Computation Test ---")

def compute_acceleration_cpu(velocity, drag_constant, magnus_constant):
    velocity_magnitude = np.float32(np.linalg.norm(velocity))
    acceleration_drag = (-0.5 * AIR_DENSITY * BALL_CROSS_SECTIONAL_AREA * drag_constant * velocity_magnitude / BALL_MASS) * velocity
    acceleration_gravity = np.array([0.0, 0.0, -np.float32(GRAVITY_ACCELERATION)], dtype=np.float32)
    rotation_axis = np.array([np.sin(turret_angle_rad), np.cos(turret_angle_rad), 0.0], dtype=np.float32)
    cross_product = np.cross(rotation_axis, velocity)
    acceleration_magnus = (0.5 * AIR_DENSITY * BALL_CROSS_SECTIONAL_AREA * magnus_constant * velocity_magnitude / BALL_MASS) * cross_product
    return (acceleration_drag + acceleration_gravity + acceleration_magnus).astype(np.float32)

accel_cpu = compute_acceleration_cpu(velocity_gpu, DRAG_COEFFICIENT, MAGNUS_COEFFICIENT)
print(f"CPU Acceleration: {accel_cpu}")
print(f"Acceleration magnitude: {np.linalg.norm(accel_cpu)}")

# Test drag computation breakdown
print(f"\n--- Drag Computation Breakdown (CPU) ---")
velocity_magnitude = np.float32(np.linalg.norm(velocity_gpu))
print(f"Velocity magnitude: {velocity_magnitude}")
print(f"Drag coefficient: {DRAG_COEFFICIENT}")
print(f"Air density: {AIR_DENSITY}")
print(f"Cross-sectional area: {BALL_CROSS_SECTIONAL_AREA}")
print(f"Ball mass: {BALL_MASS}")

drag_factor = -0.5 * AIR_DENSITY * BALL_CROSS_SECTIONAL_AREA * DRAG_COEFFICIENT * velocity_magnitude / BALL_MASS
print(f"Drag factor: {drag_factor}")
acceleration_drag = drag_factor * velocity_gpu
print(f"Drag acceleration: {acceleration_drag}")

# Test magnus effect breakdown
print(f"\n--- Magnus Effect Breakdown (CPU) ---")
rotation_axis = np.array([np.sin(turret_angle_rad), np.cos(turret_angle_rad), 0.0], dtype=np.float32)
cross_product = np.cross(rotation_axis, velocity_gpu)
print(f"Cross product (rotation_axis × velocity): {cross_product}")
print(f"Magnus coefficient: {MAGNUS_COEFFICIENT}")
magnus_factor = 0.5 * AIR_DENSITY * BALL_CROSS_SECTIONAL_AREA * MAGNUS_COEFFICIENT * velocity_magnitude / BALL_MASS
print(f"Magnus factor: {magnus_factor}")
acceleration_magnus = magnus_factor * cross_product
print(f"Magnus acceleration: {acceleration_magnus}")

# Test gravity
print(f"\n--- Gravity (CPU) ---")
acceleration_gravity = np.array([0.0, 0.0, -np.float32(GRAVITY_ACCELERATION)], dtype=np.float32)
print(f"Gravity acceleration: {acceleration_gravity}")

print(f"\n--- Total Acceleration ---")
total_accel = acceleration_drag + acceleration_gravity + acceleration_magnus
print(f"Total: {total_accel}")

print("\n" + "="*80)
