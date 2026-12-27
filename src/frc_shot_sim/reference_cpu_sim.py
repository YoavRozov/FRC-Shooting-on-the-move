"""
Reference CPU simulation that should match GPU exactly (used for validation).
This uses NumPy exclusively with explicit float32 casting everywhere.
"""
import numpy as np
from .rim import NEAR_HOOP_PLANE, rim_gap
from .config import (
    BALL_RADIUS,
    DRAG_COEFFICIENT, MAGNUS_COEFFICIENT, HOOP_HEIGHT_Z, EFFECTIVE_RADIUS,
    AIR_DENSITY, BALL_CROSS_SECTIONAL_AREA, BALL_MASS, GRAVITY_ACCELERATION
)

def compute_acceleration_reference(velocity: np.ndarray, turret_angle_rad) -> np.ndarray:
    """Reference implementation with explicit float32 everywhere."""
    velocity = velocity.astype(np.float32)

    # Velocity magnitude
    velocity_magnitude = np.float32(np.linalg.norm(velocity))

    # Drag: -0.5 * rho * A * Cd * |v| * v / m
    drag_coeff = np.float32(-0.5)
    air_density = np.float32(AIR_DENSITY)
    cross_section = np.float32(BALL_CROSS_SECTIONAL_AREA)
    drag_const = np.float32(DRAG_COEFFICIENT)
    mass = np.float32(BALL_MASS)

    acceleration_drag = (drag_coeff * air_density * cross_section * drag_const * velocity_magnitude / mass) * velocity

    # Gravity
    acceleration_gravity = np.array([np.float32(0), np.float32(0), np.float32(-GRAVITY_ACCELERATION)], dtype=np.float32)

    # Magnus effect
    rotation_axis = np.array([np.sin(turret_angle_rad), np.cos(turret_angle_rad), 0], dtype=np.float32)
    cross_prod = np.cross(rotation_axis, velocity)
    magnus_coeff = np.float32(0.5)
    magnus_const = np.float32(MAGNUS_COEFFICIENT)

    acceleration_magnus = (magnus_coeff * air_density * cross_section * magnus_const * velocity_magnitude / mass) * cross_prod

    return (acceleration_drag + acceleration_gravity + acceleration_magnus).astype(np.float32)


def touches_rim(previous_position, position):
    """Whether the ball touches the rim in this step, before its center drops through the hoop plane."""
    if abs(position[2] - HOOP_HEIGHT_Z) >= NEAR_HOOP_PLANE:
        return False
    end = position
    if previous_position[2] >= HOOP_HEIGHT_Z >= position[2] and previous_position[2] != position[2]:
        t = (HOOP_HEIGHT_Z - previous_position[2]) / (position[2] - previous_position[2])
        end = previous_position + t * (position - previous_position)
    return rim_gap(previous_position, end, EFFECTIVE_RADIUS + BALL_RADIUS, HOOP_HEIGHT_Z) < 0


def simulate_shot_reference(
    exit_velocity, hood_angle_rad, turret_angle_rad, distance_to_target,
    robot_velocity, robot_heading_rad,
    time_step=np.float32(0.005), max_steps=600
):
    """Reference CPU simulation - should match GPU exactly."""

    # Explicitly cast all inputs to float32
    exit_velocity = np.float32(exit_velocity)
    hood_angle_rad = np.float32(hood_angle_rad)
    turret_angle_rad = np.float32(turret_angle_rad)
    distance_to_target = np.float32(distance_to_target)
    robot_velocity = np.float32(robot_velocity)
    robot_heading_rad = np.float32(robot_heading_rad)
    time_step = np.float32(time_step)

    # Initial position
    position = np.array([distance_to_target, np.float32(0), np.float32(0)], dtype=np.float32)

    # Robot velocity in world frame
    vx_robot = -robot_velocity * np.cos(robot_heading_rad)
    vy_robot = robot_velocity * np.sin(robot_heading_rad)

    # Ball velocity in robot frame
    h_speed = exit_velocity * np.cos(hood_angle_rad)
    vx_ball_robot = -h_speed * np.cos(turret_angle_rad)
    vy_ball_robot = h_speed * np.sin(turret_angle_rad)
    vz_ball_robot = exit_velocity * np.sin(hood_angle_rad)

    # Total velocity in world frame
    velocity = np.array([
        vx_robot + vx_ball_robot,
        vy_robot + vy_ball_robot,
        vz_ball_robot
    ], dtype=np.float32)

    current_time = np.float32(0)

    # Simulate
    for step in range(max_steps):
        if position[2] <= np.float32(0) and velocity[2] < np.float32(0) and step > 0:
            break

        previous_position = position.copy()
        previous_velocity = velocity.copy()

        # RK4 Integration (matching GPU kernel exactly)
        accel = compute_acceleration_reference(velocity, turret_angle_rad)
        k1_vel = accel
        k1_pos = velocity.copy()  # velocity is updated in place below

        accel = compute_acceleration_reference(velocity + np.float32(0.5) * time_step * k1_vel, turret_angle_rad)
        k2_vel = accel
        k2_pos = velocity + np.float32(0.5) * time_step * k1_vel

        accel = compute_acceleration_reference(velocity + np.float32(0.5) * time_step * k2_vel, turret_angle_rad)
        k3_vel = accel
        k3_pos = velocity + np.float32(0.5) * time_step * k2_vel

        accel = compute_acceleration_reference(velocity + time_step * k3_vel, turret_angle_rad)
        k4_vel = accel
        k4_pos = velocity + time_step * k3_vel

        velocity += (time_step / np.float32(6)) * (k1_vel + np.float32(2) * k2_vel + np.float32(2) * k3_vel + k4_vel)
        position += (time_step / np.float32(6)) * (k1_pos + np.float32(2) * k2_pos + np.float32(2) * k3_pos + k4_pos)
        current_time += time_step

        crossed = previous_position[2] >= HOOP_HEIGHT_Z and position[2] <= HOOP_HEIGHT_Z
        if touches_rim(previous_position, position):
            return False, None, current_time

        # Check hoop crossing
        if crossed:
            if previous_position[2] != position[2]:
                t_cross = (HOOP_HEIGHT_Z - previous_position[2]) / (position[2] - previous_position[2])
                cross_x = previous_position[0] + t_cross * (position[0] - previous_position[0])
                cross_y = previous_position[1] + t_cross * (position[1] - previous_position[1])

                distance_from_center = np.sqrt(cross_x**2 + cross_y**2)

                if distance_from_center <= EFFECTIVE_RADIUS:
                    return True, distance_from_center, current_time

    return False, None, current_time
