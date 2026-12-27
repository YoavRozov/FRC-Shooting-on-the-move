import warp as wp
import numpy as np
from .config import BALL_RADIUS
from .rim import NEAR_HOOP_PLANE, rim_gap_warp
from .physics import backspin_axis, compute_acceleration

@wp.func
def decode_shot_indices(
    linear_index: wp.int64,
    dimension_robot_heading_angle: wp.int32,
    dimension_robot_velocity: wp.int32,
    dimension_distance: wp.int32,
    dimension_turret_angle: wp.int32,
    dimension_hood_angle: wp.int32,
    dimension_exit_velocity: wp.int32
) -> tuple[
    wp.int32,
    wp.int32,
    wp.int32,
    wp.int32,
    wp.int32,
    wp.int32
]:
    """
    Decode a flattened global index into the six shot parameter indices.

    The decoded order corresponds to the nesting:
        exit_velocity -> hood_angle -> turret_angle -> distance ->
        robot_velocity -> robot_heading_angle

    robot_heading_angle is the fastest-varying dimension, so it is decoded first.
    """
    index_robot_heading_angle = wp.int32(linear_index % wp.int64(dimension_robot_heading_angle))
    linear_index = linear_index // wp.int64(dimension_robot_heading_angle)

    index_robot_velocity = wp.int32(linear_index % wp.int64(dimension_robot_velocity))
    linear_index = linear_index // wp.int64(dimension_robot_velocity)

    index_distance = wp.int32(linear_index % wp.int64(dimension_distance))
    linear_index = linear_index // wp.int64(dimension_distance)

    index_turret_angle = wp.int32(linear_index % wp.int64(dimension_turret_angle))
    linear_index = linear_index // wp.int64(dimension_turret_angle)

    index_hood_angle = wp.int32(linear_index % wp.int64(dimension_hood_angle))
    linear_index = linear_index // wp.int64(dimension_hood_angle)

    index_exit_velocity = wp.int32(linear_index % wp.int64(dimension_exit_velocity))

    return (
        index_robot_heading_angle,
        index_robot_velocity,
        index_distance,
        index_turret_angle,
        index_hood_angle,
        index_exit_velocity,
    )

@wp.kernel
def simulate_shots(
    # 1D Lookup arrays
    exit_velocity_values: wp.array(dtype=wp.float32), # type: ignore
    hood_angle_values: wp.array(dtype=wp.float32), # type: ignore
    turret_angle_values: wp.array(dtype=wp.float32), # type: ignore
    distance_values: wp.array(dtype=wp.float32), # type: ignore
    robot_velocity_values: wp.array(dtype=wp.float32), # type: ignore
    robot_heading_angle_values: wp.array(dtype=wp.float32), # type: ignore
    
    # Dimensions for index decoding
    dimension_robot_heading_angle: wp.int32, 
    dimension_robot_velocity: wp.int32, 
    dimension_distance: wp.int32, 
    dimension_turret_angle: wp.int32, 
    dimension_hood_angle: wp.int32, 
    dimension_exit_velocity: wp.int32,
    global_offset: wp.int64,
    
    # Physics Parameters
    drag_constant: wp.float32,
    magnus_constant: wp.float32,
    hoop_height_z: wp.float32, 
    effective_radius: wp.float32, 
    time_step: wp.float32, 
    maximum_steps: wp.int32,
    
    # Outputs 
    results: wp.array(dtype=wp.float32, ndim=2), # type: ignore
    counter: wp.array(dtype=wp.int32) # type: ignore
):
    # Map 1D global index back to 6D state coordinates
    # 64-bit: the full sweep has more shots than an int32 can count
    index = global_offset + wp.int64(wp.tid())

    (
        index_robot_heading_angle,
        index_robot_velocity,
        index_distance,
        index_turret_angle,
        index_hood_angle,
        index_exit_velocity
    ) = decode_shot_indices(index, dimension_robot_heading_angle, dimension_robot_velocity, dimension_distance, dimension_turret_angle, dimension_hood_angle, dimension_exit_velocity)

    exit_velocity = exit_velocity_values[index_exit_velocity]
    hood_angle = hood_angle_values[index_hood_angle]
    turret_angle = turret_angle_values[index_turret_angle]
    distance_to_target = distance_values[index_distance]
    robot_velocity = robot_velocity_values[index_robot_velocity]
    robot_heading_angle = robot_heading_angle_values[index_robot_heading_angle]

    # Initialize shot origin
    position = wp.vec3(distance_to_target, 0.0, 0.0)

    # Robot base velocity 
    # When the heading is 0 (facing directly towards the target), the velocity should be (-robot_velocity, 0).
    velocity_robot_x = -robot_velocity * wp.cos(robot_heading_angle)
    velocity_robot_y = robot_velocity * wp.sin(robot_heading_angle)

    # Initial velocity of the ball relative to the robot (in robot's local frame)
    horizontal_speed = exit_velocity * wp.cos(hood_angle)

    velocity_ball_robot_x = -horizontal_speed * wp.cos(turret_angle)
    velocity_ball_robot_y =  horizontal_speed * wp.sin(turret_angle)
    velocity_ball_robot_z =  exit_velocity * wp.sin(hood_angle)
    
    # Total initial velocity of the ball in world frame
    velocity = wp.vec3(velocity_robot_x + velocity_ball_robot_x,
                       velocity_robot_y + velocity_ball_robot_y,
                       velocity_ball_robot_z
    )

    spin_axis = backspin_axis(turret_angle)

    current_time = wp.float32(0.0)
    previous_position = position
    previous_velocity = velocity

    # Run the simulation loop until the ball hits the ground or we reach maximum steps
    # RK4 integration for better accuracy
    for step in range(maximum_steps):
        # If the ball has hit the ground and is moving downwards, stop the simulation
        # Note: don't stop when position.z <= hoop_height_z here — we need to allow
        # the crossing-detection logic below to run so successful shots are recorded.
        if position.z <= 0.0 and velocity.z < 0.0 and step > 0:
            break

        previous_position = position
        previous_velocity = velocity

        acceleration = compute_acceleration(velocity, drag_constant, magnus_constant, spin_axis)

        # RK4 Integration
        k1_vel = acceleration
        k1_pos = velocity

        k2_vel = compute_acceleration(velocity + 0.5 * time_step * k1_vel, drag_constant, magnus_constant, spin_axis)
        k2_pos = velocity + 0.5 * time_step * k1_vel

        k3_vel = compute_acceleration(velocity + 0.5 * time_step * k2_vel, drag_constant, magnus_constant, spin_axis)
        k3_pos = velocity + 0.5 * time_step * k2_vel

        k4_vel = compute_acceleration(velocity + time_step * k3_vel, drag_constant, magnus_constant, spin_axis)
        k4_pos = velocity + time_step * k3_vel

        velocity += (time_step / 6.0) * (k1_vel + 2.0*k2_vel + 2.0*k3_vel + k4_vel)
        position += (time_step / 6.0) * (k1_pos + 2.0*k2_pos + 2.0*k3_pos + k4_pos)

        current_time += time_step

        # Touching the rim on the way in is a miss
        crossed = previous_position.z >= hoop_height_z and position.z <= hoop_height_z and previous_position.z != position.z
        if wp.abs(position.z - hoop_height_z) < wp.float32(NEAR_HOOP_PLANE):
            rim_end = position
            if crossed:
                rim_end = previous_position + (hoop_height_z - previous_position.z) / (position.z - previous_position.z) * (position - previous_position)
            if rim_gap_warp(previous_position, rim_end, effective_radius + wp.float32(BALL_RADIUS), hoop_height_z) < 0.0:
                break

        # Check for crossing the hoop plane (z >= hoop_height_z)
        if crossed:
            # Linear interpolation to find exact crossing point
            t_cross = (hoop_height_z - previous_position.z) / (position.z - previous_position.z)
            crossing_x = previous_position.x + t_cross * (position.x - previous_position.x)
            crossing_y = previous_position.y + t_cross * (position.y - previous_position.y)

            distance_from_center = wp.sqrt(crossing_x**2.0 + crossing_y**2.0)
            edge_clearance = effective_radius - distance_from_center

            # Is the ball inside the effective hoop radius?
            # Store results in the output array
            if edge_clearance >= 0.0:
                interpolated_velocity = previous_velocity + t_cross * (velocity - previous_velocity)
                entry_speed = wp.length(interpolated_velocity)
                
                if entry_speed > 0.0:
                    horizontal_velocity = wp.sqrt(interpolated_velocity.x**2.0 + interpolated_velocity.y**2.0)
                    entry_angle = wp.atan2(abs(interpolated_velocity.z), horizontal_velocity) * (180.0 / wp.pi)
                else:
                    entry_angle = 0.0

                # get a unique index for this shot's results using an atomic counter
                shot_index = wp.atomic_add(counter, 0, 1)
                if shot_index < results.shape[0]:  # Ensure we don't write out of bounds
                    results[shot_index, 0] = exit_velocity
                    results[shot_index, 1] = hood_angle * (wp.float32(180.0) / wp.pi)
                    results[shot_index, 2] = turret_angle * (wp.float32(180.0) / wp.pi)
                    results[shot_index, 3] = distance_to_target
                    results[shot_index, 4] = robot_velocity
                    results[shot_index, 5] = robot_heading_angle * (wp.float32(180.0) / wp.pi)
                    results[shot_index, 6] = current_time
                    results[shot_index, 7] = crossing_x
                    results[shot_index, 8] = crossing_y
                    results[shot_index, 9] = distance_from_center
                    results[shot_index, 10] = edge_clearance
                    results[shot_index, 11] = entry_speed
                    results[shot_index, 12] = interpolated_velocity.x
                    results[shot_index, 13] = interpolated_velocity.y
                    results[shot_index, 14] = interpolated_velocity.z
                    results[shot_index, 15] = entry_angle

            # The ball can only fall from here, so there is nothing left to find
            break
