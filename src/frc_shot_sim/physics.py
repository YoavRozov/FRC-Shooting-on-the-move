import warp as wp
import numpy as np
from .config import AIR_DENSITY, BALL_CROSS_SECTIONAL_AREA, BALL_MASS, GRAVITY_ACCELERATION, MAGNUS_COEFFICIENT

@wp.func
def backspin_axis(turret_angle: float) -> wp.vec3:
    """Backspin turns with the shooter: the axis is horizontal and square to where the turret points."""
    return wp.vec3(wp.sin(turret_angle), wp.cos(turret_angle), 0.0)

@wp.func
def compute_acceleration(velocity: wp.vec3, drag_constant: float, magnus_constant: float, spin_axis: wp.vec3) -> wp.vec3:
    velocity_magnitude = wp.length(velocity)
    acceleration_drag = wp.float32(-0.5) * wp.float32(AIR_DENSITY) * wp.float32(BALL_CROSS_SECTIONAL_AREA) * wp.float32(drag_constant) * velocity_magnitude * velocity / wp.float32(BALL_MASS)
    acceleration_gravity = wp.vec3(0.0, 0.0, -GRAVITY_ACCELERATION)  # Gravity acts downward in the z-direction

    # Magnus effect (backspin): force ∝ cross(spin_axis, v), with spin_axis from backspin_axis()
    # Encode spin magnitude into magnus_constant; scale with |v| and use cross product for direction
    acceleration_magnus = wp.float32(0.5) * wp.float32(AIR_DENSITY) * wp.float32(BALL_CROSS_SECTIONAL_AREA) * wp.float32(magnus_constant) * velocity_magnitude * wp.cross(spin_axis, velocity) / wp.float32(BALL_MASS)
    
    return acceleration_drag + acceleration_gravity + acceleration_magnus