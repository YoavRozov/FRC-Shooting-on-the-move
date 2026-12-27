"""Does the ball clear the rim? The same rule in plain Python (rim_gap) and Warp (rim_gap_warp).

The rim is a thin horizontal ring. Until the ball's center drops through the hoop plane, the
whole ball has to stay clear of it. Flat shots need more room, because they pass low over the
near edge. After that the ball is inside the hoop, so touching the far side is fine.
"""
import math

import warp as wp

from .config import BALL_RADIUS

# Farther than this above or below the hoop plane, the ball can't touch the rim within a step
NEAR_HOOP_PLANE = 0.3


def rim_gap(start, end, rim_radius, hoop_height):
    """Smallest gap between the ball and the rim while its center moves from start to end.
    Negative if they touch."""
    x, y = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    middle = math.hypot(x, y)
    if middle < 1e-6:
        return rim_radius - BALL_RADIUS
    # The nearest point of the rim barely moves within one step, so use the one nearest the middle
    rim = (x / middle * rim_radius, y / middle * rim_radius, hoop_height)
    direction = [float(b) - float(a) for a, b in zip(start, end)]
    length = sum(d * d for d in direction)
    along = sum((r - float(a)) * d for r, a, d in zip(rim, start, direction)) / length if length > 0 else 0.0
    along = min(1.0, max(0.0, along))
    return math.dist(rim, [float(a) + along * d for a, d in zip(start, direction)]) - BALL_RADIUS


@wp.func
def rim_gap_warp(start: wp.vec3, end: wp.vec3, rim_radius: float, hoop_height: float) -> float:
    x = (start[0] + end[0]) * 0.5
    y = (start[1] + end[1]) * 0.5
    middle = wp.sqrt(x * x + y * y)
    if middle < 1e-6:
        return rim_radius - wp.float32(BALL_RADIUS)
    rim = wp.vec3(x / middle * rim_radius, y / middle * rim_radius, hoop_height)
    direction = end - start
    length = wp.dot(direction, direction)
    along = wp.float32(0.0)
    if length > 0.0:
        along = wp.clamp(wp.dot(rim - start, direction) / length, 0.0, 1.0)
    return wp.length(rim - (start + along * direction)) - wp.float32(BALL_RADIUS)
