"""Check the Warp kernel against the plain NumPy simulation. Run: python -m pytest"""
import numpy as np
import pytest
import warp as wp

from frc_shot_sim import config
from frc_shot_sim.kernel import simulate_shots
from frc_shot_sim.physics import backspin_axis, compute_acceleration
from frc_shot_sim.reference_cpu_sim import compute_acceleration_reference

GRID = (
    config.EXIT_VELOCITY_VALUES, config.HOOD_ANGLE_VALUES, config.TURRET_ANGLE_VALUES,
    config.DISTANCE_VALUES, config.ROBOT_VELOCITY_VALUES, config.ROBOT_HEADING_ANGLE_VALUES,
)
GRID_SHAPE = tuple(len(values) for values in GRID)
ROBOT_MOTIONS = GRID_SHAPE[4] * GRID_SHAPE[5]
INT32_LIMIT = 2**31
TURRET = 0.6


@wp.kernel
def acceleration_kernel(velocity: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):  # type: ignore
    out[0] = compute_acceleration(velocity[0], config.DRAG_COEFFICIENT, config.MAGNUS_COEFFICIENT, backspin_axis(TURRET))


def test_acceleration_matches_cpu():
    velocity = np.array([-8.0, 1.5, 6.0], dtype=np.float32)
    out = wp.zeros(1, dtype=wp.vec3)
    wp.launch(acceleration_kernel, dim=1, inputs=[wp.array([velocity], dtype=wp.vec3), out])
    np.testing.assert_allclose(out.numpy()[0], compute_acceleration_reference(velocity, TURRET), rtol=1e-5)


def test_sweep_includes_aiming_straight_at_target():
    assert np.abs(config.TURRET_ANGLE_VALUES).min() < 1e-6


def run_kernel(offset, count):
    results = wp.zeros((count, len(config.DATASET_COLUMNS)), dtype=wp.float32)
    counter = wp.zeros(1, dtype=wp.int32)
    wp.launch(simulate_shots, dim=count, inputs=[
        *(wp.array(values, dtype=wp.float32) for values in GRID),
        *reversed(GRID_SHAPE), offset,
        config.DRAG_COEFFICIENT, config.MAGNUS_COEFFICIENT, config.HOOP_HEIGHT_Z,
        config.EFFECTIVE_RADIUS, 0.005, 600, results, counter,
    ])
    return results.numpy()[:int(counter.numpy()[0])]


def cpu_flights(exit_v, hood, turret, distance, robot_v, heading, dt=0.005, steps=600):
    """Simulate many shots at once in float64. For each shot, returns the distance from the hoop
    center where it drops through the hoop plane (NaN if it never does), and the smallest gap
    between the ball and the rim before that, found by checking 40 points along every step."""
    exit_v, hood, turret, distance, robot_v, heading = (
        np.asarray(a, dtype=np.float64) for a in (exit_v, hood, turret, distance, robot_v, heading))
    k = 0.5 * config.AIR_DENSITY * config.BALL_CROSS_SECTIONAL_AREA / config.BALL_MASS

    # Backspin turns with the shooter: horizontal, and square to where the turret points
    spin_axis = np.stack([np.sin(turret), np.cos(turret), 0 * turret], axis=1)

    def acceleration(v):
        speed = np.linalg.norm(v, axis=1, keepdims=True)
        drag = -k * config.DRAG_COEFFICIENT * speed * v
        magnus = k * config.MAGNUS_COEFFICIENT * speed * np.cross(spin_axis, v)
        return drag + magnus + [0.0, 0.0, -config.GRAVITY_ACCELERATION]

    pos = np.stack([distance, 0 * distance, 0 * distance], axis=1)
    vel = np.stack([
        -robot_v * np.cos(heading) - exit_v * np.cos(hood) * np.cos(turret),
        robot_v * np.sin(heading) + exit_v * np.cos(hood) * np.sin(turret),
        exit_v * np.sin(hood),
    ], axis=1)
    crossing = np.full(len(pos), np.nan)
    rim_gap = np.full(len(pos), np.inf)
    rim_radius, top = config.EFFECTIVE_RADIUS + config.BALL_RADIUS, config.HOOP_HEIGHT_Z
    for _ in range(steps):
        a1 = acceleration(vel)
        v2 = vel + dt / 2 * a1
        a2 = acceleration(v2)
        v3 = vel + dt / 2 * a2
        a3 = acceleration(v3)
        v4 = vel + dt * a3
        new_pos = pos + dt / 6 * (vel + 2 * v2 + 2 * v3 + v4)
        vel = vel + dt / 6 * (a1 + 2 * a2 + 2 * a3 + acceleration(v4))
        hit = (pos[:, 2] >= config.HOOP_HEIGHT_Z) & (new_pos[:, 2] <= config.HOOP_HEIGHT_Z) & np.isnan(crossing)
        t = (config.HOOP_HEIGHT_Z - pos[hit, 2]) / (new_pos[hit, 2] - pos[hit, 2])
        xy = pos[hit, :2] + t[:, None] * (new_pos[hit, :2] - pos[hit, :2])
        near = np.flatnonzero((np.abs(new_pos[:, 2] - top) < 0.3) & np.isnan(crossing))
        end = np.ones(len(pos))
        end[hit] = t
        fraction = np.linspace(0, 1, 40)[None, :, None] * end[near, None, None]
        points = pos[near, None] + fraction * (new_pos[near] - pos[near])[:, None]
        gap = np.hypot(np.hypot(points[..., 0], points[..., 1]) - rim_radius, points[..., 2] - top)
        rim_gap[near] = np.minimum(rim_gap[near], gap.min(axis=1) - config.BALL_RADIUS)
        crossing[hit] = np.hypot(xy[:, 0], xy[:, 1])
        pos = new_pos
    return crossing, rim_gap


@pytest.mark.parametrize("velocity, hood_deg, turret_deg, distance, beyond_int32", [
    (7.5, 60.0, 0.0, 3.1, False),
    (12.0, 74.0, 0.0, 5.05, True),
    (15.0, 76.0, 0.0, 6.4, True),
    (10.95, 70.0, -52.0, 2.95, True),
    # These include flat shots that hit the rim
    (7.95, 50.0, 0.0, 5.05, False),
    (10.95, 30.0, 0.0, 5.05, True),
])
def test_scored_shots_match_cpu(velocity, hood_deg, turret_deg, distance, beyond_int32):
    """Every robot speed/heading for one shooter setting: same hits, same crossing point."""
    wanted = (velocity, np.radians(hood_deg), np.radians(turret_deg), distance)
    fixed = [int(np.argmin(np.abs(v - w))) for v, w in zip(GRID, wanted)]
    offset = int(np.ravel_multi_index((*fixed, 0, 0), GRID_SHAPE))
    assert (offset > INT32_LIMIT) == beyond_int32

    gpu = {}
    for row in run_kernel(offset, ROBOT_MOTIONS):
        params = (row[0], np.radians(row[1]), np.radians(row[2]), row[3], row[4], np.radians(row[5]))
        index = tuple(int(np.argmin(np.abs(v - p))) for v, p in zip(GRID, params))
        gpu[int(np.ravel_multi_index(index, GRID_SHAPE))] = row[9]

    indices = np.arange(offset, offset + ROBOT_MOTIONS, dtype=np.int64)
    params = [v[i] for v, i in zip(GRID, np.unravel_index(indices, GRID_SHAPE))]
    center_distances, rim_gaps = cpu_flights(*params)
    # How far each shot is from flipping between a hit and a miss: positive means it scores
    spare = np.minimum(config.EFFECTIVE_RADIUS - np.nan_to_num(center_distances, nan=np.inf), rim_gaps)
    cpu = {int(i): d for i, d, s in zip(indices, center_distances, spare) if s >= 0}
    borderline = {int(i) for i, s in zip(indices, spare) if abs(s) < 2e-3}

    assert cpu, "test setting should produce some scoring shots"
    # Rounding may flip shots that just touch the rim, so leave those out
    assert cpu.keys() - borderline == gpu.keys() - borderline
    for index in gpu.keys() & cpu.keys():
        assert gpu[index] == pytest.approx(cpu[index], abs=1e-3)
