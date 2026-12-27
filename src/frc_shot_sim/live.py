"""Fast answers about single shots and single robot situations, for interactive use."""
import math
from dataclasses import dataclass, replace

import numpy as np

from . import config
from .rim import NEAR_HOOP_PLANE, rim_gap
from .score_shots import calculate_shot_scores
from .simulate import MAXIMUM_STEPS, TIME_STEP, ShotRunner
from .sweep import Axis, Physics, Sweep

COLUMN = {name: i for i, name in enumerate(config.DATASET_COLUMNS)}
LIVE_CAPACITY = 200_000


@dataclass(frozen=True)
class Shot:
    """Speeds in m/s, distance in meters, angles in degrees."""
    exit_velocity: float
    hood_angle: float
    turret_angle: float
    distance: float
    robot_velocity: float
    robot_heading: float


@dataclass(frozen=True)
class Path:
    points: np.ndarray             # (N, 3) positions; the hoop center is above the origin
    scored: bool
    center_distance: float | None  # where it dropped through the hoop plane; None if it never did
    time_of_flight: float
    entry_angle: float | None      # degrees from horizontal
    rim_gap: float                 # smallest gap between ball and rim on the way in
    hit_rim: bool = False


def simulate_path(shot, physics=Physics()):
    """Simulate one shot, using the same steps as the GPU kernel. Ends at the hoop, the rim or launch height."""
    k = 0.5 * config.AIR_DENSITY * config.BALL_CROSS_SECTIONAL_AREA / config.BALL_MASS
    kd, km, g = k * physics.drag, k * physics.magnus, config.GRAVITY_ACCELERATION
    hood, turret, heading = (math.radians(a) for a in (shot.hood_angle, shot.turret_angle, shot.robot_heading))

    spin_x, spin_y = math.sin(turret), math.cos(turret)  # backspin turns with the shooter

    def acceleration(vx, vy, vz):
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        return (speed * (km * spin_y * vz - kd * vx),
                speed * (-km * spin_x * vz - kd * vy),
                speed * (km * (spin_x * vy - spin_y * vx) - kd * vz) - g)

    horizontal = shot.exit_velocity * math.cos(hood)
    vx = -shot.robot_velocity * math.cos(heading) - horizontal * math.cos(turret)
    vy = shot.robot_velocity * math.sin(heading) + horizontal * math.sin(turret)
    vz = shot.exit_velocity * math.sin(hood)
    x, y, z = shot.distance, 0.0, 0.0
    h, top = TIME_STEP, physics.hoop_height
    points = [(x, y, z)]
    miss = None
    gap = math.inf
    for step in range(MAXIMUM_STEPS):
        if step and z <= 0.0 and vz < 0.0:
            break
        ax1, ay1, az1 = acceleration(vx, vy, vz)
        vx2, vy2, vz2 = vx + h / 2 * ax1, vy + h / 2 * ay1, vz + h / 2 * az1
        ax2, ay2, az2 = acceleration(vx2, vy2, vz2)
        vx3, vy3, vz3 = vx + h / 2 * ax2, vy + h / 2 * ay2, vz + h / 2 * az2
        ax3, ay3, az3 = acceleration(vx3, vy3, vz3)
        vx4, vy4, vz4 = vx + h * ax3, vy + h * ay3, vz + h * az3
        ax4, ay4, az4 = acceleration(vx4, vy4, vz4)
        nx = x + h / 6 * (vx + 2 * vx2 + 2 * vx3 + vx4)
        ny = y + h / 6 * (vy + 2 * vy2 + 2 * vy3 + vy4)
        nz = z + h / 6 * (vz + 2 * vz2 + 2 * vz3 + vz4)
        nvx = vx + h / 6 * (ax1 + 2 * ax2 + 2 * ax3 + ax4)
        nvy = vy + h / 6 * (ay1 + 2 * ay2 + 2 * ay3 + ay4)
        nvz = vz + h / 6 * (az1 + 2 * az2 + 2 * az3 + az4)
        crossed = z >= top >= nz and z != nz and miss is None
        t = (top - z) / (nz - z) if crossed else 1.0
        cx, cy = x + t * (nx - x), y + t * (ny - y)
        if miss is None and abs(nz - top) < NEAR_HOOP_PLANE:
            end = (cx, cy, top if crossed else nz)
            gap = min(gap, rim_gap((x, y, z), end, physics.effective_radius + config.BALL_RADIUS, top))
            if gap < 0:
                points.append(end)
                return Path(np.array(points), False, None, (step + t) * h, None, gap, hit_rim=True)
        if crossed:
            miss = math.hypot(cx, cy)
            if miss <= physics.effective_radius:
                ex, ey, ez = vx + t * (nvx - vx), vy + t * (nvy - vy), vz + t * (nvz - vz)
                points.append((cx, cy, top))
                return Path(np.array(points), True, miss, (step + t) * h,
                            math.degrees(math.atan2(abs(ez), math.hypot(ex, ey))), gap)
        x, y, z, vx, vy, vz = nx, ny, nz, nvx, nvy, nvz
        points.append((x, y, z))
    return Path(np.array(points), False, miss, (len(points) - 1) * h, None, gap)


def tolerance_levels(scored, weights=None):
    """How many grid steps every axis can be off at once, in any direction, and still score.
    -1 where the shot itself misses. Settings outside the grid count as misses.

    weights are the steps per level for each axis, from 0 to 1. With (1, 0.5), level 4 allows
    4 steps on the first axis and 2 on the second. At least one weight must be 1."""
    weights = (1,) * scored.ndim if weights is None else weights
    levels = np.where(scored, 0, -1)
    if not scored.any():
        return levels
    # Everything outside the box around the scoring shots is a miss, so leave it out of the work
    box = tuple(slice(*(np.flatnonzero(scored.any(axis=tuple(j for j in range(scored.ndim) if j != i)))[[0, -1]] + [0, 1]))
                for i in range(scored.ndim))
    inside = levels[box]
    current = scored[box]
    level = 0
    while current.any():
        level += 1
        padded = np.pad(current, 1)
        for axis, weight in enumerate(weights):
            if int(level * weight + 1e-6) == int((level - 1) * weight + 1e-6):
                continue
            padded = padded & np.roll(padded, 1, axis) & np.roll(padded, -1, axis)
        current = padded[(slice(1, -1),) * current.ndim]
        inside += current
    return levels


@dataclass(frozen=True)
class ShotMap:
    exit_velocity: Axis
    hood_angle: Axis
    tolerance: np.ndarray  # [exit velocity, hood angle] -> steps of allowed error, -1 for a miss


MAP_EXIT_VELOCITY = Axis(6.0, 20.0, 0.1)
MAP_HOOD_ANGLE = Axis(20.0, 80.0, 0.5)


def _run_all(sweep):
    return ShotRunner(sweep, LIVE_CAPACITY).run(0, sweep.total_shots)


def shot_map(shot, physics=Physics()):
    """Which exit velocities and hood angles score, with everything else as in `shot`."""
    sweep = Sweep(MAP_EXIT_VELOCITY, MAP_HOOD_ANGLE, *(Axis.single(v) for v in (
        shot.turret_angle, shot.distance, shot.robot_velocity, shot.robot_heading)), physics)
    rows = _run_all(sweep)
    scored = np.zeros(sweep.shape[:2], dtype=bool)
    scored[sweep.exit_velocity.index_of(rows[:, 0]), sweep.hood_angle.index_of(rows[:, 1])] = True
    return ShotMap(sweep.exit_velocity, sweep.hood_angle, tolerance_levels(scored))


# Exit velocity, hood angle, turret angle
SEARCH_AXES = (Axis(6.0, 20.0, 0.1), Axis(20.0, 80.0, 1.0), Axis(-152.0, 152.0, 2.0))


def _neighbor_mean(levels, index):
    """Mean tolerance level of each chosen cell and its direct neighbors, to rank equal cells."""
    padded = np.pad(levels, 1, constant_values=-1)
    total = sum(padded[tuple(i + offset for i, offset in zip(index, offsets))] for offsets in np.ndindex(3, 3, 3))
    return total / 27


# Default shooter accuracy: exit velocity (m/s), hood angle (deg) and turret angle (deg) errors
MARGIN_ERRORS = (0.1, 1.0, 2.0)
MAX_MARGIN = 10.0


def margin(shot, physics=Physics(), errors=MARGIN_ERRORS):
    """The largest m, up to MAX_MARGIN, for which the shot still scores with every setting off by
    up to m times `errors` at once, in any combination. Checks a 5 x 5 x 5 grid of errors."""
    situation = [np.array([v], dtype=np.float32) for v in (
        shot.distance, shot.robot_velocity, math.radians(shot.robot_heading))]
    center = (shot.exit_velocity, shot.hood_angle, shot.turret_angle)

    def all_score(m):
        v, hood, turret = (value + m * error * np.linspace(-1, 1, 5) for value, error in zip(center, errors))
        grid = [v.astype(np.float32), np.radians(hood).astype(np.float32), np.radians(turret).astype(np.float32)]
        rows = ShotRunner(Sweep(physics=physics), 256, grid=grid + situation).run(0, 125)
        # A shot can be counted twice if it lands exactly on a time step, so count distinct ones
        return len(np.unique(rows[:, :3], axis=0)) == 125

    low, high = 0.0, MAX_MARGIN
    for _ in range(9):
        middle = (low + high) / 2
        low, high = (middle, high) if all_score(middle) else (low, middle)
    return low


@dataclass(frozen=True)
class ForgivingShot:
    shot: Shot
    margin: float  # see margin()


def forgiving_shot(distance, robot_velocity, robot_heading, physics=Physics(), search_axes=SEARCH_AXES,
                   errors=MARGIN_ERRORS):
    """The most forgiving shot for a robot situation, or None if nothing scores.

    `errors` is how far off the shooter's exit velocity, hood and turret can be; all must be above 0.
    Prefers the shot that allows the most of all three at once, in those proportions, then the one
    deepest inside the scoring area, then the highest composite score.
    """
    sweep = Sweep(*search_axes, Axis.single(distance), Axis.single(robot_velocity),
                  Axis.single(robot_heading), physics)
    rows = _run_all(sweep)
    if not len(rows):
        return None
    index = tuple(axis.index_of(rows[:, i]) for i, axis in enumerate(sweep.axes[:3]))
    scored = np.zeros(sweep.shape[:3], dtype=bool)
    scored[index] = True
    cells = [error / axis.step for error, axis in zip(errors, search_axes)]
    levels = tolerance_levels(scored, [c / max(cells) for c in cells])
    top = np.flatnonzero(levels[index] == levels.max())
    index = tuple(i[top] for i in index)
    scores = calculate_shot_scores(*(rows[top, COLUMN[name]] for name in (
        'exit_velocity', 'entry_angle', 'distance_from_center')))
    best = np.lexsort((scores, _neighbor_mean(levels, index)))[-1]
    velocity, hood, turret = (round(float(axis.start + axis.step * i[best]), 4)
                              for axis, i in zip(sweep.axes, index))
    shot = Shot(velocity, hood, turret, distance, robot_velocity, robot_heading)
    return ForgivingShot(shot, margin(shot, physics, errors))


def best_shot(*args, **kwargs):
    """Just the shot from forgiving_shot(), or None."""
    result = forgiving_shot(*args, **kwargs)
    return result and result.shot


ERROR_RANGES = {'exit_velocity': (3.0, 0.02), 'hood_angle': (20.0, 0.1), 'turret_angle': (30.0, 0.1)}


def allowed_error(shot, physics=Physics()):
    """For each shooter setting, how far (down, up) it alone can move before the shot misses.
    None if the shot itself misses. Searches as far as ERROR_RANGES."""
    result = {}
    for i, (name, (reach, step)) in enumerate(ERROR_RANGES.items()):
        axes = {n: Axis.single(getattr(shot, n)) for n in shot.__dataclass_fields__}
        center = round(reach / step)
        value = getattr(shot, name)
        axes[name] = Axis(value - reach, value + reach, step)
        sweep = Sweep(**axes, physics=physics)
        scored = np.zeros(2 * center + 1, dtype=bool)
        scored[sweep.axes[i].index_of(_run_all(sweep)[:, i])] = True
        if not scored[center]:
            return None

        def run_length(values):
            return int(np.argmin(values)) if not values.all() else len(values)
        result[name] = (run_length(scored[center::-1]) * step - step, run_length(scored[center:]) * step - step)
    return result


def without_air(physics):
    return replace(physics, drag=0.0, magnus=0.0)
