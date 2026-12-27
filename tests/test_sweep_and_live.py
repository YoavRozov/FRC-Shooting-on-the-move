import h5py
import numpy as np
import pytest

from frc_shot_sim import config, simulate
from frc_shot_sim.dataset import ShotTable
from frc_shot_sim.live import (
    MAP_EXIT_VELOCITY, MAP_HOOD_ANGLE, Shot, allowed_error, best_shot, forgiving_shot, margin, shot_map, simulate_path, tolerance_levels)
from frc_shot_sim.rim import rim_gap
from frc_shot_sim.reference_cpu_sim import simulate_shot_reference
from frc_shot_sim.simulate import ShotRunner, estimate, generate_dataset
from frc_shot_sim.sweep import Axis, Physics, Sweep

STANDING = Shot(9.3, 76.0, 0.0, 3.0, 0.0, 0.0)
SMALL = Sweep(Axis(8, 10, 0.5), Axis(60, 80, 2), Axis(-20, 20, 4), Axis(2, 4, 0.5), Axis(0, 1, 1), Axis(-90, 90, 90),
              Physics(drag=0.4, magnus=0.1))


def sort_rows(rows):
    return rows[np.lexsort(rows.T[::-1])]


def test_default_sweep_matches_config():
    sweep = Sweep()
    assert sweep.total_shots == config.TOTAL_SHOTS
    expected = (config.EXIT_VELOCITY_VALUES, config.HOOD_ANGLE_VALUES, config.TURRET_ANGLE_VALUES,
                config.DISTANCE_VALUES, config.ROBOT_VELOCITY_VALUES, config.ROBOT_HEADING_ANGLE_VALUES)
    for values, want in zip(sweep.kernel_grid(), expected):
        np.testing.assert_allclose(values, want, atol=2e-5)


def test_sweep_survives_json():
    assert Sweep.from_json(SMALL.to_json()) == SMALL


@pytest.mark.parametrize("axis", [Axis(1, 2, 0), Axis(2, 1, 0.5)])
def test_bad_axis_is_rejected(axis):
    with pytest.raises(ValueError):
        len(axis)


def test_small_output_buffer_loses_no_shots():
    everything = ShotRunner(SMALL).run(0, SMALL.total_shots)
    assert len(everything) > 50
    split = ShotRunner(SMALL, capacity=7).run(0, SMALL.total_shots)
    np.testing.assert_array_equal(sort_rows(split), sort_rows(everything))


def test_generate_then_load_and_find(tmp_path):
    path, seen = tmp_path / "shots.h5", []
    found = generate_dataset(SMALL, path, lambda *p: seen.append(p), batch_size=1000)
    assert seen[-1] == (SMALL.total_shots, found)
    assert [p.name for p in tmp_path.iterdir()] == ["shots.h5"]
    table = ShotTable.load(path)
    assert len(table) == found and table.physics == SMALL.physics
    counts = [len(table.find(d, v, h)['exit_velocity']) for d in table.choices['distance_to_target']
              for v in table.choices['robot_velocity'] for h in table.choices['robot_heading_angle']]
    assert sum(counts) == found
    shots = table.find(3.0, 1.0, 90.0)
    assert (shots['distance_to_target'] == 3.0).all() and (shots['robot_heading_angle'] == 90.0).all()
    assert len(table.find(3.1, 1.0, 90.0)['exit_velocity']) == 0
    score = shots['composite_score']
    assert len(score) and (np.diff(score) <= 0).all()


def test_failed_generation_keeps_existing_file(tmp_path):
    path = tmp_path / "shots.h5"
    path.write_text("precious")

    def fail(*_):
        raise RuntimeError("stop")
    with pytest.raises(RuntimeError):
        generate_dataset(SMALL, path, fail)
    assert path.read_text() == "precious"
    assert [p.name for p in tmp_path.iterdir()] == ["shots.h5"]


def test_sweep_with_no_scoring_shots(tmp_path):
    path = tmp_path / "none.h5"
    sweep = Sweep(Axis.single(1), Axis.single(45), *SMALL.axes[2:])
    assert generate_dataset(sweep, path) == 0
    assert len(ShotTable.load(path)) == 0


def test_estimate_is_exact_when_the_sample_is_the_whole_sweep():
    guess = estimate(SMALL)
    assert guess.shots == SMALL.total_shots
    assert guess.scoring_shots == len(ShotRunner(SMALL).run(0, SMALL.total_shots))


@pytest.mark.parametrize("shot, physics", [
    (Shot(9.0, 74.0, -6.0, 3.0, 1.0, 90.0), Physics()),
    (Shot(9.3, 76.0, 0.0, 3.0, 0.0, 0.0), Physics()),
    (Shot(8.5, 70.0, 0.0, 3.0, 0.0, 0.0), Physics(drag=0.1, magnus=0.4)),
    (Shot(7.0, 40.0, 60.0, 6.0, 2.0, 30.0), Physics()),
    (Shot(11.0, 71.0, -54.0, 3.0, 2.9, 90.0), Physics()),
])
def test_path_matches_kernel(shot, physics):
    sweep = Sweep(*(Axis.single(getattr(shot, n)) for n in shot.__dataclass_fields__), physics)
    rows = ShotRunner(sweep, capacity=4).run(0, 1)
    path = simulate_path(shot, physics)
    assert path.scored == (len(rows) == 1)
    if path.scored:
        assert path.center_distance == pytest.approx(rows[0, 9], abs=1e-3)
        assert path.entry_angle == pytest.approx(rows[0, 15], abs=0.05)
        assert path.time_of_flight == pytest.approx(rows[0, 6], abs=simulate.TIME_STEP)


def test_reference_simulation_matches_path():
    shot = Shot(7.2, 58.0, -24.0, 3.0, 1.5, 90.0)
    scored, center_distance, _ = simulate_shot_reference(
        shot.exit_velocity, np.radians(shot.hood_angle), np.radians(shot.turret_angle),
        shot.distance, shot.robot_velocity, np.radians(shot.robot_heading))
    assert scored
    assert center_distance == pytest.approx(simulate_path(shot).center_distance, abs=1e-4)


def test_flat_shot_hits_the_rim_but_steep_shot_clears_it():
    """Both would cross the hoop plane at about the same place, 5 cm inside the scoring radius."""
    ball, scoring = config.BALL_RADIUS, config.EFFECTIVE_RADIUS
    rim = scoring + ball

    def gap(entry_angle):
        a = np.radians(entry_angle)
        start = (scoring - 0.05 + np.cos(a), 0.0, config.HOOP_HEIGHT_Z + np.sin(a))
        return rim_gap(start, (scoring - 0.05, 0.0, config.HOOP_HEIGHT_Z), rim, config.HOOP_HEIGHT_Z)
    # The rim is ball + 5 cm from the crossing point, seen at the entry angle
    for angle in (20, 35, 60, 80):
        assert gap(angle) == pytest.approx((ball + 0.05) * np.sin(np.radians(angle)) - ball, abs=1e-6)
    assert gap(35) < 0 < gap(60)


def test_path_reports_a_rim_hit():
    paths = [simulate_path(Shot(v, 36.0, 0.0, 3.0, 0.0, 0.0)) for v in np.arange(7.0, 12.0, 0.02)]
    hits = [p for p in paths if p.hit_rim]
    assert hits and not any(p.scored for p in hits)
    assert all(p.rim_gap >= 0 for p in paths if p.scored)


def test_no_shot_is_counted_twice():
    rows = ShotRunner(SMALL).run(0, SMALL.total_shots)
    assert len(np.unique(rows[:, :6], axis=0)) == len(rows)


def test_flight_does_not_depend_on_which_way_the_whole_robot_faces():
    """Turning the shooter and the driving direction together only turns the flight path."""
    straight = simulate_path(Shot(7.0, 40.0, 0.0, 6.0, 2.0, 20.0)).points
    turned = simulate_path(Shot(7.0, 40.0, 50.0, 6.0, 2.0, 70.0)).points
    assert len(turned) == len(straight)
    a, b = straight - straight[0], turned - turned[0]
    np.testing.assert_allclose(a[:, 2], b[:, 2], atol=1e-9)
    np.testing.assert_allclose(np.hypot(a[:, 0], a[:, 1]), np.hypot(b[:, 0], b[:, 1]), atol=1e-9)


def test_tolerance_levels():
    scored = np.zeros((7, 7), dtype=bool)
    scored[1:6, 1:6] = True
    levels = tolerance_levels(scored)
    assert levels[3, 3] == 2 and levels[2, 3] == 1 and levels[1, 1] == 0 and levels[0, 0] == -1


def test_tolerance_levels_with_a_less_important_axis():
    scored = np.zeros((11, 7), dtype=bool)
    scored[1:10, 1:6] = True
    levels = tolerance_levels(scored, (1, 0.5))
    assert levels[5, 3] == 4  # 4 steps one way, 2 the other
    assert tolerance_levels(scored)[5, 3] == 2


def test_map_agrees_with_single_paths():
    result = shot_map(STANDING)
    velocities, hoods = MAP_EXIT_VELOCITY.values(), MAP_HOOD_ANGLE.values()
    checked = set()
    for i in range(0, len(velocities), 5):
        for j in range(0, len(hoods), 7):
            path = simulate_path(Shot(float(velocities[i]), float(hoods[j]), *list(vars(STANDING).values())[2:]))
            if path.center_distance and abs(path.center_distance - config.EFFECTIVE_RADIUS) < 1e-3:
                continue
            if abs(path.rim_gap) < 1e-3:
                continue
            assert (result.tolerance[i, j] >= 0) == path.scored
            checked.add(path.scored)
    assert checked == {True, False}


@pytest.fixture(scope="module")
def best():
    """Shared, because this search takes over half a minute without a GPU."""
    return best_shot(3.0, 1.5, 90.0)


def test_best_shot_scores_and_allows_error(best):
    shot = best
    assert simulate_path(shot).scored
    for down, up in allowed_error(shot).values():
        assert down > 0 and up > 0


def test_allowed_error_marks_the_edge(best):
    shot = best
    down, up = allowed_error(shot)['turret_angle']
    values = vars(shot)
    assert simulate_path(Shot(**{**values, 'turret_angle': shot.turret_angle + up - 0.05})).scored
    assert not simulate_path(Shot(**{**values, 'turret_angle': shot.turret_angle + up + 0.15})).scored
    assert not simulate_path(Shot(**{**values, 'turret_angle': shot.turret_angle - down - 0.15})).scored


NARROW = (Axis(6, 10, 0.1), Axis(50, 75, 1), Axis(-40, 40, 2))  # quick to search without a GPU


def test_margin_is_how_far_all_settings_can_be_off_together():
    result = forgiving_shot(3.0, 1.0, 90.0, search_axes=NARROW)
    shot, m = result.shot, result.margin
    assert m > 1

    def corners(scale):
        return [simulate_path(Shot(shot.exit_velocity + scale * 0.1 * a, shot.hood_angle + scale * b,
                                   shot.turret_angle + scale * 2 * c, 3.0, 1.0, 90.0)).scored
                for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    assert all(corners(m - 0.05))
    assert not all(corners(m + 0.3))


def test_shooter_accuracy_changes_the_margin_and_the_choice():
    default = forgiving_shot(3.0, 1.0, 90.0, search_axes=NARROW)
    assert margin(default.shot, errors=(0.2, 2.0, 4.0)) == pytest.approx(default.margin / 2, abs=0.05)
    sloppy_hood = (0.05, 4.0, 1.0)
    chosen = forgiving_shot(3.0, 1.0, 90.0, search_axes=NARROW, errors=sloppy_hood)
    assert chosen.margin > margin(default.shot, errors=sloppy_hood)


def test_mirrored_directions_are_equally_forgiving():
    left, right = (forgiving_shot(3.0, 1.5, heading, search_axes=NARROW) for heading in (60.0, -60.0))
    assert left.margin == pytest.approx(right.margin, abs=0.1)
    assert left.shot.turret_angle == pytest.approx(-right.shot.turret_angle, abs=2)


def test_impossible_situation_and_missed_shot():
    assert allowed_error(Shot(6.0, 20.0, 90.0, 7.0, 0.0, 0.0)) is None
    coarse = (Axis(6, 20, 1), Axis(20, 80, 5), Axis(-8, 8, 4))
    assert best_shot(3.0, 0.0, 0.0, search_axes=coarse) is not None
    assert best_shot(40.0, 0.0, 0.0, search_axes=coarse) is None
