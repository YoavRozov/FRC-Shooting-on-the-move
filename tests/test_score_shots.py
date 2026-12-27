import h5py
import numpy as np
import pytest

from frc_shot_sim import config
from frc_shot_sim.score_shots import calculate_shot_scores, process_and_score_dataset

SLOWEST = config.EXIT_VELOCITY_VALUES[0]


def score(velocity=SLOWEST, entry_angle=60.0, center_distance=0.1):
    return calculate_shot_scores(np.array([velocity]), np.array([entry_angle]), np.array([center_distance]))[0]


def test_slow_vertical_centered_shot_scores_100():
    assert score(entry_angle=90.0, center_distance=0.0) == pytest.approx(100.0)


def test_steeper_entry_scores_higher():
    assert score(entry_angle=70.0) > score(entry_angle=30.0)


def test_more_centered_shot_scores_higher():
    assert score(center_distance=0.05) > score(center_distance=0.3)


def test_slower_shot_scores_higher():
    assert score(velocity=8.0) > score(velocity=15.0)


def test_scored_dataset_keeps_rows_and_appends_score(tmp_path):
    path = tmp_path / "shots.h5"
    rows = np.random.default_rng(0).random((7, len(config.DATASET_COLUMNS)), dtype=np.float32)
    column = config.DATASET_COLUMNS.index
    rows[:, column('exit_velocity')] += 8.0
    rows[:, column('entry_angle')] *= 90.0
    with h5py.File(path, 'w') as f:
        f.create_dataset('valid_shots', data=rows).attrs['columns'] = config.DATASET_COLUMNS

    process_and_score_dataset(str(path), chunk_size=3)

    with h5py.File(path, 'r') as f:
        scored = f['scored_shots'][:]
        assert list(f['scored_shots'].attrs['columns']) == config.DATASET_COLUMNS + ['composite_score']
        np.testing.assert_array_equal(f['valid_shots'][:], rows)
    np.testing.assert_array_equal(scored[:, :-1], rows)
    expected = calculate_shot_scores(rows[:, column('exit_velocity')], rows[:, column('entry_angle')],
                                     rows[:, column('distance_from_center')])
    np.testing.assert_allclose(scored[:, -1], expected, rtol=1e-6)
