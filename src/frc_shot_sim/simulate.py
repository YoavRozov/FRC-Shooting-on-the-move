"""Run a sweep on the GPU and save every scoring shot.

Usage: python -m frc_shot_sim.simulate [output_file]
"""
import os
import sys
import time
from dataclasses import dataclass

import h5py
import numpy as np
import warp as wp
from tqdm import tqdm

from .config import DATASET_COLUMNS
from .kernel import simulate_shots
from .score_shots import process_and_score_dataset
from .sweep import Sweep

TIME_STEP = 0.005
MAXIMUM_STEPS = 600
BATCH_SIZE = 10_000_000
BYTES_PER_SCORING_SHOT = 55  # measured on the default sweep, both tables


class ShotRunner:
    """Simulates slices of a sweep and returns the scoring shots."""

    def __init__(self, sweep, capacity=2_000_000, grid=None):
        self.sweep = sweep
        self.capacity = capacity
        grid = sweep.kernel_grid() if grid is None else grid
        self.dimensions = [len(values) for values in reversed(grid)]
        self.grid = [wp.array(values, dtype=wp.float32) for values in grid]
        self.results = wp.zeros((capacity, len(DATASET_COLUMNS)), dtype=wp.float32)
        self.counter = wp.zeros(1, dtype=wp.int32)

    def run(self, offset, count):
        """Return one row per scoring shot in [offset, offset + count), in no particular order."""
        physics = self.sweep.physics
        self.counter.zero_()
        wp.launch(simulate_shots, dim=count, inputs=[
            *self.grid, *self.dimensions, wp.int64(offset),
            physics.drag, physics.magnus, physics.hoop_height, physics.effective_radius,
            TIME_STEP, MAXIMUM_STEPS, self.results, self.counter,
        ])
        found = int(self.counter.numpy()[0])
        if found > self.capacity:
            # Too many hits for the output buffer, so do it in two halves
            half = count // 2
            return np.concatenate([self.run(offset, half), self.run(offset + half, count - half)])
        return self.results[:found].numpy().copy() if found else np.empty((0, len(DATASET_COLUMNS)), np.float32)


def partial_path(output_file):
    return f"{output_file}.partial"


def _simulate_to_file(sweep, partial, progress, batch_size):
    total = sweep.total_shots
    runner = ShotRunner(sweep)
    found = 0
    with h5py.File(partial, "w") as h5file:
        h5file.attrs['sweep'] = sweep.to_json()
        dataset = h5file.create_dataset(
            "valid_shots", shape=(0, len(DATASET_COLUMNS)), maxshape=(None, len(DATASET_COLUMNS)),
            dtype='float32', compression="lzf")
        dataset.attrs['columns'] = DATASET_COLUMNS
        for offset in range(0, total, batch_size):
            count = min(batch_size, total - offset)
            rows = runner.run(offset, count)
            if len(rows):
                dataset.resize(found + len(rows), axis=0)
                dataset[found:] = rows
                found += len(rows)
            if progress:
                progress(offset + count, found)
    return found


def generate_dataset(sweep, output_file, progress=None, batch_size=BATCH_SIZE):
    """Simulate and score a sweep. Returns the number of scoring shots.

    Writes to a .partial file and renames it at the end, so an existing dataset is only
    replaced by a complete one. progress(shots_done, scoring_shots) runs after every batch.
    """
    partial = partial_path(output_file)
    try:
        found = _simulate_to_file(sweep, partial, progress, batch_size)
        if found:
            process_and_score_dataset(partial)
        os.replace(partial, output_file)
    except BaseException:
        if os.path.exists(partial):
            os.remove(partial)
        raise
    return found


@dataclass(frozen=True)
class Estimate:
    shots: int
    scoring_shots: int
    seconds: float
    bytes: int


def estimate(sweep, max_sample=8_000_000):
    """Predict the result of a sweep by simulating an evenly thinned-out version of it."""
    grid = sweep.kernel_grid()
    strides = [1] * len(grid)

    def thin():
        return [values[(min(stride, len(values)) - 1) // 2::stride] for values, stride in zip(grid, strides)]

    while np.prod([len(v) for v in thin()], dtype=np.int64) > max_sample:
        strides[int(np.argmax([len(v) for v in thin()]))] += 1
    sample = thin()
    count = int(np.prod([len(v) for v in sample], dtype=np.int64))
    runner = ShotRunner(sweep, grid=sample)
    runner.run(0, 1)  # compile first, so it isn't timed
    start = time.perf_counter()
    hits = len(runner.run(0, count))
    seconds = time.perf_counter() - start
    scale = sweep.total_shots / count
    scoring = round(hits * scale)
    return Estimate(sweep.total_shots, scoring, seconds * scale, scoring * BYTES_PER_SCORING_SHOT)


def main():
    output_file = sys.argv[1] if len(sys.argv) > 1 else "frc_shots_dataset.h5"
    sweep = Sweep()
    with tqdm(total=sweep.total_shots, unit="shot", unit_scale=True, desc="Simulating") as bar:
        found = generate_dataset(sweep, output_file, lambda done, _: bar.update(done - bar.n))
    print(f"\nGenerated {found:,} scoring shots.\nDataset saved to: {output_file}")


if __name__ == "__main__":
    main()
