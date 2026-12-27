"""Read a generated dataset and look up shots for a robot situation."""
import h5py
import numpy as np

from .score_shots import calculate_shot_scores
from .sweep import Physics, Sweep

SETTINGS = ('exit_velocity', 'hood_angle', 'turret_angle',
            'distance_to_target', 'robot_velocity', 'robot_heading_angle')
SITUATION = SETTINGS[3:]
LOADED = SETTINGS + ('time_of_flight', 'distance_from_center', 'entry_angle')
CHUNK = 1_000_000


class ShotTable:
    def __init__(self, columns, physics):
        self.columns = columns
        self.physics = physics
        self.choices = {}
        # Group the rows by situation once, so that lookups don't scan the whole table
        group = np.zeros(len(self), dtype=np.int64)
        for name in SITUATION:
            self.choices[name], index = np.unique(columns[name], return_inverse=True)
            group = group * len(self.choices[name]) + index
        self._order = np.argsort(group, kind='stable')
        self._groups, starts = np.unique(group[self._order], return_index=True)
        self._starts = np.append(starts, len(self))

    def __len__(self):
        return len(self.columns['exit_velocity'])

    @classmethod
    def load(cls, path, progress=None):
        """Load the columns needed for lookups. progress(fraction) runs after every chunk."""
        with h5py.File(path, 'r') as f:
            if 'valid_shots' not in f:
                raise ValueError("This file has no 'valid_shots' table, so it isn't a shot dataset")
            table = f['scored_shots'] if 'scored_shots' in f else f['valid_shots']
            names = [n.decode() if isinstance(n, bytes) else n for n in table.attrs['columns']]
            wanted = LOADED + (('composite_score',) if 'composite_score' in names else ())
            missing = set(wanted) - set(names)
            if missing:
                raise ValueError(f"The dataset is missing columns: {', '.join(sorted(missing))}")
            source = [names.index(n) for n in wanted]
            data = np.empty((len(wanted), len(table)), dtype=np.float32)
            for start in range(0, len(table), CHUNK):
                block = table[start:start + CHUNK]
                data[:, start:start + len(block)] = block[:, source].T
                if progress:
                    progress((start + len(block)) / len(table))
            physics = Sweep.from_json(f.attrs['sweep']).physics if 'sweep' in f.attrs else Physics()
        columns = dict(zip(wanted, data))
        if 'composite_score' not in columns:
            columns['composite_score'] = calculate_shot_scores(
                columns['exit_velocity'], columns['entry_angle'], columns['distance_from_center'])
        return cls(columns, physics)

    def find(self, distance, robot_velocity, robot_heading):
        """All shots for one situation as {column: values}, best score first."""
        group, known = 0, True
        for name, value in zip(SITUATION, (distance, robot_velocity, robot_heading)):
            choices = self.choices[name]
            nearest = int(np.abs(choices - value).argmin()) if len(choices) else 0
            known = known and len(choices) > 0 and abs(choices[nearest] - value) < 1e-3
            group = group * len(choices) + nearest
        position = int(np.searchsorted(self._groups, group))
        if known and position < len(self._groups) and self._groups[position] == group:
            rows = self._order[self._starts[position]:self._starts[position + 1]]
        else:
            rows = np.empty(0, dtype=np.int64)
        rows = rows[np.argsort(-self.columns['composite_score'][rows])]
        return {name: values[rows] for name, values in self.columns.items()}
