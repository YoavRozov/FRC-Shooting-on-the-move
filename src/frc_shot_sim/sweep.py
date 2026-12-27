"""Describes which shots to simulate. Angles are in degrees here; the kernel uses radians."""
import json
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from . import config


@dataclass(frozen=True)
class Axis:
    """Evenly spaced values from start to stop, including stop when it lands on a step."""
    start: float
    stop: float
    step: float

    @classmethod
    def single(cls, value):
        return cls(value, value, 1.0)

    @classmethod
    def from_values(cls, values):
        step = values[1] - values[0] if len(values) > 1 else 1.0
        return cls(*(round(float(v), 4) for v in (values[0], values[-1], step)))

    def __len__(self):
        if self.step <= 0 or self.stop < self.start:
            raise ValueError("An axis needs a positive step and a stop that is not below its start")
        return int((self.stop - self.start) / self.step + 1e-6) + 1

    def values(self):
        return (self.start + self.step * np.arange(len(self))).astype(np.float32)

    def index_of(self, values):
        return np.rint((np.asarray(values, dtype=np.float64) - self.start) / self.step).astype(np.int64)


@dataclass(frozen=True)
class Physics:
    drag: float = config.DRAG_COEFFICIENT
    magnus: float = config.MAGNUS_COEFFICIENT
    hoop_height: float = config.HOOP_HEIGHT_Z
    effective_radius: float = config.EFFECTIVE_RADIUS


@dataclass(frozen=True)
class Sweep:
    """Every combination of these axes is one shot. The defaults come from config.py."""
    exit_velocity: Axis = Axis.from_values(config.EXIT_VELOCITY_VALUES)
    hood_angle: Axis = Axis.from_values(np.degrees(config.HOOD_ANGLE_VALUES))
    turret_angle: Axis = Axis.from_values(np.degrees(config.TURRET_ANGLE_VALUES))
    distance: Axis = Axis.from_values(config.DISTANCE_VALUES)
    robot_velocity: Axis = Axis.from_values(config.ROBOT_VELOCITY_VALUES)
    robot_heading: Axis = Axis.from_values(np.degrees(config.ROBOT_HEADING_ANGLE_VALUES))
    physics: Physics = field(default_factory=Physics)

    @property
    def axes(self):
        return (self.exit_velocity, self.hood_angle, self.turret_angle,
                self.distance, self.robot_velocity, self.robot_heading)

    @property
    def shape(self):
        return tuple(len(axis) for axis in self.axes)

    @property
    def total_shots(self):
        total = 1
        for size in self.shape:
            total *= size
        return total

    def kernel_grid(self):
        """The six value arrays in the order and units the kernel expects."""
        v, hood, turret, distance, robot_v, heading = (axis.values() for axis in self.axes)
        return [v, np.deg2rad(hood), np.deg2rad(turret), distance, robot_v, np.deg2rad(heading)]

    def to_json(self):
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text):
        data = json.loads(text)
        physics = Physics(**data.pop('physics'))
        assert set(data) == {f.name for f in fields(cls)} - {'physics'}
        return cls(**{name: Axis(**axis) for name, axis in data.items()}, physics=physics)
