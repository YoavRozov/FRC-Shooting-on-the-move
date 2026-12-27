# FRC Shooting on the Move

[![Tests](https://github.com/YoavRozov/FRC-Shooting-on-the-move/actions/workflows/tests.yml/badge.svg)](https://github.com/YoavRozov/FRC-Shooting-on-the-move/actions/workflows/tests.yml)

Finds the shots that score while an FRC robot is moving. It simulates about 8 billion combinations of shooter settings and robot motion on the GPU with [NVIDIA Warp](https://github.com/NVIDIA/warp), then saves and scores every shot that lands in the hoop.

> **Before using this on a robot:** the drag and Magnus coefficients in `src/frc_shot_sim/config.py` are estimates. Tune them against real shots, then regenerate the dataset.

## Install

You need Python 3.11 (the version used in CI) and an NVIDIA GPU. Without a GPU everything still runs, but large datasets are very slow. On Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]" -r gui/requirements.txt
```

| Folder | Contents |
|---|---|
| `src/frc_shot_sim` | The simulator, an installable Python package |
| `gui` | FRC Shot Lab, a desktop app that uses the package but isn't part of it |
| `scripts` | Command-line tools for checking a dataset |
| `tests` | Tests for the package |

## FRC Shot Lab

```
python gui/app.py
```

- **Playground:** move the sliders and watch the flight path change. The map shows which exit speeds and hood angles score, and how much error each one allows. It can also find the most forgiving shot for a robot position and speed, and compare the path with one without air.
- **Generate dataset:** choose the ranges, see the expected shots, time and file size, then generate. You can cancel at any time; an existing file is only replaced once the new one is complete.
- **Explore dataset:** pick a distance, robot speed and direction to list the best shots, and open any of them in the Playground.

In the 3D view, drag to rotate, scroll to zoom, and double-click to reset.

## Command line

```
python -m frc_shot_sim.simulate ../frc_shots_dataset_fixed.h5
python scripts/visualize_results.py
```

The first command runs and scores the full sweep, which takes about 3 minutes on an RTX 3070. **It replaces the output file if it exists.** The second simulates 10 random shots from that dataset again on the CPU and plots them in 3D.

The dataset is about 527 MB, so it goes in the folder above the repo, where `visualize_results.py` looks for it.

## What gets simulated

| Parameter | Range | Step |
|---|---|---|
| Exit velocity | 6 to 20.1 m/s | 0.15 |
| Hood angle | 20° to 80° | 2° |
| Turret angle | -152° to 152° | 4° |
| Distance to target | 1 to 7 m | 0.15 |
| Robot speed | 0 to 4.4 m/s | 0.4 |
| Robot heading | -180° to 175° | 5° |

A turret angle of 0° aims at the target, and a heading of 0° drives toward it. Hood angle is measured from horizontal. Change the default ranges and physical constants in `src/frc_shot_sim/config.py`.

Each flight uses RK4 integration with 5 ms steps, and includes:

- **Gravity**
- **Air drag:**
  
  ![Air drag formula](media/air_drag_force.png)
- **Magnus force** from backspin:
  
  ![Magnus force formula](media/magnus_force.png)

A shot counts if the center of the ball drops through the hoop plane within the effective radius, which leaves room for the ball to clear the rim.

## Dataset

The HDF5 file has two tables with one row per scoring shot, about 9.6 million in total. `valid_shots` is the simulation output, and `scored_shots` is the same data plus `composite_score`. Column names are stored in each table's `columns` attribute.

| Columns | Meaning |
|---|---|
| `exit_velocity`, `hood_angle`, `turret_angle`, `distance_to_target`, `robot_velocity`, `robot_heading_angle` | The shot settings, in m/s, degrees and meters |
| `time_of_flight` | Seconds until the ball reaches the hoop, rounded up to the next 5 ms step |
| `crossing_x_coordinate`, `crossing_y_coordinate`, `distance_from_center`, `edge_clearance` | Where the ball crosses the hoop plane, in meters |
| `entry_speed`, `entry_velocity_x`, `entry_velocity_y`, `entry_velocity_z` | Ball velocity at the hoop, in m/s |
| `entry_angle` | Degrees from horizontal; 90° is straight down |
| `composite_score` | 40% centering, 40% steep entry, 20% low exit velocity |

For example, to get the best shots from about 3 m with the robot standing still:

```python
import h5py

with h5py.File("frc_shots_dataset_fixed.h5") as f:
    table = f["scored_shots"]
    columns = list(table.attrs["columns"])
    shots = table[:]

distance = shots[:, columns.index("distance_to_target")]
speed = shots[:, columns.index("robot_velocity")]
heading = shots[:, columns.index("robot_heading_angle")]
# Heading makes no difference at zero speed, so keep just one
matches = shots[(abs(distance - 3.0) < 0.1) & (speed == 0) & (abs(heading) < 1)]
best = matches[matches[:, columns.index("composite_score")].argsort()[::-1][:5]]
print(best[:, :4])  # exit velocity, hood angle, turret angle, distance
```

## Tests

```
python -m pytest
```

The tests compare the Warp simulation with a separate NumPy one, and check the scoring, dataset and live-view functions. GitHub runs them on every pull request and every push to `main`. Its runners have no GPU, so run the tests on your own GPU too after changing the simulation.

## Known limitations

- Flights are cut off at 3 seconds, so very high, slow shots are missing.
- A few rows are duplicates (30 of about 9.6 million).
- There is no robot-side code yet to look up shots during a match.
