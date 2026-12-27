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

![FRC Shot Lab playground](media/shot_lab.png)

- **Playground:** move the sliders and watch the flight path change. The map shows which exit speeds and hood angles score, and how much error each one allows. It can also find the most forgiving shot for a robot position and speed, and compare the path with one without air.
- **Feasibility map:** see how forgiving the best shot is at every distance and robot speed, for one driving direction, any angle you set with **Manual**, the worst of 5 directions, or the worst of all angles from -180° to 180° in 5° steps. The accuracy sliders say how far off your shooter can be, and the map is calculated for that. On an RTX 3070, one direction takes about 10 seconds, 5 directions about 40, and all angles about 4 minutes. It needs an NVIDIA GPU. Click a square for details.
- **Generate dataset:** choose the ranges, see the expected shots, time and file size, then generate. You can cancel at any time; an existing file is only replaced once the new one is complete.
- **Explore dataset:** pick a distance, robot speed and direction to list the best shots, and open any of them in the Playground.

In the 3D view, drag to rotate, scroll to zoom, and double-click to reset.

### How the Playground finds a shot

Nothing is read from a dataset. Every change runs a new simulation:

1. **Start:** the ball keeps the robot's motion, so its velocity is the robot's velocity plus the shooter's. When driving sideways, the turret has to aim to the side to cancel the drift.
2. **Path:** the CPU simulates that one shot to draw it.
3. **Map:** the GPU simulates about 17,000 combinations of exit speed and hood angle for the current turret angle and robot motion.
4. **Most forgiving shot:** the GPU tries about 1.3 million combinations of exit speed, hood and turret. It picks the one that allows the most error in all three at once. Among equals, it takes the one deepest inside the scoring area.

The shooter settings stay where you put them unless **Keep finding it as I move the robot** is ticked.

## Command line

```
python -m frc_shot_sim.simulate ../frc_shots_dataset_fixed.h5
python scripts/visualize_results.py
```

The first command runs and scores the full sweep, which takes about 3 minutes on an RTX 3070. **It replaces the output file if it exists.** The second simulates 10 random shots from that dataset again on the CPU and plots them in 3D.

The dataset is about 520 MB, so it goes in the folder above the repo, where `visualize_results.py` looks for it.

## Use it from Python

```python
from frc_shot_sim.live import allowed_error, best_shot, simulate_path

shot = best_shot(distance=3.0, robot_velocity=1.5, robot_heading=90.0)
print(shot)
print(simulate_path(shot).time_of_flight)
print(allowed_error(shot))  # how far (down, up) each setting alone can be off and still score
```

To generate a dataset with your own ranges, pass a `Sweep` from `frc_shot_sim.sweep` to `generate_dataset` in `frc_shot_sim.simulate`.

## First results

The most forgiving shots from 3 m while driving sideways, and how far each setting alone can be off:

| Robot speed | Exit speed | Hood | Turret | Exit speed error | Hood error | Turret error |
|---|---|---|---|---|---|---|
| 0 m/s | 7.1 m/s | 62° | 0° | -0.38 / +0.40 m/s | -13.5° / +6.0° | ±8.5° |
| 1.5 m/s | 7.2 m/s | 58° | -24° | ±0.36 m/s | -9.7° / +6.8° | -7.5° / +8.0° |
| 3 m/s | 7.7 m/s | 54° | -42° | -0.38 / +0.40 m/s | -7.9° / +5.2° | -6.5° / +6.0° |
| 4.4 m/s | 8.4 m/s | 49° | -54° | -0.38 / +0.44 m/s | -5.6° / +4.4° | -4.8° / +5.2° |

The feasibility map shows the same for every distance and speed, in the worst of 5 driving directions:

![Feasibility map](media/feasibility_map.png)

A value of 1.0 means the best shot still scores with every setting off by the chosen accuracy at once: here 0.1 m/s, 1° of hood and 2° of turret. Slow driving costs little accuracy. The lower right fails because the robot is driving quickly at a hoop that is already close, and the shooter can't cancel that speed within its limits (at least 6 m/s, hood up to 80°, turret up to ±152°).

These numbers depend on the estimated drag and Magnus coefficients.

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
- **Magnus force** from backspin, with the spin axis turning with the turret:
  
  ![Magnus force formula](media/magnus_force.png)

A shot counts if the whole ball stays clear of the rim until its center reaches hoop height, and fits inside the opening there. After that, touching the far side is fine. Flat shots need more room, because they pass low over the near edge.

## Dataset

The HDF5 file has two tables with one row per scoring shot, about 9.5 million in total. `valid_shots` is the simulation output, and `scored_shots` is the same data plus `composite_score`. Column names are stored in each table's `columns` attribute.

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

- Each shot is a single moment: the robot moves at a constant velocity, without accelerating or turning.
- The turret, hood and wheels are assumed to be at their settings already, with no delay before the ball leaves.
- Any touch of the rim on the way in counts as a miss, although a real ball sometimes bounces in. The rim is treated as a thin ring, with nothing else around the hoop to hit.
- Drag and Magnus coefficients are constant, and spin doesn't slow down in flight.
- Flights are cut off at 3 seconds, so very high, slow shots are missing.
- There is no robot-side code yet to look up shots during a match.
