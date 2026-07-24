import numpy as np

BALL_RADIUS = 0.075057  # meters (6 inches)
BALL_CROSS_SECTIONAL_AREA = np.pi * BALL_RADIUS ** 2  # m^2
BALL_MASS = 0.21499   # kg
GRAVITY_ACCELERATION = 9.81
HOOP_HEIGHT_Z = 1.3288 # meters (52 inches)
EFFECTIVE_RADIUS = 0.44748 # meters (17.625 inches) - This is the distance from the center of the hoop to the point where the ball would just clear the rim, accounting for the ball's radius.
AIR_DENSITY = 1.225  # kg/m^3
DRAG_COEFFICIENT = 0.47  # Typical for a sphere

MAGNUS_COEFFICIENT = 0.2  # Placeholder value for Magnus effect TODO: This will need to be tuned based on real-world testing to match observed ball behavior.


# Base Lookup Arrays
EXIT_VELOCITY_VALUES = np.arange(6.0, 20 + 0.15, 0.15, dtype=np.float32)
HOOD_ANGLE_VALUES = np.deg2rad(np.arange(20.0, 80.1, 2, dtype=np.float32))
TURRET_ANGLE_VALUES = np.deg2rad(np.arange(-150.0, 150.1, 4, dtype=np.float32))
DISTANCE_VALUES = np.arange(1.0, 7.1, 0.15, dtype=np.float32)
ROBOT_VELOCITY_VALUES = np.arange(0.0, 4.5, 0.4, dtype=np.float32)
ROBOT_HEADING_ANGLE_VALUES = np.deg2rad(np.arange(-180.0, 180, 5, dtype=np.float32))

TOTAL_SHOTS = (
    len(EXIT_VELOCITY_VALUES) * 
    len(HOOD_ANGLE_VALUES) * 
    len(TURRET_ANGLE_VALUES) * 
    len(DISTANCE_VALUES) * 
    len(ROBOT_VELOCITY_VALUES) * 
    len(ROBOT_HEADING_ANGLE_VALUES)
)

# Dataset Column Definitions for HDF5 Output
DATASET_COLUMNS = [
    'exit_velocity', 'hood_angle', 'turret_angle', 'distance_to_target', 'robot_velocity', 'robot_heading_angle', 
    'time_of_flight', 'crossing_x_coordinate', 'crossing_y_coordinate', 'distance_from_center', 'edge_clearance', 
    'entry_speed', 'entry_velocity_x', 'entry_velocity_y', 'entry_velocity_z', 'entry_angle'
]