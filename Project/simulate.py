import sys

import numpy as np
import warp as wp
import h5py
from tqdm import tqdm

from kernel import simulate_shots

from config import DATASET_COLUMNS, DISTANCE_VALUES, DRAG_COEFFICIENT, EFFECTIVE_RADIUS, EXIT_VELOCITY_VALUES, HOOD_ANGLE_VALUES, HOOP_HEIGHT_Z, MAGNUS_COEFFICIENT, ROBOT_HEADING_ANGLE_VALUES, ROBOT_VELOCITY_VALUES, TOTAL_SHOTS, TURRET_ANGLE_VALUES, TOTAL_SHOTS

batch_size = 10_000_000
num_batches = int(np.ceil(TOTAL_SHOTS / batch_size))

print(f"Number of batches: {num_batches}") 


exit_velocity_values_wp = wp.array(EXIT_VELOCITY_VALUES, dtype=wp.float32)
hood_angle_values_wp = wp.array(HOOD_ANGLE_VALUES, dtype=wp.float32)
turret_angle_values_wp = wp.array(TURRET_ANGLE_VALUES, dtype=wp.float32)
distance_values_wp = wp.array(DISTANCE_VALUES, dtype=wp.float32)
robot_velocity_values_wp = wp.array(ROBOT_VELOCITY_VALUES, dtype=wp.float32)
robot_heading_angle_values_wp = wp.array(ROBOT_HEADING_ANGLE_VALUES, dtype=wp.float32)

maximum_valid_per_batch = int(batch_size * 0.20)  # Use only 20% of the batch size to ensure we don't exceed output array bounds due to early stopping

results = wp.zeros(shape=(maximum_valid_per_batch, len(DATASET_COLUMNS)), dtype=wp.float32)
device_counter = wp.zeros(shape=(1,), dtype=wp.int32)

# Usage: python simulate.py [output_file]
output_file_name = sys.argv[1] if len(sys.argv) > 1 else "frc_shots_dataset.h5"

with h5py.File(output_file_name, "w") as h5file:
    dataset = h5file.create_dataset("valid_shots", shape=(0, len(DATASET_COLUMNS)), dtype='float32', maxshape=(None, len(DATASET_COLUMNS)), compression="lzf")

    dataset.attrs['columns'] = DATASET_COLUMNS

    total_valid_shots = 0

    global_offset = 0
    for batch in tqdm(range(num_batches), desc="Processing Batches"):
        global_offset = batch * batch_size
        current_dimension = min(batch_size, TOTAL_SHOTS - global_offset)  # Handle last batch which may be smaller

        device_counter.zero_()  # Reset device counter for this batch

        wp.launch(
            kernel=simulate_shots,
            dim=current_dimension,
            inputs=[
                exit_velocity_values_wp,
                hood_angle_values_wp,
                turret_angle_values_wp,
                distance_values_wp,
                robot_velocity_values_wp,
                robot_heading_angle_values_wp,
                wp.int32(len(ROBOT_HEADING_ANGLE_VALUES)),
                wp.int32(len(ROBOT_VELOCITY_VALUES)),
                wp.int32(len(DISTANCE_VALUES)),
                wp.int32(len(TURRET_ANGLE_VALUES)),
                wp.int32(len(HOOD_ANGLE_VALUES)),
                wp.int32(len(EXIT_VELOCITY_VALUES)),
                wp.int64(global_offset),
                wp.float32(DRAG_COEFFICIENT),
                wp.float32(MAGNUS_COEFFICIENT),
                wp.float32(HOOP_HEIGHT_Z),
                wp.float32(EFFECTIVE_RADIUS),
                wp.float32(0.005),  # time_step
                wp.int32(600),  # maximum_steps
                results,
                device_counter
            ],
        )

        wp.synchronize()  # Ensure the kernel has finished executing before reading results
        valid_count = int(device_counter.numpy()[0])

        if valid_count > 0:
            dataset.resize(total_valid_shots + valid_count, axis=0)
            dataset[total_valid_shots : total_valid_shots + valid_count] = results[:valid_count].numpy()
            total_valid_shots += valid_count

    print(f"\nSimulation Complete. Generated {total_valid_shots:,} valid scoring configurations.")
    print(f"Dataset saved to: {output_file_name}")