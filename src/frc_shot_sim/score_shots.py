import sys

import numpy
import h5py
from tqdm import tqdm
from . import config as configuration

# Scoring Weights (Tune these to prioritize different physical behaviors)
# These should sum to 1.0 for a clean 0-100 final score scale
WEIGHT_CENTER_CLEARANCE = 0.40
WEIGHT_ENTRY_ANGLE = 0.40
WEIGHT_LOW_VELOCITY = 0.20

def calculate_shot_scores(
    exit_velocities: numpy.ndarray, 
    entry_angles: numpy.ndarray, 
    distances_from_center: numpy.ndarray
) -> numpy.ndarray:
    """
    Computes a composite score (0 to 100) for a batch of shots.
    Higher scores indicate a mathematically safer, more efficient shot.
    """
    
    # 1. Center Score: Reward shots that pass exactly through the center of the hoop
    # distance_from_center ranges from 0 to EFFECTIVE_RADIUS
    # We normalize this so 0 distance = 1.0 score, EFFECTIVE_RADIUS = 0.0 score
    score_center = (configuration.EFFECTIVE_RADIUS - distances_from_center) / configuration.EFFECTIVE_RADIUS
    score_center = numpy.clip(score_center, 0.0, 1.0)
    
    # 2. Entry Angle Score: Reward shots that drop straight down
    # In our kernel, entry_angle is 90.0 for perfectly vertical, 0.0 for perfectly horizontal
    # We normalize so 90 degrees = 1.0 score, 0 degrees = 0.0 score
    score_angle = entry_angles / 90.0
    score_angle = numpy.clip(score_angle, 0.0, 1.0)
    
    # 3. Exit Velocity Score: Reward lower exit velocities to reduce shooter wear
    # exit_velocity ranges from minimum sweep value to maximum sweep value
    minimum_velocity = configuration.EXIT_VELOCITY_VALUES[0]
    maximum_velocity = configuration.EXIT_VELOCITY_VALUES[-1]
    velocity_range = maximum_velocity - minimum_velocity
    
    score_velocity = (maximum_velocity - exit_velocities) / velocity_range
    score_velocity = numpy.clip(score_velocity, 0.0, 1.0)
    
    # Combine via weighted sum and scale to a 0-100 range
    composite_score = (
        (score_center * WEIGHT_CENTER_CLEARANCE) + 
        (score_angle * WEIGHT_ENTRY_ANGLE) + 
        (score_velocity * WEIGHT_LOW_VELOCITY)
    ) * 100.0
    
    return composite_score

def process_and_score_dataset(file_path: str = "frc_shots_dataset.h5", chunk_size: int = 5_000_000):
    """
    Iterates over the valid shots, computes the score, and saves everything
    into a new dataset within the same file to keep data aligned.
    """
    print(f"Opening dataset: {file_path}")
    
    with h5py.File(file_path, 'a') as hdf5_file:
        if 'valid_shots' not in hdf5_file:
            print("Error: 'valid_shots' dataset not found. Run simulation first.")
            return
            
        input_dataset = hdf5_file['valid_shots']
        total_rows = input_dataset.shape[0]
        total_columns = input_dataset.shape[1]
        
        print(f"Found {total_rows:,} valid shots. Calculating composite scores...")
        
        # Check if we already scored this file to avoid duplicate datasets
        if 'scored_shots' in hdf5_file:
            print("Overwriting existing 'scored_shots' dataset...")
            del hdf5_file['scored_shots']
            
        # Create a new dataset with one extra column for the score
        output_dataset = hdf5_file.create_dataset(
            'scored_shots',
            shape=(total_rows, total_columns + 1),
            dtype='float32',
            compression="lzf"
        )
        
        # Update columns attribute to include the new score
        existing_columns = input_dataset.attrs['columns']
        # Convert from numpy bytes/strings if necessary
        if isinstance(existing_columns[0], bytes):
            existing_columns = [col.decode('utf-8') for col in existing_columns]
        else:
            existing_columns = list(existing_columns)
            
        new_columns = existing_columns + ['composite_score']
        output_dataset.attrs['columns'] = new_columns
        
        # Process in chunks to prevent memory overload on massive datasets
        number_of_chunks = int(numpy.ceil(total_rows / chunk_size))
        
        # Find column indices based on the configuration names
        index_exit_velocity = new_columns.index('exit_velocity')
        index_distance_from_center = new_columns.index('distance_from_center')
        index_entry_angle = new_columns.index('entry_angle')
        
        for chunk_index in tqdm(range(number_of_chunks), desc="Scoring Batches"):
            start_row = chunk_index * chunk_size
            end_row = min(start_row + chunk_size, total_rows)
            
            # Read chunk into system memory
            data_chunk = input_dataset[start_row:end_row, :]
            
            # Extract specific arrays for the scoring function
            chunk_exit_velocities = data_chunk[:, index_exit_velocity]
            chunk_distances_from_center = data_chunk[:, index_distance_from_center]
            chunk_entry_angles = data_chunk[:, index_entry_angle]
            
            # Calculate scores
            chunk_scores = calculate_shot_scores(
                exit_velocities=chunk_exit_velocities,
                entry_angles=chunk_entry_angles,
                distances_from_center=chunk_distances_from_center
            )
            
            # Reshape scores to be a 2D column vector and append it to the data
            chunk_scores_column = chunk_scores.reshape(-1, 1)
            scored_data_chunk = numpy.hstack((data_chunk, chunk_scores_column))
            
            # Write back to the new HDF5 dataset
            output_dataset[start_row:end_row, :] = scored_data_chunk

    print("\nScoring complete. New dataset 'scored_shots' has been saved within the HDF5 file.")
    print("Highest scoring shots now balance center clearance, vertical entry, and low energy expenditure.")

if __name__ == "__main__":
    # Usage: python -m frc_shot_sim.score_shots [dataset_file]
    process_and_score_dataset(*sys.argv[1:2])
