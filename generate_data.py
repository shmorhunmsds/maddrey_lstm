"""
Generate synthetic program phasing data for LSTM model training.

This script creates synthetic cost phasing data for multiple programs,
simulating how budget is spent over time (cumulative percentage).
"""

import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(123)

# Configuration parameters
N_PROGRAMS = 5
MIN_DURATION = 24
MAX_DURATION = 60
MIN_MONTHLY = 25000
MAX_MONTHLY = 250000
MIN_NOISE = 1000
MAX_NOISE = 10000

def generate_program_data():
    """
    Generate synthetic program cost and phasing data.

    Returns:
        tuple: (programs_dict, phasing_dict, phasing_df, phasing_matrix)
    """
    programs = {}
    durations = np.random.randint(MIN_DURATION, MAX_DURATION + 1, N_PROGRAMS)

    program_names = ['Prog A', 'Prog B', 'Prog C', 'Prog D', 'Prog E']

    # Generate monthly costs for each program
    for i, name in enumerate(program_names):
        duration = durations[i]

        # Generate monthly costs with random variation and noise
        monthly_cost = (
            np.random.uniform(MIN_MONTHLY, MAX_MONTHLY, duration) +
            np.random.uniform(MIN_NOISE, MAX_NOISE, duration)
        )

        # Pad with zeros to max_duration
        padded_cost = np.concatenate([monthly_cost, np.zeros(MAX_DURATION - duration)])
        programs[name] = padded_cost

    # Calculate cumulative phasing (percent spent over time)
    program_phasing = {}
    for name in program_names:
        cumsum = np.cumsum(programs[name])
        max_cumsum = cumsum.max()
        # Avoid division by zero
        phasing = cumsum / max_cumsum if max_cumsum > 0 else cumsum
        program_phasing[name] = phasing

    # Create phasing matrix (60 months x 5 programs)
    phasing_matrix = np.column_stack([program_phasing[name] for name in program_names])

    # Create long-format dataframe for visualization
    phasing_records = []
    for name in program_names:
        for month in range(MAX_DURATION):
            phasing_records.append({
                'Program': name.split()[-1],  # Just the letter
                'Month': month + 1,
                'Percent Spent': round(program_phasing[name][month], 2)
            })

    phasing_df = pd.DataFrame(phasing_records)

    return programs, program_phasing, phasing_df, phasing_matrix


def create_sequences(data, n_steps=10, active_only=False):
    """
    Create input-output sequences for LSTM training.

    Uses all 5 programs (A-E) as input features, and Program E as the target.
    Predicts E at time t+n_steps given all programs at times t to t+n_steps-1.

    Args:
        data: numpy array of shape (time_steps, n_features)
        n_steps: number of time steps to look back
        active_only: if True, only create sequences where target < 1.0 (active spending)

    Returns:
        tuple: (X, y) where X is input sequences and y is target values
    """
    X_list = []
    y_list = []

    n_samples = data.shape[0] - n_steps

    for i in range(n_samples):
        # Input: all 5 programs for n_steps
        X_seq = data[i:i + n_steps, :]
        # Target: Program E (index 4) at time t+n_steps
        y_val = data[i + n_steps, 4]

        # Option 2: Skip sequences where target is already at 100%
        if active_only and y_val >= 1.0:
            continue

        X_list.append(X_seq)
        y_list.append(y_val)

    X = np.array(X_list)  # Shape: (samples, n_steps, 5)
    y = np.array(y_list)  # Shape: (samples,)

    return X, y


def split_train_test(X, y, train_ratio=0.8, random_split=False):
    """
    Split data into training and testing sets.

    Args:
        X: input sequences
        y: target values
        train_ratio: proportion of data to use for training
        random_split: if True, randomly shuffle before splitting (Option 1)

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    n = len(X)
    train_size = int(n * train_ratio)

    if random_split:
        # Option 1: Random split for better test set diversity
        indices = np.arange(n)
        np.random.shuffle(indices)
        train_idx = indices[:train_size]
        test_idx = indices[train_size:]

        X_train = X[train_idx]
        y_train = y[train_idx]
        X_test = X[test_idx]
        y_test = y[test_idx]
    else:
        # Sequential split (original approach)
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_test = X[train_size:]
        y_test = y[train_size:]

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Generate the data
    programs, program_phasing, phasing_df, phasing_matrix = generate_program_data()
    n_steps = 10

    print("=" * 80)
    print("Synthetic Program Phasing Data Generation - Multiple Strategies")
    print("=" * 80)
    print(f"\nNumber of programs: {N_PROGRAMS}")
    print(f"Time horizon: {MAX_DURATION} months")
    print(f"Sequence length (lookback): {n_steps} months")

    # ORIGINAL: Sequential split (for comparison)
    print("\n" + "=" * 80)
    print("ORIGINAL APPROACH: Sequential Split")
    print("=" * 80)
    X, y = create_sequences(phasing_matrix, n_steps=n_steps, active_only=False)
    X_train, X_test, y_train, y_test = split_train_test(X, y, train_ratio=0.8, random_split=False)

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")
    print(f"\nTest set target statistics:")
    print(f"  Mean: {y_test.mean():.4f}, Std: {y_test.std():.4f}")
    print(f"  Min: {y_test.min():.4f}, Max: {y_test.max():.4f}")
    print(f"  Unique values in test: {len(np.unique(y_test))}")

    np.savez('program_data_original.npz',
             phasing_matrix=phasing_matrix,
             X_train=X_train, X_test=X_test,
             y_train=y_train, y_test=y_test,
             n_steps=n_steps)
    print("  ✓ Saved to 'program_data_original.npz'")

    # OPTION 1: Random split
    print("\n" + "=" * 80)
    print("OPTION 1: Random Split (Better Test Diversity)")
    print("=" * 80)
    X, y = create_sequences(phasing_matrix, n_steps=n_steps, active_only=False)
    X_train, X_test, y_train, y_test = split_train_test(X, y, train_ratio=0.8, random_split=True)

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")
    print(f"\nTest set target statistics:")
    print(f"  Mean: {y_test.mean():.4f}, Std: {y_test.std():.4f}")
    print(f"  Min: {y_test.min():.4f}, Max: {y_test.max():.4f}")
    print(f"  Unique values in test: {len(np.unique(y_test))}")

    np.savez('program_data_random.npz',
             phasing_matrix=phasing_matrix,
             X_train=X_train, X_test=X_test,
             y_train=y_train, y_test=y_test,
             n_steps=n_steps)
    print("  ✓ Saved to 'program_data_random.npz'")

    # OPTION 2: Active periods only
    print("\n" + "=" * 80)
    print("OPTION 2: Active Periods Only (Exclude 100% Spent)")
    print("=" * 80)
    X, y = create_sequences(phasing_matrix, n_steps=n_steps, active_only=True)
    X_train, X_test, y_train, y_test = split_train_test(X, y, train_ratio=0.8, random_split=False)

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_test: {X_test.shape}, y_test: {y_test.shape}")
    print(f"\nTest set target statistics:")
    print(f"  Mean: {y_test.mean():.4f}, Std: {y_test.std():.4f}")
    print(f"  Min: {y_test.min():.4f}, Max: {y_test.max():.4f}")
    print(f"  Unique values in test: {len(np.unique(y_test))}")

    np.savez('program_data_active.npz',
             phasing_matrix=phasing_matrix,
             X_train=X_train, X_test=X_test,
             y_train=y_train, y_test=y_test,
             n_steps=n_steps)
    print("  ✓ Saved to 'program_data_active.npz'")

    # Save phasing curves for visualization
    phasing_df.to_csv('program_phasing.csv', index=False)

    print("\n" + "=" * 80)
    print("All datasets generated successfully!")
    print("=" * 80)
