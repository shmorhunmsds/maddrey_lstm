"""
Improved data generation with better train/test split strategy.
This ensures the test set has diverse phasing values.
"""

import numpy as np
import pandas as pd
from generate_data import generate_program_data, create_sequences

# Set random seed for reproducibility
np.random.seed(123)

# Generate the data
programs, program_phasing, phasing_df, phasing_matrix = generate_program_data()

# Create sequences
n_steps = 10
X, y = create_sequences(phasing_matrix, n_steps=n_steps)

print("=" * 60)
print("Improved Train/Test Split Analysis")
print("=" * 60)

# Strategy 1: Random shuffle before split (better for diversity)
n = len(X)
indices = np.arange(n)
np.random.shuffle(indices)

train_size = int(n * 0.8)
train_idx = indices[:train_size]
test_idx = indices[train_size:]

X_train = X[train_idx]
y_train = y[train_idx]
X_test = X[test_idx]
y_test = y[test_idx]

print(f"\nOriginal sequential split:")
print(f"  Test y range: [{y[40:].min():.4f}, {y[40:].max():.4f}]")
print(f"  Test y std: {y[40:].std():.4f}")

print(f"\nImproved random split:")
print(f"  Test y range: [{y_test.min():.4f}, {y_test.max():.4f}]")
print(f"  Test y std: {y_test.std():.4f}")
print(f"  Test y values: {sorted(y_test)}")

# Save with improved split
np.savez('program_data_improved.npz',
         phasing_matrix=phasing_matrix,
         X_train=X_train,
         X_test=X_test,
         y_train=y_train,
         y_test=y_test,
         n_steps=n_steps)

print(f"\n✓ Improved data saved to 'program_data_improved.npz'")
print("=" * 60)
