# LSTM Model for Program Phasing Prediction

This project implements an LSTM (Long Short-Term Memory) neural network to predict program cost phasing based on historical synthetic data. The model was converted from R to Python and uses TensorFlow/Keras.

## Overview

The model predicts **Program E's phasing** (cumulative percent spent) at time `t+10` based on 10 months of historical phasing data from all five programs (A-E).

### Key Features
- Synthetic data generation mimicking real-world program cost phasing
- LSTM architecture for time series prediction
- Comprehensive model validation and visualization
- Works with TensorFlow Metal (GPU acceleration on Mac)

## Project Structure

```
maddrey_lstm/
├── generate_data.py          # Generate synthetic program phasing data
├── lstm_model.ipynb           # Jupyter notebook with full LSTM implementation
├── requirements.txt           # Python dependencies
├── program_data.npz          # Generated: Training and test data (numpy arrays)
├── program_phasing.csv       # Generated: Phasing data for visualization
└── README.md                 # This file
```

## Installation

### Prerequisites
- Python 3.9+
- Conda (Anaconda or Miniconda)
- For Mac with Apple Silicon: tensorflow-metal for GPU acceleration

### Setup

1. **Create and activate the conda environment:**
   ```bash
   conda create -n tfmetal python=3.9
   conda activate tfmetal
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   For Mac with Apple Silicon (M1/M2/M3):
   ```bash
   pip install tensorflow tensorflow-metal
   ```

## Usage

### 1. Generate Synthetic Data

Run the data generation script to create synthetic program phasing data:

```bash
python generate_data.py
```

This will create:
- `program_data.npz` - Training and test datasets
- `program_phasing.csv` - Phasing curves for all programs

**Output:**
- 5 synthetic programs (A-E)
- 60 months of phasing data per program
- 50 sequences (10-step lookback) split into 40 train / 10 test

### 2. Train and Validate the LSTM Model

Open and run the Jupyter notebook:

```bash
jupyter notebook lstm_model.ipynb
```

The notebook contains:
1. **Data Loading & Exploration** - Visualize phasing curves
2. **Model Building** - LSTM architecture (64 units → Dense 32 → Output 1)
3. **Training** - 30 epochs with validation split
4. **Validation** - MSE, MAE, R² metrics
5. **Visualizations** - Training history, predictions vs actuals, residuals

### 3. Results

Expected model performance:
- **R² > 0.95** on test set
- **MAE < 0.05** (predicting percentages 0-1)
- Strong correlation between predicted and actual values

## Model Architecture

```
Input: (10 time steps, 5 features)
  ↓
LSTM Layer: 64 units
  ↓
Dense Layer: 32 units (ReLU)
  ↓
Output Layer: 1 unit (linear)
```

**Training Configuration:**
- Optimizer: Adam
- Loss: Mean Squared Error (MSE)
- Batch size: 8
- Epochs: 30
- Validation split: 20%

## Data Description

### Synthetic Data Generation
- **Programs:** 5 programs (A, B, C, D, E)
- **Duration:** Random between 24-60 months per program
- **Monthly Cost:** Random between $25,000-$250,000 with noise
- **Phasing:** Cumulative percent spent calculated over time

### Prediction Task
- **Input:** 10 consecutive months of phasing data for all 5 programs
- **Output:** Program E's phasing value at month 11
- **Features:** All 5 programs (A, B, C, D, E)
- **Target:** Program E only

## Differences from Original R Code

The Python implementation maintains the same logic as the R code with these improvements:

1. **Better code organization** - Separate data generation from modeling
2. **Enhanced visualizations** - More comprehensive plots using matplotlib/seaborn
3. **Additional metrics** - R², residual analysis, and detailed performance metrics
4. **Jupyter notebook format** - Interactive exploration and documentation
5. **TensorFlow/Keras** - Modern deep learning framework with GPU support

## Validation Checks

The notebook includes multiple validation steps:
- Training vs validation loss curves
- Predictions vs actuals scatter plots
- Residual analysis
- Time series prediction visualization
- Statistical metrics (MSE, MAE, R²)

## Notes

- The R code had a minor inconsistency on line 83 (`input_shape = c(n_steps, 4)`) but used 5 features. The Python version correctly uses `input_shape=(10, 5)`.
- The model uses all 5 programs as input features but predicts only Program E.
- Random seed is set to 123 for reproducibility (matching the R code).

## Troubleshooting

**Issue: "No module named tensorflow"**
- Solution: Make sure you've activated the tfmetal environment and installed requirements

**Issue: Jupyter not found**
- Solution: `pip install jupyter` in your conda environment

**Issue: Poor model performance**
- Solution: The synthetic data is random - try regenerating with `python generate_data.py`

## Next Steps

Potential enhancements:
1. Hyperparameter tuning (LSTM units, layers, learning rate)
2. Use real program data instead of synthetic
3. Predict multiple time steps ahead
4. Add attention mechanisms
5. Ensemble methods for improved predictions

## License

MIT License - Feel free to use and modify as needed.
