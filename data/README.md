# Dataset

This directory should contain the **Epileptic Seizure Recognition** dataset.

The dataset is **not included** in this repository due to its size and licensing.

## Download

1. Visit the UCI ML Repository:  
   https://archive.ics.uci.edu/ml/datasets/Epileptic+Seizure+Recognition

2. Download `Epileptic Seizure Recognition.csv` and place it here, renaming to:

   ```
   data/Epileptic Seizure Recognition.csv
   ```

## Dataset Summary

| Property | Value |
|---|---|
| Source | University of Bonn EEG database |
| Samples | 11,500 |
| Time points per sample | 178 |
| Sampling rate | 173.61 Hz |
| Classes (original) | 5 (1=seizure, 2–5=non-seizure variants) |
| Classes (binarized) | 2 (seizure=1, non-seizure=0) |
| Class imbalance | 4:1 (non-seizure:seizure) |

## Citation

Andrzejak, R.G., Lehnertz, K., Rieke, C., Mormann, F., David, P., and Elger, C.E. (2001).
*Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity.*
Physical Review E, 64(6), 061907.
