# 🧠 Deep LSTM-Based Framework for Early Prediction of Epileptic Seizures from EEG Signals

> B.Tech Mini Project · Vardhaman College of Engineering · Department of CSE (AI & ML) · 2025–26

**Authors:** K Hemanth (23881A6634) · K Bharadwaj (23881A6642) · P Vivek Vardhan Reddy (23881A6650)  
**Supervisor:** Dr. Swati Sucharita, Associate Professor

---

## Overview

This project implements a stacked LSTM neural network to automatically detect epileptic seizures from EEG signals. The key design insight is that **sensitivity matters more than overall accuracy** in a clinical context — missing a seizure is far more dangerous than a false alarm. The framework addresses this directly through:

- A **stacked 3-layer LSTM** architecture (64 → 32 → 16 units)
- **Balanced class weights** to handle the 4:1 seizure/non-seizure imbalance
- A **decision threshold of 0.35** (vs. the default 0.5) to maximise seizure recall
- **Four lightweight time-domain features** (Mean, Std, Max, Min) — fast enough for wearable hardware

### Results on the UCI Epileptic Seizure Recognition Dataset

| Metric | Value |
|---|---|
| Accuracy | 92% |
| Sensitivity (Recall) | 98.7% |
| Specificity | 87.8% |
| AUC | 0.951 |

---

## Project Structure

```
eeg-seizure-lstm/
├── src/
│   ├── features.py        # Time-domain feature extraction
│   ├── preprocessing.py   # Data loading, cleaning, splitting, scaling
│   ├── model.py           # LSTM architecture definition
│   └── train.py           # End-to-end training + evaluation script
├── app/
│   └── app.py             # Streamlit web GUI
├── notebooks/
│   └── minipro.py         # Original Colab exploration script
├── models/                # Saved .h5 / .keras model files (git-ignored)
├── data/                  # Place dataset CSV here (git-ignored)
├── tests/
│   └── test_features.py   # Unit tests for feature extraction
├── docs/
│   └── report.pdf         # Project report
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/eeg-seizure-lstm.git
cd eeg-seizure-lstm
pip install -r requirements.txt
```

### 2. Download the dataset

Download the **Epileptic Seizure Recognition** dataset from [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Epileptic+Seizure+Recognition) and place the CSV file at:

```
data/Epileptic Seizure Recognition.csv
```

### 3. Train the model

```bash
python src/train.py --data data/"Epileptic Seizure Recognition.csv" --epochs 20
```

The trained model will be saved to `models/eeg_lstm_model.h5`.

### 4. Run the Streamlit GUI

```bash
streamlit run app/app.py
```

Upload the dataset CSV through the sidebar, then select a sample index and click **Run LSTM Analysis**.

---

## Model Architecture

```
Input: (batch, 4 timesteps, 1 feature)
  ↓
LSTM(64, return_sequences=True, recurrent_dropout=0.2)
BatchNormalization → Dropout(0.25)
  ↓
LSTM(32, return_sequences=True, recurrent_dropout=0.2)
BatchNormalization → Dropout(0.25)
  ↓
LSTM(16)
  ↓
Dense(32, relu, L2=0.001)
  ↓
Dense(1, sigmoid)
  ↓
Decision threshold: 0.35
```

Total parameters: **33,409**

---

## Feature Extraction

Each 178-sample EEG segment is summarised into 4 statistics:

| Feature | Description | Clinical Motivation |
|---|---|---|
| Mean | Average amplitude | Ictal activity shifts DC level |
| Std | Amplitude variability | Seizures produce larger oscillations |
| Max | Peak amplitude | Captures epileptiform spike height |
| Min | Trough amplitude | Captures full voltage excursion range |

---

## ⚠️ Disclaimer

This is a **research prototype** and is **not a certified medical device**. Do not use for clinical diagnosis. Always consult a qualified neurologist for epilepsy assessment.

---

## License

MIT License. See `LICENSE` for details.
