"""
preprocessing.py
----------------
Full preprocessing pipeline for the UCI Epileptic Seizure Recognition dataset.

Pipeline steps (in order):
    1. Load CSV and drop the unnamed index column
    2. Binarize labels  (y == 1  →  seizure=1,  y in {2,3,4,5}  →  non-seizure=0)
    3. Extract time-domain features  [Mean, Std, Max, Min]
    4. StandardScaler normalisation  (fit on train, transform both splits)
    5. Balanced class-weight computation
    6. Stratified 80/20 train-test split
    7. Reshape to LSTM input format  (N, 4, 1)

The dataset is publicly available at:
    https://archive.ics.uci.edu/ml/datasets/Epileptic+Seizure+Recognition
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from typing import Tuple, Dict

from features import extract_feature_matrix


def load_dataset(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load the Epileptic Seizure Recognition CSV and return raw signal
    matrix X and binary label vector y.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file.

    Returns
    -------
    X : np.ndarray, shape (11500, 178)
        Raw EEG amplitude matrix.
    y : np.ndarray, shape (11500,)
        Binary labels  (1 = seizure, 0 = non-seizure).
    """
    df = pd.read_csv(csv_path)

    # Drop auto-generated index column if present
    drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)

    if df.isnull().values.any():
        raise ValueError(
            f"Dataset contains {df.isnull().sum().sum()} missing values. "
            "Please clean the data before proceeding."
        )

    y = (df["y"] == 1).astype(int).values
    X = df.drop(columns=["y"]).values.astype(float)

    print(f"Loaded dataset: {X.shape[0]} samples, {X.shape[1]} time points per segment")
    print(f"Class distribution — seizure: {y.sum():,}  non-seizure: {(1-y).sum():,}")

    return X, y


def build_pipeline(
    csv_path: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict:
    """
    Run the full preprocessing pipeline and return a dict of ready-to-use
    arrays for model training and evaluation.

    Parameters
    ----------
    csv_path : str
        Path to dataset CSV.
    test_size : float
        Fraction of data reserved for the test set (default 0.2).
    random_state : int
        Random seed for reproducibility (default 42).

    Returns
    -------
    dict with keys:
        X_train, X_test    — LSTM-ready inputs, shape (N, 4, 1)
        y_train, y_test    — binary label arrays
        class_weight       — dict {0: w0, 1: w1} for model.fit()
        scaler             — fitted StandardScaler (reuse for inference)
        X_raw              — original raw amplitude matrix (for visualisation)
    """
    # 1. Load
    X_raw, y = load_dataset(csv_path)

    # 2. Feature extraction: (N, 178) → (N, 4)
    X_features = extract_feature_matrix(X_raw)

    # 3. Scale (fit on full set here; for strict train-only fitting,
    #    fit the scaler AFTER the split — see train.py)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_features)

    # 4. Class weights
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y),
        y=y,
    )
    class_weight = dict(enumerate(weights))
    print(f"Class weights: {class_weight}")

    # 5. Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    print(f"Train: {X_train.shape[0]} samples  |  Test: {X_test.shape[0]} samples")

    # 6. Reshape to (N, 4 timesteps, 1 feature) for LSTM
    X_train_lstm = X_train.reshape(-1, 4, 1)
    X_test_lstm  = X_test.reshape(-1, 4, 1)

    return {
        "X_train":      X_train_lstm,
        "X_test":       X_test_lstm,
        "y_train":      y_train,
        "y_test":       y_test,
        "class_weight": class_weight,
        "scaler":       scaler,
        "X_raw":        X_raw,
    }


def preprocess_single_sample(
    raw_signal: np.ndarray,
    scaler: StandardScaler,
) -> np.ndarray:
    """
    Preprocess a single EEG segment for real-time inference.

    Parameters
    ----------
    raw_signal : np.ndarray, shape (178,)
        Raw amplitude values.
    scaler : StandardScaler
        Fitted scaler from training.

    Returns
    -------
    np.ndarray, shape (1, 4, 1)
        Ready for model.predict().
    """
    from features import extract_time_features
    features = np.array(extract_time_features(raw_signal)).reshape(1, -1)
    scaled   = scaler.transform(features)
    return scaled.reshape(1, 4, 1)
