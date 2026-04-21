"""
features.py
-----------
Time-domain statistical feature extraction for EEG segments.

Each raw EEG segment (178 amplitude samples) is reduced to 4 statistics
that directly reflect the physiological changes during seizure activity:

    Mean  — captures average amplitude level (shifts upward during ictal activity)
    Std   — captures amplitude variability  (increases during rhythmic ictal oscillations)
    Max   — captures peak spike amplitude   (epileptiform spikes reach extreme highs)
    Min   — captures trough amplitude       (pairs with Max to quantify full excursion range)

These four features are cheap to compute (microseconds per segment), easy
to interpret, and hardware-friendly — suitable for wearable EEG devices.
"""

import numpy as np
from typing import List


FEATURE_NAMES: List[str] = ["Mean", "Std", "Max", "Min"]


def extract_time_features(signal: np.ndarray) -> List[float]:
    """
    Extract 4 time-domain statistics from a single EEG segment.

    Parameters
    ----------
    signal : np.ndarray, shape (n_samples,)
        Raw EEG amplitude values for one segment (typically 178 points).

    Returns
    -------
    list of float
        [mean, std, max, min]
    """
    return [
        float(np.mean(signal)),
        float(np.std(signal)),
        float(np.max(signal)),
        float(np.min(signal)),
    ]


def extract_feature_matrix(X: np.ndarray) -> np.ndarray:
    """
    Extract features for all EEG segments in the dataset.

    Parameters
    ----------
    X : np.ndarray, shape (n_segments, n_timepoints)
        Raw EEG amplitude matrix (e.g. 11500 × 178).

    Returns
    -------
    np.ndarray, shape (n_segments, 4)
        Feature matrix with columns [Mean, Std, Max, Min].
    """
    return np.array([extract_time_features(row) for row in X])
