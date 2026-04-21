"""
model.py
--------
Stacked LSTM architecture for EEG-based seizure classification.

Architecture summary
--------------------
    LSTM(64, return_sequences=True, recurrent_dropout=0.2)
    BatchNormalization  →  Dropout(0.25)

    LSTM(32, return_sequences=True, recurrent_dropout=0.2)
    BatchNormalization  →  Dropout(0.25)

    LSTM(16)

    Dense(32, relu, L2=0.001)
    Dense(1, sigmoid)

Total parameters: 33,409

Design rationale
----------------
- Three stacked LSTM layers capture hierarchical temporal dependencies:
    Layer 1 (64 units) — short-range amplitude patterns / ictal spike onset
    Layer 2 (32 units) — mid-level patterns across spike clusters
    Layer 3 (16 units) — compact summary of full temporal trajectory
- Recurrent dropout (0.20) regularises the temporal connections inside each cell
- Standard Dropout (0.25) + BatchNorm prevent overfitting on the 9,200-sample train set
- L2 regularisation on the Dense layer keeps weights bounded
- Adam at lr=0.0003 (conservative) avoids overshooting on a mid-sized dataset
- Balanced class weights + threshold=0.35 maximise seizure sensitivity
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2


def build_lstm_model(input_shape: tuple = (4, 1)) -> tf.keras.Model:
    """
    Build and compile the stacked LSTM model.

    Parameters
    ----------
    input_shape : tuple
        LSTM input shape (timesteps, features). Default (4, 1) matches
        the 4 time-domain features treated as a short sequence.

    Returns
    -------
    tf.keras.Model
        Compiled model ready for model.fit().
    """
    model = Sequential([
        # ── Block 1 ──────────────────────────────────────────────
        LSTM(
            64,
            return_sequences=True,
            input_shape=input_shape,
            recurrent_dropout=0.2,
        ),
        BatchNormalization(),
        Dropout(0.25),

        # ── Block 2 ──────────────────────────────────────────────
        LSTM(
            32,
            return_sequences=True,
            recurrent_dropout=0.2,
        ),
        BatchNormalization(),
        Dropout(0.25),

        # ── Block 3 ──────────────────────────────────────────────
        LSTM(16),

        # ── Classification head ──────────────────────────────────
        Dense(32, activation="relu", kernel_regularizer=l2(0.001)),
        Dense(1,  activation="sigmoid"),
    ], name="eeg_seizure_lstm")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Recall(name="sensitivity"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    return model


def load_model(model_path: str) -> tf.keras.Model:
    """
    Load a previously saved model from disk.

    Parameters
    ----------
    model_path : str
        Path to .h5 or SavedModel directory.

    Returns
    -------
    tf.keras.Model
    """
    return tf.keras.models.load_model(model_path)
