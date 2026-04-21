import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, recall_score

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="EEG Seizure Detector",
    page_icon="🧠",
    layout="wide",
)

st.markdown("""
<style>
  .block-container { padding-top: 2rem; }
  div[data-testid="metric-container"] {
    background: #0f172a;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 12px 16px;
  }
  .seizure-box {
    background: rgba(255,68,68,0.1);
    border: 2px solid #ff4444;
    border-radius: 10px;
    padding: 24px;
    text-align: center;
  }
  .normal-box {
    background: rgba(0,255,136,0.07);
    border: 2px solid #00ff88;
    border-radius: 10px;
    padding: 24px;
    text-align: center;
  }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  LSTM MODEL  —  exact architecture from minipro.py
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="🧠 Training LSTM model on your dataset...")
def build_and_train_lstm(X_train: np.ndarray, y_train: np.ndarray,
                          class_weight: dict):
    """
    Builds and trains the exact LSTM model from minipro.py.
    Cached by Streamlit — trains only ONCE per uploaded file.

    Architecture:
        LSTM(64, return_sequences=True)  → BatchNorm → Dropout(0.25)
        LSTM(32, return_sequences=True)  → BatchNorm → Dropout(0.25)
        LSTM(16)
        Dense(32, relu, l2)
        Dense(1,  sigmoid)

    Input shape: (samples, 4, 1)  ← 4 time-domain features
    """
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.regularizers import l2

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(4, 1),
             recurrent_dropout=0.2),
        BatchNormalization(),
        Dropout(0.25),

        LSTM(32, return_sequences=True, recurrent_dropout=0.2),
        BatchNormalization(),
        Dropout(0.25),

        LSTM(16),

        Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
        Dense(1,  activation='sigmoid'),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Recall(name='sensitivity'),
            tf.keras.metrics.AUC(name='auc'),
        ]
    )

    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.1,
        class_weight=class_weight,
        verbose=0,
    )

    return model, history


# ── Feature extraction  (mirrors minipro.py) ─────────────────
def extract_time_features(signal: np.ndarray) -> list:
    return [np.mean(signal), np.std(signal),
            np.max(signal),  np.min(signal)]


# ── EEG waveform plot ─────────────────────────────────────────
def plot_signal(signal: np.ndarray, is_seizure: bool,
                title: str = "EEG Signal") -> plt.Figure:
    color = "#ff4444" if is_seizure else "#00c9ff"
    fig, ax = plt.subplots(figsize=(10, 2.8))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    ax.plot(signal, color=color, linewidth=1.2)
    ax.fill_between(range(len(signal)), signal, alpha=0.10, color=color)
    ax.axhline(np.mean(signal), color="#facc15", linewidth=0.8,
               linestyle="--", alpha=0.6)
    ax.set_title(title, color="#c8deff", fontsize=10, pad=8)
    ax.set_xlabel("Time (timestamps)", color="#5a7fa0", fontsize=9)
    ax.set_ylabel("Amplitude",          color="#5a7fa0", fontsize=9)
    ax.tick_params(colors="#5a7fa0", labelsize=8)
    for s in ax.spines.values():
        s.set_edgecolor("#1e3a5f")
    ax.grid(axis="y", color="#1e3a5f", linewidth=0.4)
    sig_patch  = mpatches.Patch(color=color,    label="EEG signal")
    mean_line  = plt.Line2D([0],[0], color="#facc15",
                             linestyle="--", label="Mean")
    ax.legend(handles=[sig_patch, mean_line], facecolor="#0d1117",
              labelcolor="#c8deff", fontsize=8, framealpha=0.8)
    plt.tight_layout()
    return fig


# ── Training-curves plot ──────────────────────────────────────
def plot_training_curves(history) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3))
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#5a7fa0", labelsize=8)
        for s in ax.spines.values():
            s.set_edgecolor("#1e3a5f")
        ax.grid(color="#1e3a5f", linewidth=0.4)

    ax1.plot(history.history['loss'],     color="#00c9ff", label="Train")
    ax1.plot(history.history['val_loss'], color="#ff4444", linestyle="--", label="Val")
    ax1.set_title("Loss",     color="#c8deff", fontsize=10)
    ax1.legend(facecolor="#0d1117", labelcolor="#c8deff", fontsize=8)

    ax2.plot(history.history['accuracy'],     color="#00ff88", label="Train")
    ax2.plot(history.history['val_accuracy'], color="#facc15", linestyle="--", label="Val")
    ax2.set_title("Accuracy", color="#c8deff", fontsize=10)
    ax2.legend(facecolor="#0d1117", labelcolor="#c8deff", fontsize=8)

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("# 🧠 EEG Seizure Detection System")
    st.caption("AI-Driven Analysis · Real LSTM Model · Epileptic Seizure Recognition")
with col_h2:
    st.markdown("""
    <div style='text-align:right;font-family:monospace;font-size:11px;
                color:#5a7fa0;margin-top:10px;'>
    LSTM 64→32→16 + Dense(32)<br>
    FEATURES: Mean · Std · Max · Min<br>
    THRESHOLD: 0.35 &nbsp;|&nbsp; EPOCHS: 20
    </div>
    """, unsafe_allow_html=True)

st.divider()


# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📂 Upload Dataset")
    uploaded = st.file_uploader("Epileptic Seizure Recognition CSV", type=["csv"])

    if uploaded:
        df_raw = pd.read_csv(uploaded)
        drop_cols = [c for c in df_raw.columns if c.lower().startswith("unnamed")]
        if drop_cols:
            df_raw.drop(columns=drop_cols, inplace=True)

        st.success(f"✅ **{len(df_raw)}** samples loaded")
        st.divider()

        st.markdown("## 🎯 Select Sample")
        mode = st.radio("Mode", ["Manual", "Random"], horizontal=True)
        if mode == "Random":
            row_idx = int(np.random.randint(0, len(df_raw)))
            st.info(f"Random row: **{row_idx}**")
        else:
            row_idx = st.number_input("Row index", min_value=0,
                                      max_value=len(df_raw)-1,
                                      value=0, step=1)

        st.divider()
        run = st.button("🔍 Run LSTM Analysis",
                        use_container_width=True, type="primary")
    else:
        run = False


# ── No file yet ───────────────────────────────────────────────
if not uploaded:
    st.markdown("""
    <div style='text-align:center;padding:80px 20px;
                color:#5a7fa0;font-family:monospace;'>
        <div style='font-size:64px;margin-bottom:16px;'>🧠</div>
        <div style='font-size:18px;letter-spacing:2px;'>AWAITING INPUT</div>
        <div style='font-size:12px;margin-top:8px;'>
            Upload the Epileptic Seizure Recognition CSV in the sidebar
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ══════════════════════════════════════════════════════════════
#  PREPARE DATA  (feature extraction + scaling — cached)
# ══════════════════════════════════════════════════════════════
signal_cols = [c for c in df_raw.columns if c.lower() != "y"]
X_raw = df_raw[signal_cols].values.astype(float)

y_all = (df_raw["y"] == 1).astype(int).values if "y" in df_raw.columns \
        else np.zeros(len(df_raw), dtype=int)


@st.cache_data
def prepare_features(X_raw_bytes: bytes):
    """Cache keyed on raw bytes so it reruns only when file changes."""
    X = np.frombuffer(X_raw_bytes, dtype=np.float64).reshape(-1, len(signal_cols))
    feats  = np.array([extract_time_features(row) for row in X])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feats)
    return scaled, scaler

X_scaled, scaler = prepare_features(X_raw.tobytes())

# Reshape for LSTM: (N, 4 timesteps, 1 feature)
X_lstm = X_scaled.reshape(-1, 4, 1)

# Class weights
weights = compute_class_weight('balanced',
                               classes=np.unique(y_all), y=y_all)
class_weight_dict = dict(enumerate(weights))

# Train / test split  (same as minipro.py)
X_train, X_test, y_train, y_test = train_test_split(
    X_lstm, y_all, test_size=0.2, random_state=42, stratify=y_all
)


# ══════════════════════════════════════════════════════════════
#  TRAIN LSTM  (cached after first run)
# ══════════════════════════════════════════════════════════════
model, history = build_and_train_lstm(X_train, y_train, class_weight_dict)
st.success("✅ LSTM model trained and ready!")


# ── Model performance summary ─────────────────────────────────
with st.expander("📊 Model Performance & Training Curves", expanded=False):
    y_prob_test = model.predict(X_test, verbose=0).flatten()
    y_pred_test = (y_prob_test > 0.35).astype(int)

    acc  = accuracy_score(y_test, y_pred_test)
    sens = recall_score(y_test, y_pred_test, zero_division=0)
    last = history.history

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy",   f"{acc*100:.1f}%")
    m2.metric("Sensitivity",     f"{sens*100:.1f}%")
    m3.metric("Final Train Loss",f"{last['loss'][-1]:.4f}")
    m4.metric("Final Val Loss",  f"{last['val_loss'][-1]:.4f}")

    fig_curves = plot_training_curves(history)
    st.pyplot(fig_curves, use_container_width=True)
    plt.close()

st.divider()


# ══════════════════════════════════════════════════════════════
#  SELECTED SAMPLE — waveform preview (always visible)
# ══════════════════════════════════════════════════════════════
raw_signal = X_raw[row_idx]

st.markdown(f"### 📈 EEG Waveform — Sample `#{row_idx}`")
fig_preview = plot_signal(raw_signal, False,
                          title=f"Raw EEG Signal — Sample #{row_idx}")
st.pyplot(fig_preview, use_container_width=True)
plt.close()


# ══════════════════════════════════════════════════════════════
#  LSTM INFERENCE ON SELECTED SAMPLE
# ══════════════════════════════════════════════════════════════
if run:
    with st.spinner("Running LSTM inference..."):
        sample_lstm = X_lstm[row_idx].reshape(1, 4, 1)
        prob = float(model.predict(sample_lstm, verbose=0)[0][0])
        pred = 1 if prob > 0.35 else 0          # threshold from minipro.py

    st.divider()
    st.markdown("### 🔬 LSTM Diagnostic Result")

    # Result card
    if pred == 1:
        st.markdown(f"""
        <div class="seizure-box">
            <div style='font-family:monospace;font-size:12px;
                        letter-spacing:3px;color:#ff4444;'>
                ⚡ ALERT — POSITIVE DETECTION
            </div>
            <h2 style='color:#ff6666;margin:8px 0;'>
                Epileptic Seizure Activity Detected
            </h2>
            <div style='font-family:monospace;font-size:14px;color:#ff9999;'>
                Seizure Probability: <strong>{prob*100:.1f}%</strong>
            </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="normal-box">
            <div style='font-family:monospace;font-size:12px;
                        letter-spacing:3px;color:#00ff88;'>
                ✓ CLEAR — NEGATIVE
            </div>
            <h2 style='color:#00dd77;margin:8px 0;'>
                No Seizure Activity Detected
            </h2>
            <div style='font-family:monospace;font-size:14px;color:#88ffcc;'>
                Seizure Probability: <strong>{prob*100:.1f}%</strong>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    st.markdown("**Seizure Probability Score**")
    st.progress(min(prob, 1.0), text=f"{prob*100:.1f}%")

    st.divider()

    # Extracted features
    st.markdown("### 📊 Extracted Features (LSTM Input)")
    feat_vals  = extract_time_features(raw_signal)
    feat_names = ["Mean Amplitude", "Std Deviation", "Peak (Max)", "Trough (Min)"]
    for col, name, val in zip(st.columns(4), feat_names, feat_vals):
        col.metric(name, f"{val:.2f}")

    st.divider()

    # Signal colored by prediction
    st.markdown("### 📈 Signal — Colored by LSTM Prediction")
    label_str = "⚡ SEIZURE DETECTED" if pred == 1 else "✓ NORMAL — NO SEIZURE"
    fig_result = plot_signal(raw_signal, pred == 1,
                             title=f"Sample #{row_idx} — {label_str}")
    st.pyplot(fig_result, use_container_width=True)
    plt.close()

    # Ground-truth comparison
    if "y" in df_raw.columns:
        true_y     = int(df_raw.iloc[row_idx]["y"])
        true_label = "Seizure ⚡" if true_y == 1 \
                     else f"Non-seizure (class {true_y})"
        pred_label = "Seizure ⚡" if pred == 1 else "Normal ✓"
        correct    = (true_y == 1) == (pred == 1)
        if correct:
            st.success(
                f"✅ **Ground Truth:** `y = {true_y}` ({true_label})  "
                f"— Prediction **matches!**"
            )
        else:
            st.warning(
                f"⚠️ **Ground Truth:** `y = {true_y}` ({true_label})  "
                f"— Predicted: **{pred_label}**"
            )

    # Raw data viewer
    with st.expander("🗂️ View Raw Signal Values"):
        st.dataframe(
            pd.DataFrame([raw_signal], columns=signal_cols),
            use_container_width=True,
        )


# ── Footer ────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='padding:12px 18px;background:rgba(255,160,0,0.05);
     border:1px solid rgba(255,160,0,0.2);border-radius:6px;
     font-family:monospace;font-size:11px;color:rgba(255,200,100,0.7);'>
⚠️ <strong>RESEARCH USE ONLY</strong> — Project: "AI-Driven Analysis of EEG Signals 
for Early Detection of Epileptic Seizures." Uses a real LSTM model trained live on 
your dataset. NOT a medical device. Always consult a qualified neurologist.
</div>
""", unsafe_allow_html=True)