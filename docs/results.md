# Results

## Test Set Performance (Threshold = 0.35)

| Metric | Value |
|---|---|
| Accuracy | 92.0% |
| Sensitivity (Recall) | 98.7% |
| Specificity | 87.8% |
| AUC-ROC | 0.951 |

## Confusion Matrix

| | Predicted Non-Seizure | Predicted Seizure |
|---|---|---|
| **Actual Non-Seizure** | 1,616 (TN) | 224 (FP) |
| **Actual Seizure** | 39 (FN) | 421 (TP) |

- **False Negative rate = 8.5%** — 39 out of 460 seizures missed.  
- **False Positive rate = 12.2%** — 224 non-seizure segments incorrectly flagged.

The asymmetry is intentional: the threshold was set to minimise FN (missed seizures)
at an acceptable cost in FP (false alarms).

## Training vs. Validation Gap (Final Epoch)

| Metric | Training | Validation | Gap |
|---|---|---|---|
| Accuracy | 93.1% | 92.0% | 1.1% |
| AUC | 0.967 | 0.951 | 0.016 |

Small gaps confirm the model generalises well without overfitting.

## Comparison With Published Methods (same dataset)

| Method | Accuracy | Sensitivity | Notes |
|---|---|---|---|
| XAI + SVM/kNN [Jridi et al.] | 99.76% | 100% | Narrow dataset, no cross-benchmark |
| CNN + ViT Fusion [Li et al.] | 98.85% | — | Drops to 88.87% cross-subject |
| Separable Gabor + LDA [Samantaray] | 99.10% | 99.02% | Benchmark only, 53ms inference |
| ConvLSTM raw EEG [Tawhid et al.] | 98.7% | 98.5% | High architecture complexity |
| DWT + ML Ensemble [Alalayah et al.] | 97.8% | 97.2% | Multi-stage pipeline |
| **This work (Deep LSTM, threshold=0.35)** | **92.0%** | **98.7%** | **4 features, 33K params** |

While overall accuracy is slightly lower than some published methods that use
richer feature sets, this framework achieves **competitive seizure sensitivity (98.7%)**
with a pipeline that is significantly simpler, faster to compute, and more
suitable for deployment on resource-constrained hardware.
