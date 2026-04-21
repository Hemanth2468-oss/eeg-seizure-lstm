"""
test_features.py
----------------
Unit tests for the feature extraction module.

Run with:
    pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from features import extract_time_features, extract_feature_matrix, FEATURE_NAMES


class TestExtractTimeFeatures:

    def test_returns_list_of_four(self):
        signal = np.random.randn(178)
        result = extract_time_features(signal)
        assert len(result) == 4, "Should return exactly 4 features"

    def test_correct_mean(self):
        signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        features = extract_time_features(signal)
        assert features[0] == pytest.approx(3.0), "Mean should be 3.0"

    def test_correct_std(self):
        signal = np.array([2.0, 2.0, 2.0, 2.0])
        features = extract_time_features(signal)
        assert features[1] == pytest.approx(0.0), "Std of constant signal should be 0"

    def test_correct_max(self):
        signal = np.array([-5.0, 0.0, 10.0, 3.0])
        features = extract_time_features(signal)
        assert features[2] == pytest.approx(10.0), "Max should be 10.0"

    def test_correct_min(self):
        signal = np.array([-5.0, 0.0, 10.0, 3.0])
        features = extract_time_features(signal)
        assert features[3] == pytest.approx(-5.0), "Min should be -5.0"

    def test_seizure_signal_has_large_range(self):
        """Simulated seizure: high amplitude spikes → large (max - min)."""
        seizure_signal = np.random.randn(178) * 300 + 50   # mean ~50, large spread
        normal_signal  = np.random.randn(178) * 10          # mean ~0, small spread

        seizure_feats = extract_time_features(seizure_signal)
        normal_feats  = extract_time_features(normal_signal)

        seizure_range = seizure_feats[2] - seizure_feats[3]  # max - min
        normal_range  = normal_feats[2]  - normal_feats[3]

        assert seizure_range > normal_range, (
            "Seizure signal should have larger amplitude range than normal"
        )


class TestExtractFeatureMatrix:

    def test_output_shape(self):
        X = np.random.randn(100, 178)
        result = extract_feature_matrix(X)
        assert result.shape == (100, 4), "Feature matrix should be (N, 4)"

    def test_feature_names_length(self):
        assert len(FEATURE_NAMES) == 4

    def test_feature_names_correct(self):
        assert FEATURE_NAMES == ["Mean", "Std", "Max", "Min"]

    def test_consistent_with_single_sample(self):
        X = np.random.randn(10, 178)
        matrix = extract_feature_matrix(X)
        for i in range(10):
            single = extract_time_features(X[i])
            np.testing.assert_array_almost_equal(
                matrix[i], single,
                err_msg=f"Row {i} mismatch between matrix and single extraction"
            )
