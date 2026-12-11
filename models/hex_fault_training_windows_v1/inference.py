"""Prediction helper for the locked models; no ROS integration or timing claims.

Load only joblib files you generated/trust. Use source selection's exact preprocessing.
The caller must maintain a causal 100-Hz buffer, validate freshness, and measure runtime.
"""
import joblib
import numpy as np
from train import SIGNALS, FEATURES, calculate_features, predict_bundle


def load_model(path):
    model = joblib.load(path)
    if model["signals"] != SIGNALS or model["features"] != FEATURES:
        raise ValueError("Model feature contract mismatch")
    return model


def predict_latest_window(model, latest_50_samples):
    """Input: 50×12 in SIGNALS order, oldest→newest. Output: six scores, six bits.

    Scores are probabilities for LR/RF, signed decision scores for RBF SVM.
    No forced top-two decoding. Healthy = six zeros. No temporal confirmation here.
    """
    x = calculate_features(np.asarray(latest_50_samples))[None, :]
    score, fault = predict_bundle(model, x)
    return score[0], fault[0]
