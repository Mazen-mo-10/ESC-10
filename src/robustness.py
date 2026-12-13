"""Invented feature #1: the robustness stress test.

A single accuracy number hides how fragile a classifier is.  Here every
clip is degraded the way real recordings fail (background noise, a phone
microphone that cuts high frequencies, a quieter recording, a shifted
start), and the system reports whether the prediction survives each
degradation.  The result is a *stability score*: the fraction of degraded
versions of the clip that still receive the clean prediction.

Nothing about this is pretrained: it is signal processing plus the same
feature extractor and classifier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .config import SEED


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = np.mean(y ** 2) or 1e-12
    noise_power = power / (10 ** (snr_db / 10))
    return y + rng.normal(0.0, np.sqrt(noise_power), size=y.shape).astype(np.float32)


def lowpass(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    sos = butter(6, cutoff_hz / (sr / 2), btype="low", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def gain(y: np.ndarray, db: float) -> np.ndarray:
    return (y * (10 ** (db / 20))).astype(np.float32)


def time_shift(y: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    shift = int(sr * seconds)
    out = np.empty_like(y)
    if shift > 0:
        out[:shift] = 0.0
        out[shift:] = y[:-shift]
    else:
        out[shift:] = 0.0
        out[:shift] = y[-shift:]
    return out


def degradation_conditions(sr: int) -> dict:
    """Name -> function taking a waveform and returning a degraded copy."""
    return {
        "clean": lambda y: y,
        "noise 20 dB SNR": lambda y: add_noise(y, 20, np.random.default_rng(SEED)),
        "noise 10 dB SNR": lambda y: add_noise(y, 10, np.random.default_rng(SEED)),
        "noise 0 dB SNR": lambda y: add_noise(y, 0, np.random.default_rng(SEED)),
        "low-pass 2 kHz": lambda y: lowpass(y, sr, 2000),
        "low-pass 1 kHz": lambda y: lowpass(y, sr, 1000),
        "gain -12 dB": lambda y: gain(y, -12),
        "shift 0.5 s": lambda y: time_shift(y, sr, 0.5),
    }


def stress_test(predict_fn, y: np.ndarray, sr: int) -> pd.DataFrame:
    """Run one clip through every degradation and record the prediction.

    `predict_fn` takes a waveform and returns (label_name, probability).
    """
    from .features import extract_features

    rows = []
    clean_label, clean_conf = predict_fn(y)
    for name, degrade in degradation_conditions(sr).items():
        y_deg = degrade(y)
        label, conf = predict_fn(y_deg)
        rows.append({
            "condition": name,
            "prediction": label,
            "confidence": round(float(conf), 3),
            "same_as_clean": label == clean_label,
        })
    df = pd.DataFrame(rows)
    return df


def stability_score(stress_df: pd.DataFrame) -> float:
    """Share of *degraded* versions that keep the clean prediction."""
    degraded = stress_df[stress_df["condition"] != "clean"]
    return float(degraded["same_as_clean"].mean())
