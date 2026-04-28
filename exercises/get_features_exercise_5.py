import numpy as np
import scipy
from signal_processing_functions import min_max_normalize


# data shape: (6, size)  i.e. 6 signals (axes) x time samples
# axis order:
#     0: thigh_x
#     1: thigh_y
#     2: thigh_z
#     3: wrist_x
#     4: wrist_y
#     5: wrist_z
#
# Notes:
# - Keep features as 1D outputs per window (a single vector per segment).
# - This code normalizes each feature-group per window for simplicity.


def get_activity_features(data: np.ndarray, size: int, fs: float) -> np.ndarray:
    """Feature extraction scaffold inspired by Logacjov et al., HARTH (2021)."""
    features = []

    # -----------------------------
    # 1) Gravity vs movement split
    # -----------------------------
    gravity = np.zeros((len(data), size))
    movement = np.zeros((len(data), size))

    # Low-pass Butterworth for gravity component (cutoff 1 Hz)
    sos = scipy.signal.butter(4, 1.0, btype="lowpass", fs=fs, output="sos")

    for i in range(len(gravity)):
        gravity[i, :] = scipy.signal.sosfiltfilt(sos, data[i, :])
        movement[i, :] = data[i, :] - gravity[i, :]

    # -----------------------------
    # 2) Derived magnitudes
    # -----------------------------
    thigh_mag = np.linalg.norm(data[0:3, :], axis=0)
    wrist_mag = np.linalg.norm(data[3:6, :], axis=0)
    move_thigh_mag = np.linalg.norm(movement[0:3, :], axis=0)
    move_wrist_mag = np.linalg.norm(movement[3:6, :], axis=0)

    # -----------------------------
    # 3) Chosen feature set (stable 1D)
    # -----------------------------
    # Why these features?
    # - Gravity mean/std captures posture/orientation (lying/sitting/standing).
    # - Movement mean/std captures activity dynamics (walking/jogging/stairs/cycling).
    # - Magnitude + energy capture intensity and are robust to axis rotation.

    # Gravity stats (6 axes) -> 12 features
    features.extend(np.mean(gravity, axis=1).tolist())
    features.extend(np.std(gravity, axis=1).tolist())

    # Movement stats (6 axes) -> 12 features
    features.extend(np.mean(movement, axis=1).tolist())
    features.extend(np.std(movement, axis=1).tolist())

    # Magnitude stats -> 8 features
    features.extend([
        float(np.mean(thigh_mag)), float(np.std(thigh_mag)),
        float(np.mean(wrist_mag)), float(np.std(wrist_mag)),
        float(np.mean(move_thigh_mag)), float(np.std(move_thigh_mag)),
        float(np.mean(move_wrist_mag)), float(np.std(move_wrist_mag)),
    ])

    # Energy (intensity) -> 2 features
    features.extend([
        float(np.mean(move_thigh_mag ** 2)),
        float(np.mean(move_wrist_mag ** 2)),
    ])

    # (Optional) Correlation features (often helps stairs vs walking)
    # If you enable this, it will add 16 more features (15 axis pairs + 1 mag pair).
    # corr = axes_corr(data)
    # features.extend(corr.tolist())

    # -----------------------------
    # 4) Normalization (per feature-group list item)
    # -----------------------------
    # IMPORTANT: min_max_normalize should accept 1D arrays.
    # So we normalize the full feature vector once.
    features = np.array(features, dtype=float)
    features = min_max_normalize(features)
    features = np.nan_to_num(features)

    return features


# If you extract correlation features
def axes_corr(data):
    """
    Compute correlation between all 6 axes and between thigh/wrist magnitudes.
    Assumes data shape is (6, size):
      [thigh_x, thigh_y, thigh_z, wrist_x, wrist_y, wrist_z]
    """
    eps = 1e-8
    corr = []

    # axis-axis correlations (6 choose 2 = 15)
    for i in range(6):
        for j in range(i + 1, 6):
            x = data[i, :]
            y = data[j, :]
            denom = (np.std(x) * np.std(y)) + eps
            corr.append((np.mean(x * y) - np.mean(x) * np.mean(y)) / denom)

    # magnitude correlation (thigh vs wrist) -> +1
    thigh_mag = np.linalg.norm(data[0:3, :], axis=0)
    wrist_mag = np.linalg.norm(data[3:6, :], axis=0)
    denom = (np.std(thigh_mag) * np.std(wrist_mag)) + eps
    corr.append((np.mean(thigh_mag * wrist_mag) - np.mean(thigh_mag) * np.mean(wrist_mag)) / denom)

    return np.array(corr, dtype=float)
