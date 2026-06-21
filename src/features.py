"""Feature engineering for wearable anomaly detection.

All features are CAUSAL (trailing windows only) so the same code works for a
real-time stream and there is no look-ahead leakage between train and test.
"""

import numpy as np
import pandas as pd

from .config import Config

SIGNALS = ["heart_rate", "hrv_rmssd", "spo2", "skin_temp", "stress_level"]


def build_features(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Turn raw multi-signal readings into a model-ready feature matrix.

    Per signal: raw value, trailing rolling mean/std, short-window z-score
    (captures sharp excursions like tachycardia / desaturation), long-window
    deviation (captures slow drifts like fever), and first difference.
    Plus step count and circadian time-of-day encodings.
    """
    short_w = config.rolling_window  # 12 = 1 hour at 5-min sampling
    long_w = max(short_w * 6, (24 * 60) // config.sampling_rate_minutes // 4)  # ~6 h

    feats: dict[str, pd.Series] = {}
    for s in SIGNALS:
        x = df[s].astype(float)
        rmean = x.rolling(short_w, min_periods=1).mean()
        rstd = x.rolling(short_w, min_periods=1).std().fillna(0.0)
        feats[s] = x
        feats[f"{s}_rmean"] = rmean
        feats[f"{s}_rstd"] = rstd
        feats[f"{s}_z"] = (x - rmean) / rstd.clip(lower=1e-6)
        feats[f"{s}_dev_long"] = x - x.rolling(long_w, min_periods=1).median()
        feats[f"{s}_diff"] = x.diff().fillna(0.0)

    feats["steps"] = df["steps"].astype(float)

    # Cross-signal interactions — real events couple signals (tachycardia + low
    # HRV + high stress), whereas isolated spikes are usually noise.
    feats["hr_hrv_ratio"] = df["heart_rate"].astype(float) / (df["hrv_rmssd"].astype(float) + 1e-6)
    feats["stress_x_hr_z"] = feats["stress_level_z"] * feats["heart_rate_z"]
    feats["hr_x_lowspo2_z"] = feats["heart_rate_z"] * (-feats["spo2_z"])
    feats["fever_x_hr"] = feats["skin_temp_dev_long"] * feats["heart_rate_z"]
    # Stress elevated WITHOUT a matching HR rise = mental-stress signature
    # (exercise raises both, so the decoupling isolates the true stress event).
    feats["stress_decoupled"] = feats["stress_level_z"] - feats["heart_rate_z"]

    ts = pd.to_datetime(df["timestamp"])
    hour = ts.dt.hour + ts.dt.minute / 60.0
    feats["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    feats["is_night"] = ((hour >= 23) | (hour < 6)).astype(float)

    X = pd.DataFrame(feats, index=df.index)
    return X.replace([np.inf, -np.inf], 0.0).fillna(0.0)
