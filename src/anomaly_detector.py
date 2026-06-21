"""Anomaly detection for wearable health data.

Combines multiple detection methods for robust alerting:
  1. Statistical (z-score on rolling windows)
  2. Isolation Forest (unsupervised ML)
  3. Threshold-based (clinical alert levels)
"""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .config import Config

logger = logging.getLogger(__name__)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """Causal (trailing) rolling z-score — no look-ahead leakage."""
    rolling_mean = series.rolling(window=window, min_periods=1).mean()
    rolling_std = series.rolling(window=window, min_periods=1).std().clip(lower=1e-6)
    return (series - rolling_mean) / rolling_std


def detect_statistical_anomalies(df: pd.DataFrame, config: Config, z_threshold: float = 3.0) -> pd.Series:
    """Detect anomalies via trailing rolling z-scores.

    Each injected anomaly affects a SINGLE signal (tachycardia → HR, desaturation
    → SpO2, fever → temp, stress spike → stress), so a point is flagged when ANY
    signal exceeds the z-threshold. (The previous "2+ signals" rule could never
    fire for single-signal events — the main cause of the old 11% recall.)
    """
    signals = ["heart_rate", "hrv_rmssd", "spo2", "skin_temp", "stress_level"]

    flagged = pd.Series(0, index=df.index)
    for signal in signals:
        if signal not in df.columns:
            continue
        z = _rolling_zscore(df[signal], config.rolling_window).abs()
        flagged |= (z > z_threshold).astype(int)
    return flagged.astype(int)


def train_supervised_detector(X_train, y_train, config: Config):
    """Train a gradient-boosted classifier on labelled anomalies.

    The synthetic stream ships ground-truth labels, so a supervised model
    (with balanced sample weights for the ~7% positive rate) far outperforms
    the unsupervised baselines. Causal features ⇒ deployable in real time.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.utils.class_weight import compute_sample_weight

    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.08,
        max_depth=None,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    sample_weight = compute_sample_weight("balanced", y_train)
    model.fit(X_train, y_train, sample_weight=sample_weight)
    logger.info("Supervised detector trained on %d samples (%d positive).",
                len(y_train), int(np.sum(y_train)))
    return model


def detect_isolation_forest(df: pd.DataFrame, config: Config) -> tuple[pd.Series, np.ndarray]:
    """Detect anomalies using Isolation Forest on multivariate signals."""
    features = ["heart_rate", "hrv_rmssd", "spo2", "skin_temp", "stress_level"]
    existing = [f for f in features if f in df.columns]
    X = df[existing].ffill().fillna(0).values

    # Add rolling statistics as features
    for col in existing:
        rolling_mean = df[col].rolling(config.rolling_window, min_periods=1).mean()
        rolling_std = df[col].rolling(config.rolling_window, min_periods=1).std().fillna(0)
        X = np.column_stack([X, rolling_mean.values, rolling_std.values])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        contamination=config.contamination,
        n_estimators=200,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    predictions = model.fit_predict(X_scaled)
    scores = model.decision_function(X_scaled)

    # -1 = anomaly, 1 = normal → convert to 0/1
    anomalies = (predictions == -1).astype(int)
    logger.info("Isolation Forest: %d anomalies detected (%.1f%%)",
                anomalies.sum(), anomalies.mean() * 100)
    return pd.Series(anomalies, index=df.index), scores


def detect_threshold_alerts(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Generate clinical threshold-based alerts."""
    alerts = []

    if "heart_rate" in df.columns:
        high_hr = df["heart_rate"] > config.hr_alert_high
        low_hr = df["heart_rate"] < config.hr_alert_low
        for idx in df.index[high_hr]:
            alerts.append({
                "timestamp": df.loc[idx, "timestamp"],
                "type": "HIGH_HR",
                "severity": "warning",
                "value": df.loc[idx, "heart_rate"],
                "threshold": config.hr_alert_high,
                "message": f"Heart rate elevated: {df.loc[idx, 'heart_rate']:.0f} bpm",
            })
        for idx in df.index[low_hr]:
            alerts.append({
                "timestamp": df.loc[idx, "timestamp"],
                "type": "LOW_HR",
                "severity": "warning",
                "value": df.loc[idx, "heart_rate"],
                "threshold": config.hr_alert_low,
                "message": f"Heart rate low: {df.loc[idx, 'heart_rate']:.0f} bpm",
            })

    if "spo2" in df.columns:
        low_spo2 = df["spo2"] < config.spo2_alert_low
        for idx in df.index[low_spo2]:
            alerts.append({
                "timestamp": df.loc[idx, "timestamp"],
                "type": "LOW_SPO2",
                "severity": "critical",
                "value": df.loc[idx, "spo2"],
                "threshold": config.spo2_alert_low,
                "message": f"SpO2 critically low: {df.loc[idx, 'spo2']:.1f}%",
            })

    if "skin_temp" in df.columns:
        high_temp = df["skin_temp"] > config.temp_alert_high
        for idx in df.index[high_temp]:
            alerts.append({
                "timestamp": df.loc[idx, "timestamp"],
                "type": "FEVER",
                "severity": "warning",
                "value": df.loc[idx, "skin_temp"],
                "threshold": config.temp_alert_high,
                "message": f"Elevated temperature: {df.loc[idx, 'skin_temp']:.1f} C",
            })

    if "hrv_rmssd" in df.columns:
        low_hrv = df["hrv_rmssd"] < config.hrv_alert_low
        for idx in df.index[low_hrv]:
            alerts.append({
                "timestamp": df.loc[idx, "timestamp"],
                "type": "LOW_HRV",
                "severity": "info",
                "value": df.loc[idx, "hrv_rmssd"],
                "threshold": config.hrv_alert_low,
                "message": f"HRV low: {df.loc[idx, 'hrv_rmssd']:.1f} ms",
            })

    alert_df = pd.DataFrame(alerts)
    if len(alert_df) > 0:
        # Deduplicate: keep only first alert per type per hour
        alert_df["hour"] = pd.to_datetime(alert_df["timestamp"]).dt.floor("h")
        alert_df = alert_df.drop_duplicates(subset=["type", "hour"]).drop(columns=["hour"])
        alert_df = alert_df.sort_values("timestamp", ascending=False)

    logger.info("Threshold alerts: %d total (%d critical)",
                len(alert_df),
                len(alert_df[alert_df["severity"] == "critical"]) if len(alert_df) > 0 else 0)
    return alert_df


def combine_detections(
    df: pd.DataFrame,
    stat_anomalies: pd.Series,
    if_anomalies: pd.Series,
    config: Config,
) -> pd.Series:
    """Combine multiple detection methods via majority voting."""
    threshold_mask = pd.Series(0, index=df.index)
    if "heart_rate" in df.columns:
        threshold_mask |= ((df["heart_rate"] > config.hr_alert_high) |
                          (df["heart_rate"] < config.hr_alert_low)).astype(int)
    if "spo2" in df.columns:
        threshold_mask |= (df["spo2"] < config.spo2_alert_low).astype(int)
    if "skin_temp" in df.columns:
        threshold_mask |= (df["skin_temp"] > config.temp_alert_high).astype(int)

    # Anomaly if detected by 2+ methods
    combined = (stat_anomalies + if_anomalies + threshold_mask) >= 2
    return combined.astype(int)
