"""Realistic synthetic wearable health data generator.

Simulates 90 days of continuous physiological monitoring with:
- Circadian rhythms (HR dips at night, rises during activity)
- Sleep cycles (deep/REM/light)
- Activity patterns (step count, exercise sessions)
- Injected anomalies (tachycardia episodes, SpO2 drops, fever)
- Weekend vs weekday patterns
"""

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .config import Config

logger = logging.getLogger(__name__)


def generate_wearable_data(config: Config, seed: int = 42) -> pd.DataFrame:
    """Generate realistic multi-signal wearable health data."""
    rng = np.random.default_rng(seed)

    samples_per_day = (24 * 60) // config.sampling_rate_minutes
    total_samples = config.n_days * samples_per_day
    start_date = datetime(2024, 1, 1)
    timestamps = pd.date_range(
        start=start_date,
        periods=total_samples,
        freq=f"{config.sampling_rate_minutes}min",
    )

    hours = np.array([t.hour + t.minute / 60 for t in timestamps])
    days = np.array([t.dayofweek for t in timestamps])  # 0=Mon, 6=Sun
    day_idx = np.array([(t - start_date).days for t in timestamps])
    is_weekend = (days >= 5).astype(float)

    # ── Heart Rate ──
    # Circadian rhythm: lower at night (2-6 AM), higher during day
    circadian_hr = (
        config.hr_mean
        - 12 * np.cos(2 * np.pi * (hours - 3) / 24)  # nadir at 3 AM
        + 5 * is_weekend  # slightly higher on weekends (more activity)
    )

    # Activity spikes: simulate exercise sessions (random 30-60 min blocks)
    activity_hr = np.zeros(total_samples)
    for d in range(config.n_days):
        if rng.random() > 0.3:  # 70% chance of exercise each day
            exercise_start = d * samples_per_day + rng.integers(
                int(7 * 60 / config.sampling_rate_minutes),
                int(20 * 60 / config.sampling_rate_minutes),
            )
            duration = rng.integers(6, 13)  # 30-60 min
            exercise_end = min(exercise_start + duration, total_samples)
            peak_hr = rng.uniform(130, 170)
            t_range = np.arange(exercise_end - exercise_start)
            # Bell-shaped exercise curve
            activity_hr[exercise_start:exercise_end] = (peak_hr - config.hr_mean) * np.exp(
                -0.5 * ((t_range - len(t_range) / 2) / (len(t_range) / 3)) ** 2
            )

    noise_hr = rng.normal(0, config.hr_std, total_samples)
    heart_rate = np.clip(circadian_hr + activity_hr + noise_hr, config.hr_min, config.hr_max)

    # ── HRV (Heart Rate Variability — RMSSD proxy) ──
    # Inversely correlated with HR, higher at rest
    hrv = np.clip(
        80 - 0.5 * heart_rate + rng.normal(0, 5, total_samples),
        10, 150,
    )

    # ── SpO2 ──
    spo2_base = config.spo2_mean + rng.normal(0, config.spo2_std, total_samples)
    # Slight dips during sleep (normal)
    sleep_mask = ((hours >= 23) | (hours < 6)).astype(float)
    spo2_base -= 0.5 * sleep_mask
    spo2 = np.clip(spo2_base, config.spo2_min, config.spo2_max)

    # ── Skin Temperature ──
    # Circadian: peaks in evening, nadir in early morning
    circadian_temp = config.temp_mean + 0.3 * np.sin(2 * np.pi * (hours - 16) / 24)
    temp = np.clip(
        circadian_temp + rng.normal(0, config.temp_std * 0.3, total_samples),
        config.temp_min, config.temp_max,
    )

    # ── Steps ──
    # Zero during sleep, variable during day
    awake_mask = ((hours >= 7) & (hours < 23)).astype(float)
    steps_raw = np.maximum(
        0,
        rng.normal(config.steps_per_hour_mean, config.steps_per_hour_std, total_samples)
        * awake_mask / (60 / config.sampling_rate_minutes),
    )
    # Add activity bursts (walking meetings, errands)
    steps = np.round(steps_raw).astype(int)

    # ── Sleep Score ──
    # Daily score based on duration + consistency
    sleep_score = np.zeros(total_samples)
    for d in range(config.n_days):
        duration = np.clip(
            rng.normal(config.sleep_hours_mean, config.sleep_hours_std), 4, 10
        )
        deep = rng.uniform(0.15, 0.25)
        rem = rng.uniform(0.20, 0.30)
        score = min(100, max(0,
            50 + 5 * (duration - 7) + 100 * (deep - 0.15) + 80 * (rem - 0.20)
            + rng.normal(0, 5)
        ))
        start_idx = d * samples_per_day
        end_idx = min(start_idx + samples_per_day, total_samples)
        sleep_score[start_idx:end_idx] = score

    # ── Stress Level (estimated from HRV/HR ratio) ──
    stress = np.clip(
        50 + 0.3 * (heart_rate - config.hr_mean) - 0.4 * (hrv - 50) + rng.normal(0, 5, total_samples),
        0, 100,
    )

    # ── Inject Anomalies ──
    # Episode counts scale with the number of days so the anomaly rate (~6-8%)
    # and the number of examples per type stay stable regardless of duration —
    # essential for a supervised detector with a temporal train/test split.
    anomaly_labels = np.zeros(total_samples, dtype=int)
    anomaly_type = np.array(["none"] * total_samples, dtype=object)  # per-type ground truth
    factor = max(1.0, config.n_days / 30.0)

    def _n(low: int, high: int) -> int:
        return max(low, int(round(rng.integers(low, high) * factor)))

    # Tachycardia episodes (sustained high HR at rest)
    for _ in range(_n(3, 7)):
        idx = rng.integers(0, total_samples - 36)
        duration = rng.integers(6, 36)  # 30 min to 3 hours
        heart_rate[idx:idx + duration] += rng.uniform(30, 60)
        anomaly_labels[idx:idx + duration] = 1
        anomaly_type[idx:idx + duration] = "tachycardia"

    # SpO2 desaturation episodes
    for _ in range(_n(2, 5)):
        idx = rng.integers(0, total_samples - 24)
        duration = rng.integers(6, 24)
        spo2[idx:idx + duration] -= rng.uniform(4, 8)
        spo2 = np.clip(spo2, config.spo2_min, config.spo2_max)
        anomaly_labels[idx:idx + duration] = 1
        anomaly_type[idx:idx + duration] = "desaturation"

    # Fever episodes
    for _ in range(_n(1, 3)):
        idx = rng.integers(0, total_samples - 288)
        duration = rng.integers(144, 288)  # 12-24 hours
        fever_curve = rng.uniform(1.0, 2.5) * np.sin(np.linspace(0, np.pi, duration))
        temp[idx:idx + duration] += fever_curve
        anomaly_labels[idx:idx + duration] = 1
        anomaly_type[idx:idx + duration] = "fever"

    # Extreme stress episodes
    for _ in range(_n(2, 5)):
        idx = rng.integers(0, total_samples - 12)
        duration = rng.integers(6, 12)
        stress[idx:idx + duration] += rng.uniform(20, 40)
        stress = np.clip(stress, 0, 100)
        anomaly_labels[idx:idx + duration] = 1
        anomaly_type[idx:idx + duration] = "stress"

    df = pd.DataFrame({
        "timestamp": timestamps,
        "heart_rate": np.round(heart_rate, 1),
        "hrv_rmssd": np.round(hrv, 1),
        "spo2": np.round(spo2, 1),
        "skin_temp": np.round(temp, 2),
        "steps": steps,
        "stress_level": np.round(stress, 1),
        "sleep_score": np.round(sleep_score, 1),
        "is_anomaly": anomaly_labels,
        "anomaly_type": anomaly_type,
    })

    n_anomalies = anomaly_labels.sum()
    logger.info(
        "Generated %d days of data: %d samples, %d anomalous (%.1f%%)",
        config.n_days, total_samples, n_anomalies, n_anomalies / total_samples * 100,
    )
    return df
