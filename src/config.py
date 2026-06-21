from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")

    # Synthetic data generation
    n_days: int = 90
    sampling_rate_minutes: int = 5  # one reading every 5 min

    # Physiological ranges (resting adult)
    hr_mean: float = 72.0
    hr_std: float = 8.0
    hr_min: float = 40.0
    hr_max: float = 200.0

    spo2_mean: float = 97.5
    spo2_std: float = 0.8
    spo2_min: float = 85.0
    spo2_max: float = 100.0

    temp_mean: float = 36.6
    temp_std: float = 0.3
    temp_min: float = 35.0
    temp_max: float = 40.0

    steps_per_hour_mean: float = 250.0
    steps_per_hour_std: float = 150.0

    # Sleep
    sleep_hours_mean: float = 7.0
    sleep_hours_std: float = 1.0
    deep_sleep_fraction: float = 0.20
    rem_sleep_fraction: float = 0.25

    # Anomaly detection
    contamination: float = 0.05  # expected anomaly fraction
    rolling_window: int = 12     # 1 hour at 5-min intervals

    # Alert thresholds
    hr_alert_high: float = 120.0
    hr_alert_low: float = 50.0
    spo2_alert_low: float = 92.0
    temp_alert_high: float = 38.0
    hrv_alert_low: float = 20.0

    # Dashboard
    dash_port: int = 8050
    dash_debug: bool = False
