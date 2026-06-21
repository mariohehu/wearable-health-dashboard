"""Standalone inference for the trained wearable anomaly detector.

Score new wearable readings without retraining:

    python src/inference.py --data new_readings.csv \
        --model results/supervised_detector.joblib \
        --config results/model_config.json \
        --output results/scored.csv

The input CSV must contain the raw signal columns produced by the generator:
timestamp, heart_rate, hrv_rmssd, spo2, skin_temp, steps, stress_level, sleep_score.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config
from src.features import build_features


def load_detector(model_path: str, config_path: str):
    """Load the saved model and its operating config (threshold + feature list)."""
    model = joblib.load(model_path)
    cfg = json.loads(Path(config_path).read_text())
    return model, cfg


def score_new_data(df: pd.DataFrame, model, threshold: float, config: Config) -> pd.DataFrame:
    """Return the input with `anomaly_score` and `detected_anomaly` columns."""
    X = build_features(df, config)
    prob = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["anomaly_score"] = prob
    out["detected_anomaly"] = (prob >= threshold).astype(int)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Score new wearable data for anomalies")
    p.add_argument("--data", required=True, help="CSV of new readings")
    p.add_argument("--model", default="results/supervised_detector.joblib")
    p.add_argument("--config", default="results/model_config.json")
    p.add_argument("--output", default="results/scored.csv")
    args = p.parse_args()

    model, cfg = load_detector(args.model, args.config)
    df = pd.read_csv(args.data, parse_dates=["timestamp"])
    scored = score_new_data(df, model, cfg["threshold"], Config())
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored)} rows | {int(scored['detected_anomaly'].sum())} anomalies "
          f"flagged (threshold {cfg['threshold']}) -> {args.output}")


if __name__ == "__main__":
    main()
