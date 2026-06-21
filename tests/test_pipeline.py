"""Smoke tests for the wearable anomaly-detection pipeline.

Run: pytest -q   (from the project directory)
"""

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.data_generator import generate_wearable_data
from src.features import build_features
from src.anomaly_detector import train_supervised_detector
from src.inference import score_new_data


@pytest.fixture(scope="module")
def data():
    """Small dataset for fast tests."""
    return generate_wearable_data(Config(n_days=10))


@pytest.fixture(scope="module")
def trained(data):
    cfg = Config(n_days=10)
    X = build_features(data, cfg)
    y = data["is_anomaly"].values
    model = train_supervised_detector(X, y, cfg)
    return model, X, y


def test_generation_schema(data):
    expected = {"timestamp", "heart_rate", "hrv_rmssd", "spo2", "skin_temp",
                "steps", "stress_level", "sleep_score", "is_anomaly", "anomaly_type"}
    assert expected.issubset(data.columns)
    assert data["is_anomaly"].isin([0, 1]).all()
    assert data["is_anomaly"].sum() > 0  # anomalies were injected
    assert set(data["anomaly_type"].unique()) <= {"none", "tachycardia", "desaturation", "fever", "stress"}


def test_features_clean(data):
    X = build_features(data, Config(n_days=10))
    assert len(X) == len(data)
    assert np.isfinite(X.to_numpy()).all()  # no NaN / inf (causal features)
    assert X.shape[1] > 20  # rich feature set


def test_supervised_outputs_probabilities(trained):
    model, X, y = trained
    prob = model.predict_proba(X)[:, 1]
    assert prob.shape == (len(X),)
    assert ((prob >= 0.0) & (prob <= 1.0)).all()


def test_supervised_learns_signal(trained):
    """On training data the model should separate classes well above chance."""
    from sklearn.metrics import roc_auc_score
    model, X, y = trained
    auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
    assert auc > 0.85


def test_inference_roundtrip(trained, tmp_path):
    import joblib
    model, X, y = trained
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)

    raw = generate_wearable_data(Config(n_days=5))
    scored = score_new_data(raw, loaded, threshold=0.5, config=Config(n_days=5))
    assert "anomaly_score" in scored.columns
    assert "detected_anomaly" in scored.columns
    assert scored["detected_anomaly"].isin([0, 1]).all()
    assert len(scored) == len(raw)
