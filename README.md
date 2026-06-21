# Wearable Health Dashboard

**Interactive health monitoring dashboard with multi-method anomaly detection for wearable device data.**

## Overview

This project implements a complete health monitoring pipeline that processes continuous physiological data from wearable devices, detects anomalies using multiple complementary methods, and presents the results in an interactive Plotly Dash dashboard with real-time vital sign cards, time series exploration, and clinical alerts.

## Dashboard Preview

The dashboard includes:
- **Vital sign cards** with real-time status indicators (normal / warning / critical)
- **Interactive time series** for heart rate, SpO2, temperature, HRV, and stress
- **Activity & sleep tracking** with daily step counts and sleep quality scores
- **Analytics** with circadian pattern heatmaps and vital sign correlations
- **Alert log + anomaly explorer**: filter detected anomalies by type, inspect model confidence, export to CSV

## Results (held-out test set)

A **supervised** gradient-boosted detector is benchmarked against unsupervised
baselines on a temporal hold-out (last 30% of the timeline, never seen during
training or threshold tuning):

| Method | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|--------|-----------|--------|-----|---------|--------|
| Statistical (z-score) | 1.00 | 0.00 | 0.01 | — | — |
| Isolation Forest | 0.30 | 0.30 | 0.30 | 0.91 | 0.30 |
| Combined (2+ vote) | 0.42 | 0.20 | 0.27 | — | — |
| **Supervised (HistGradientBoosting)** | **0.99** | **0.87** | **0.93** | **0.99** | **0.96** |

> The injected anomalies are labelled, so a supervised model — given engineered
> causal features — dramatically outperforms unsupervised detection (F1 0.92 vs
> 0.30). The unsupervised methods are kept as baselines for the realistic
> *no-labels* setting. Scores reflect controlled synthetic data with clear,
> labelled anomaly signatures.

### Recall by anomaly type (supervised, test set)

| Type | Recall |
|------|--------|
| Desaturation | 1.00 |
| Tachycardia | 0.94 |
| Fever | 0.91 |
| **Stress** | **~0.35** |

Stress events are the hard case — short (30–60 min) excursions on a *derived*
signal that already tracks heart rate, so an injected stress spike overlaps with
natural exercise-induced stress. A `stress_decoupled` feature (stress elevated
*without* a matching HR rise) was added and lifted overall F1, but stress recall
stays ~0.35: it is a genuine limit on this signal, surfaced honestly by the
per-type breakdown rather than hidden in the aggregate F1. Permutation importance
(`results/feature_importance.png`) confirms `skin_temp`/`heart_rate` deviation
features dominate (fever & tachycardia), while stress lacks a strong signature.

## Anomaly Detection

**Primary — supervised** (`HistGradientBoostingClassifier`):
- **Causal feature engineering** (`features.py`): per-signal trailing rolling
  mean/std, short-window z-score (sharp excursions), long-window deviation
  (slow drifts like fever), and first differences — no look-ahead leakage.
- **Class-balanced** sample weights for the ~7% positive rate.
- **Threshold tuned** on a validation slice carved from train (not the test set).
- Trained model persisted to `results/supervised_detector.joblib`.

**Unsupervised baselines** (for the no-labels case):

| Method | Approach |
|--------|----------|
| Statistical | Trailing rolling z-score; flags when **any** signal exceeds 3σ |
| Isolation Forest | Unsupervised ML on the multi-signal feature space |
| Threshold | Clinical alert levels (HR > 120, SpO2 < 92, Temp > 38) |

## Signals Monitored

| Signal | Unit | Normal Range | Alert Threshold |
|--------|------|-------------|-----------------|
| Heart Rate | bpm | 60-100 | > 120 or < 50 |
| SpO2 | % | 95-100 | < 92 |
| Skin Temperature | C | 36.1-37.2 | > 38.0 |
| HRV (RMSSD) | ms | 30-100 | < 20 |
| Stress Level | 0-100 | 20-60 | > 70 |
| Steps | count | - | - |
| Sleep Score | 0-100 | 60-90 | < 40 |

## Quick Start

```bash
pip install -r requirements.txt

# Generate data + launch interactive dashboard
python main.py

# Static plots only (no web server)
python main.py --no-dashboard

# Custom data duration
python main.py --days 30

# Custom port
python main.py --port 8080
```

## Project Structure

```
05_wearable_health_dashboard/
├── main.py                  # Entry point
├── requirements.txt
├── src/
│   ├── config.py            # Physiological ranges & thresholds
│   ├── data_generator.py    # Realistic synthetic health data (labelled anomalies)
│   ├── features.py          # Causal feature engineering (+ cross-signal terms)
│   ├── anomaly_detector.py  # Supervised detector + unsupervised baselines
│   ├── inference.py         # Standalone scoring of new data (CLI)
│   └── dashboard.py         # Plotly Dash dashboard (filter/export/confidence)
├── tests/
│   └── test_pipeline.py     # pytest: generation, features, train, inference
├── conftest.py
├── data/
│   └── wearable_data.csv    # Generated dataset
└── results/
    ├── overview.png                   # Multi-signal overview
    ├── daily_summary.png              # Daily aggregates
    ├── method_comparison.png          # F1 by method (supervised vs baselines)
    ├── detection_confusion_matrix.png # Supervised, test set
    ├── pr_curve.png                   # Supervised precision-recall curve
    ├── threshold_analysis.png         # Precision/recall/F1 vs threshold
    ├── feature_importance.png         # Permutation importance (top features)
    ├── detection_report.txt           # Method comparison + per-type recall
    ├── supervised_detector.joblib     # Saved trained model
    ├── model_config.json              # Operating threshold + feature list
    └── summary.txt
```

### Scoring new data

```bash
python src/inference.py --data new_readings.csv \
    --model results/supervised_detector.joblib \
    --config results/model_config.json \
    --output results/scored.csv
```

## Tests

```bash
pip install pytest
pytest -q          # generation schema, feature cleanliness, training, inference roundtrip
```

## Synthetic Data Generator

The data generator produces physiologically realistic signals:

- **Circadian rhythms**: HR dips at 3 AM, temperature peaks in the evening
- **Activity patterns**: Exercise sessions with bell-curve HR response
- **Weekend effects**: Slightly different rest/activity patterns
- **Sleep architecture**: Deep/REM/light sleep with corresponding HRV changes
- **Injected anomalies**: Tachycardia episodes, SpO2 desaturations, fever curves, stress spikes

Anomalies are injected with known labels, enabling evaluation of detection performance.

## Using Real Data

The pipeline supports any CSV with the following columns:
```csv
timestamp, heart_rate, spo2, skin_temp, hrv_rmssd, steps, stress_level, sleep_score
```

Compatible sources:
- **Fitbit API** (export via Google Takeout)
- **Apple Health** (XML export → convert with apple-health-exporter)
- **Garmin Connect** (bulk export)
- **WESAD Dataset** (UCI Machine Learning Repository)

## References

- Liu FT et al. Isolation Forest. ICDM 2008.
- Bent B et al. Investigating sources of inaccuracy in wearable optical heart rate sensors. NPJ Digital Medicine 2020.
- Perez MV et al. Large-Scale Assessment of a Smartwatch to Identify Atrial Fibrillation. NEJM 2019.
