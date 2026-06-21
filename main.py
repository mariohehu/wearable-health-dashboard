#!/usr/bin/env python3
"""Wearable Health Dashboard — End-to-end pipeline.

Generates realistic synthetic wearable data, detects physiological anomalies
with a supervised gradient-boosted model (benchmarked against unsupervised
baselines), and renders dashboard visualizations.

Usage:
    python main.py                 # Generate data + detect + dashboard
    python main.py --no-dashboard  # Generate data + detect + static plots only
    python main.py --days 30       # Generate 30 days of data
    python main.py --port 8080     # Custom dashboard port
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.data_generator import generate_wearable_data
from src.features import build_features
from src.anomaly_detector import (
    detect_statistical_anomalies,
    detect_isolation_forest,
    detect_threshold_alerts,
    combine_detections,
    train_supervised_detector,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("wearable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wearable Health Dashboard")
    parser.add_argument("--no-dashboard", action="store_true", help="Skip dashboard, static plots only")
    parser.add_argument("--days", type=int, default=None, help="Number of days to generate")
    parser.add_argument("--port", type=int, default=8050, help="Dashboard port")
    return parser.parse_args()


def evaluate_methods(methods: dict, y_true: np.ndarray) -> list[dict]:
    """Score every detector on the same held-out test set."""
    from sklearn.metrics import (
        precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score,
    )

    has_both = len(set(y_true.tolist())) > 1
    rows = []
    for name, (pred, score) in methods.items():
        row = {
            "method": name,
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, score) if (score is not None and has_both) else float("nan"),
            "pr_auc": average_precision_score(y_true, score) if (score is not None and has_both) else float("nan"),
        }
        rows.append(row)
        logger.info(
            "%-22s P=%.3f R=%.3f F1=%.3f AUC=%.3f PR-AUC=%.3f",
            name, row["precision"], row["recall"], row["f1"], row["roc_auc"], row["pr_auc"],
        )
    return rows


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick the probability threshold that maximizes F1 on a validation slice."""
    from sklearn.metrics import f1_score

    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def per_type_recall(types_te: np.ndarray, sup_pred: np.ndarray) -> list[dict]:
    """Recall of the supervised detector broken down by anomaly type."""
    rows = []
    for t in ["tachycardia", "desaturation", "fever", "stress"]:
        mask = types_te == t
        support = int(mask.sum())
        rec = float(sup_pred[mask].mean()) if support > 0 else float("nan")
        rows.append({"type": t, "support": support, "recall": rec})
    return rows


def save_detection_results(
    metrics_table: list[dict], y_true: np.ndarray,
    sup_pred: np.ndarray, sup_prob: np.ndarray, config: Config,
    per_type: list[dict] | None = None,
) -> None:
    """Write the method-comparison report, confusion matrix, PR curve, F1 chart."""
    from sklearn.metrics import (
        classification_report, confusion_matrix,
        precision_recall_curve, average_precision_score,
    )
    import seaborn as sns

    rd = config.results_dir
    rd.mkdir(parents=True, exist_ok=True)

    # ── Text report ──
    with open(rd / "detection_report.txt", "w") as f:
        f.write("Wearable Anomaly Detection — Method Comparison (held-out test set)\n")
        f.write("=" * 66 + "\n\n")
        f.write(f"Test samples: {len(y_true)} | anomalies: {int(y_true.sum())} "
                f"({y_true.mean() * 100:.1f}%)\n\n")
        f.write(f"{'Method':<24}{'Prec':>7}{'Recall':>8}{'F1':>7}{'ROC-AUC':>9}{'PR-AUC':>8}\n")
        f.write("-" * 66 + "\n")
        for r in metrics_table:
            auc = f"{r['roc_auc']:.3f}" if not np.isnan(r["roc_auc"]) else "  -  "
            prauc = f"{r['pr_auc']:.3f}" if not np.isnan(r["pr_auc"]) else "  -  "
            f.write(f"{r['method']:<24}{r['precision']:>7.3f}{r['recall']:>8.3f}"
                    f"{r['f1']:>7.3f}{auc:>9}{prauc:>8}\n")
        f.write("\nBest model: Supervised (HistGradientBoosting) — full report below.\n")
        f.write("-" * 66 + "\n")
        f.write(classification_report(y_true, sup_pred, target_names=["Normal", "Anomaly"], zero_division=0))
        if per_type:
            f.write("\nSupervised recall by anomaly type (test set):\n")
            for r in per_type:
                rec = f"{r['recall']:.3f}" if not np.isnan(r["recall"]) else "  -  "
                f.write(f"  {r['type']:<14} recall={rec}  (n={r['support']})\n")
    logger.info("Detection report saved to %s", rd / "detection_report.txt")

    # ── Method comparison bar chart (F1) ──
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [r["method"] for r in metrics_table]
    f1s = [r["f1"] for r in metrics_table]
    colors = ["#95a5a6", "#95a5a6", "#95a5a6", "#2ecc71"]
    bars = ax.bar(names, f1s, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1)
    ax.set_title("Anomaly Detection — F1 by Method (supervised vs unsupervised baselines)")
    for b, v in zip(bars, f1s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(rd / "method_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Confusion matrix (supervised) ──
    cm = confusion_matrix(y_true, sup_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Anomaly"], yticklabels=["Normal", "Anomaly"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Supervised Detector — Confusion Matrix (test)")
    plt.tight_layout()
    fig.savefig(rd / "detection_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── Precision-Recall curve (supervised) ──
    prec, rec, _ = precision_recall_curve(y_true, sup_prob)
    ap = average_precision_score(y_true, sup_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, color="#2ecc71", lw=2, label=f"Supervised (AP={ap:.3f})")
    ax.axhline(y_true.mean(), color="grey", ls="--", lw=1, label=f"baseline ({y_true.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Supervised Detector — Precision-Recall Curve (test)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(rd / "pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray, chosen_thr: float, config: Config) -> None:
    """Precision / recall / F1 vs decision threshold (operating-curve view)."""
    from sklearn.metrics import precision_score, recall_score, f1_score

    ts = np.linspace(0.05, 0.95, 19)
    prec = [precision_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in ts]
    rec = [recall_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in ts]
    f1 = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in ts]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ts, prec, "-o", ms=3, label="Precision", color="#3498db")
    ax.plot(ts, rec, "-o", ms=3, label="Recall", color="#e74c3c")
    ax.plot(ts, f1, "-o", ms=3, label="F1", color="#2ecc71")
    ax.axvline(chosen_thr, color="grey", ls="--", lw=1, label=f"chosen ({chosen_thr:.2f})")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Supervised Detector — Threshold Sensitivity (test)")
    ax.legend(loc="lower center", ncol=2)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(config.results_dir / "threshold_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(model, X_test, y_test, config: Config, top_k: int = 18) -> None:
    """Permutation feature importance (HistGradientBoosting has no native attr)."""
    from sklearn.inspection import permutation_importance

    rng = np.random.RandomState(42)
    n = min(2500, len(X_test))
    idx = rng.choice(len(X_test), size=n, replace=False)
    result = permutation_importance(
        model, X_test.iloc[idx], y_test[idx],
        scoring="average_precision", n_repeats=5, random_state=42, n_jobs=-1,
    )
    order = np.argsort(result.importances_mean)[::-1][:top_k]
    names = [X_test.columns[i] for i in order]
    vals = result.importances_mean[order]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(len(names))[::-1], vals, color="#9b59b6", edgecolor="white")
    ax.set_yticks(range(len(names))[::-1])
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Permutation importance (Δ average precision)")
    ax.set_title(f"Top {top_k} Features — Supervised Detector")
    plt.tight_layout()
    fig.savefig(config.results_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Top features: %s", ", ".join(names[:6]))


def generate_static_plots(df: pd.DataFrame, config: Config) -> None:
    """Multi-signal overview + daily aggregate plots (full timeline)."""
    config.results_dir.mkdir(parents=True, exist_ok=True)
    anomaly_mask = df["detected_anomaly"] == 1

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    axes[0].plot(df["timestamp"], df["heart_rate"], color="#3498db", linewidth=0.5, alpha=0.7)
    if anomaly_mask.any():
        axes[0].scatter(df.loc[anomaly_mask, "timestamp"], df.loc[anomaly_mask, "heart_rate"],
                        c="red", s=5, zorder=5, label="Detected anomaly")
    axes[0].axhline(config.hr_alert_high, color="red", linestyle="--", alpha=0.5)
    axes[0].axhline(config.hr_alert_low, color="orange", linestyle="--", alpha=0.5)
    axes[0].set_ylabel("Heart Rate (bpm)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.2)

    axes[1].plot(df["timestamp"], df["spo2"], color="#2ecc71", linewidth=0.5, alpha=0.7)
    if anomaly_mask.any():
        axes[1].scatter(df.loc[anomaly_mask, "timestamp"], df.loc[anomaly_mask, "spo2"], c="red", s=5, zorder=5)
    axes[1].axhline(config.spo2_alert_low, color="red", linestyle="--", alpha=0.5)
    axes[1].set_ylabel("SpO2 (%)")
    axes[1].grid(True, alpha=0.2)

    axes[2].plot(df["timestamp"], df["skin_temp"], color="#e74c3c", linewidth=0.5, alpha=0.7)
    if anomaly_mask.any():
        axes[2].scatter(df.loc[anomaly_mask, "timestamp"], df.loc[anomaly_mask, "skin_temp"], c="red", s=5, zorder=5)
    axes[2].axhline(config.temp_alert_high, color="red", linestyle="--", alpha=0.5)
    axes[2].set_ylabel("Temperature (C)")
    axes[2].grid(True, alpha=0.2)

    axes[3].plot(df["timestamp"], df["stress_level"], color="#9b59b6", linewidth=0.5, alpha=0.7)
    axes[3].set_ylabel("Stress Level")
    axes[3].set_xlabel("Date")
    axes[3].grid(True, alpha=0.2)

    plt.suptitle(f"{config.n_days}-Day Health Monitoring Overview", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(config.results_dir / "overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    daily = df.set_index("timestamp").resample("D").agg({
        "heart_rate": "mean", "steps": "sum", "sleep_score": "first",
        "stress_level": "mean", "detected_anomaly": "sum",
    }).reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes[0, 0].bar(daily["timestamp"], daily["steps"], color="#2ecc71", alpha=0.8)
    axes[0, 0].set_title("Daily Steps"); axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 1].plot(daily["timestamp"], daily["sleep_score"], "o-", color="#3498db", markersize=3)
    axes[0, 1].set_title("Daily Sleep Score"); axes[0, 1].tick_params(axis="x", rotation=45)
    axes[1, 0].plot(daily["timestamp"], daily["heart_rate"], "o-", color="#e74c3c", markersize=3)
    axes[1, 0].set_title("Daily Average Heart Rate"); axes[1, 0].tick_params(axis="x", rotation=45)
    axes[1, 1].bar(daily["timestamp"], daily["detected_anomaly"], color="#e74c3c", alpha=0.8)
    axes[1, 1].set_title("Daily Detected-Anomaly Count"); axes[1, 1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    fig.savefig(config.results_dir / "daily_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Static plots saved to %s/", config.results_dir)


def main() -> None:
    args = parse_args()
    config = Config(n_days=args.days) if args.days else Config()
    config.results_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Generate data ──
    logger.info("Step 1/4: Generating %d days of wearable health data...", config.n_days)
    df = generate_wearable_data(config)
    config.data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.data_dir / "wearable_data.csv", index=False)

    # ── Step 2: Features, temporal split, train detectors ──
    logger.info("Step 2/4: Building features and training detectors...")
    X = build_features(df, config)
    y = df["is_anomaly"].values
    split = int(0.7 * len(df))
    Xtr, Xte = X.iloc[:split], X.iloc[split:]
    ytr, yte = y[:split], y[split:]
    df_te = df.iloc[split:].copy()
    logger.info("Temporal split — train: %d (%d anom) | test: %d (%d anom)",
                len(ytr), int(ytr.sum()), len(yte), int(yte.sum()))

    # Carve a validation slice from the END of train (temporal) to tune the
    # decision threshold — kept out of model fitting so there is no test leakage.
    n_val = max(1, int(0.2 * len(Xtr)))
    Xfit, yfit = Xtr.iloc[:-n_val], ytr[:-n_val]
    Xval, yval = Xtr.iloc[-n_val:], ytr[-n_val:]
    sup_model = train_supervised_detector(Xfit, yfit, config)
    best_thr = tune_threshold(yval, sup_model.predict_proba(Xval)[:, 1])
    logger.info("Tuned decision threshold (val F1): %.3f", best_thr)
    sup_prob_te = sup_model.predict_proba(Xte)[:, 1]
    sup_pred_te = (sup_prob_te >= best_thr).astype(int)

    # Unsupervised baselines on the same test slice
    stat_te = detect_statistical_anomalies(df_te, config)
    if_te, if_scores_te = detect_isolation_forest(df_te, config)
    combined_te = combine_detections(df_te, stat_te, if_te, config)

    # ── Step 3: Evaluate + compare on the held-out test set ──
    logger.info("Step 3/4: Evaluating detectors on held-out test set...")
    methods = {
        "Statistical (z-score)": (stat_te.values, None),
        "Isolation Forest": (if_te.values, -if_scores_te),
        "Combined (2+ vote)": (combined_te.values, None),
        "Supervised (HGB)": (sup_pred_te, sup_prob_te),
    }
    metrics_table = evaluate_methods(methods, yte)
    pt = per_type_recall(df_te["anomaly_type"].values, sup_pred_te)
    logger.info("Per-type recall: %s", {r["type"]: round(r["recall"], 3) for r in pt})
    save_detection_results(metrics_table, yte, sup_pred_te, sup_prob_te, config, per_type=pt)
    plot_threshold_sweep(yte, sup_prob_te, best_thr, config)
    plot_feature_importance(sup_model, Xte, yte, config)

    # Persist model + operating config (no hidden thresholds — production-ready)
    import json
    import joblib
    joblib.dump(sup_model, config.results_dir / "supervised_detector.joblib")
    with open(config.results_dir / "model_config.json", "w") as f:
        json.dump({
            "threshold": round(best_thr, 4),
            "model_path": "results/supervised_detector.joblib",
            "features": list(X.columns),
        }, f, indent=2)
    logger.info("Saved supervised detector + model_config.json")

    # Supervised predictions across the whole timeline (for visualization)
    full_prob = sup_model.predict_proba(X)[:, 1]
    df["anomaly_score"] = full_prob
    df["detected_anomaly"] = (full_prob >= best_thr).astype(int)

    # ── Step 4: Alerts + visualizations ──
    logger.info("Step 4/4: Generating alerts and visualizations...")
    alerts_df = detect_threshold_alerts(df, config)
    logger.info("Total threshold alerts: %d", len(alerts_df))
    generate_static_plots(df, config)

    sup = next(r for r in metrics_table if r["method"] == "Supervised (HGB)")
    summary = {
        "days_monitored": config.n_days,
        "total_readings": len(df),
        "true_anomaly_rate": f"{y.mean() * 100:.1f}%",
        "supervised_F1": f"{sup['f1']:.3f}",
        "supervised_ROC_AUC": f"{sup['roc_auc']:.3f}",
        "supervised_PR_AUC": f"{sup['pr_auc']:.3f}",
        "threshold_alerts": len(alerts_df),
        "avg_heart_rate": f"{df['heart_rate'].mean():.1f} bpm",
    }
    with open(config.results_dir / "summary.txt", "w") as f:
        f.write("Wearable Health Dashboard — Summary\n")
        f.write("=" * 40 + "\n\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
    logger.info("Summary: %s", summary)

    if not args.no_dashboard:
        logger.info("Launching dashboard on port %d...", args.port)
        from src.dashboard import create_dashboard
        app = create_dashboard(df, alerts_df, config)
        app.run(debug=config.dash_debug, port=args.port)
    else:
        logger.info("Dashboard skipped (--no-dashboard). Static plots saved.")

    logger.info("Done!")


if __name__ == "__main__":
    main()
