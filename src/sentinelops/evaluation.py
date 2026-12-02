"""
evaluation.py
=============
Evaluate the SentinelOps AI Isolation Forest detector on held-out data.

Workflow
--------
1. Generate a TRAINING set (1,000 synthetic events, seed 42).
2. Generate a separate TEST set (1,000 synthetic events, seed 43).
3. Train the Isolation Forest on the training set only.
4. Predict on the test set and compare with the test labels.

The test labels are used ONLY to compute metrics after prediction. They are
never used to train the model.

IMPORTANT: every number produced here is a SYNTHETIC BENCHMARK result. It does
not describe real-world cybersecurity detection performance.

Run from the project root with:
    PYTHONPATH=src python -m sentinelops.evaluation
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from sentinelops.data_generator import generate_events
from sentinelops.detector import detect_anomalies, train_detector

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

TRAIN_SEED = 42
TEST_SEED = 43
N_EVENTS = 1000
CLASS_NAMES = ["Normal", "Suspicious"]
BENCHMARK_NOTE = "Synthetic benchmark - not real-world cybersecurity performance"

# Project root = two levels above src/sentinelops/evaluation.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "confusion_matrix.html"


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #

def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Return accuracy, precision, recall, F1 and the confusion matrix.

    The confusion matrix layout is [[TN, FP], [FN, TP]] with class order
    0 = Normal, 1 = Suspicious.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def plot_confusion_matrix(cm: np.ndarray) -> go.Figure:
    """Build an interactive Plotly heatmap of the confusion matrix."""
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Predicted {name}" for name in CLASS_NAMES],
            y=[f"Actual {name}" for name in CLASS_NAMES],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 22},
            colorscale="Blues",
            showscale=True,
            hovertemplate="%{y}<br>%{x}<br>Events: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix (Test Set)<br><sup>{BENCHMARK_NOTE}</sup>",
        xaxis_title="Predicted class",
        yaxis_title="Actual class",
        yaxis={"autorange": "reversed"},  # Normal on top, like a standard matrix
    )
    return fig


def save_figure(fig: go.Figure, path: Path = REPORT_PATH) -> Path:
    """Save the figure as interactive HTML, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


# --------------------------------------------------------------------------- #
# Main evaluation workflow
# --------------------------------------------------------------------------- #

def run_evaluation() -> dict:
    """Train on seed 42 data, test on seed 43 data, and return the metrics."""
    # 1. Separate synthetic datasets (different seeds -> different events).
    train_events = generate_events(n_events=N_EVENTS, seed=TRAIN_SEED)
    test_events = generate_events(n_events=N_EVENTS, seed=TEST_SEED)

    # 2. Fit the model on the training data only.
    detector = train_detector(train_events)

    # 3. Predict on unseen test data using the already-trained model.
    test_results = detect_anomalies(test_events, detector=detector)

    # 4. Test labels are used here, after prediction, for scoring only.
    metrics = compute_metrics(test_results["label"], test_results["anomaly_prediction"])
    metrics["n_train"] = len(train_events)
    metrics["n_test"] = len(test_events)
    # Keep the test predictions so the classification report uses the same run.
    metrics["y_true"] = test_results["label"]
    metrics["y_pred"] = test_results["anomaly_prediction"]
    return metrics


def print_report(metrics: dict) -> None:
    """Print a readable summary of the evaluation results."""
    cm = metrics["confusion_matrix"]
    tn, fp, fn, tp = cm.ravel()

    print("=" * 62)
    print("SentinelOps AI - Detector Evaluation")
    print(BENCHMARK_NOTE.upper())
    print("=" * 62)
    print(f"Training events: {metrics['n_train']} (seed {TRAIN_SEED})")
    print(f"Test events:     {metrics['n_test']} (seed {TEST_SEED})")
    print()
    print(f"Accuracy : {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall   : {metrics['recall']:.3f}")
    print(f"F1-score : {metrics['f1']:.3f}")
    print()
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(
        cm,
        index=[f"Actual {n}" for n in CLASS_NAMES],
        columns=[f"Predicted {n}" for n in CLASS_NAMES],
    ).to_string())
    print(f"\nTN={tn}  FP={fp}  FN={fn}  TP={tp}")


def print_classification_report(y_true: pd.Series, y_pred: pd.Series) -> None:
    """Print scikit-learn's per-class classification report."""
    print("\nClassification report (synthetic benchmark):")
    print(classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0
    ))


def main() -> None:
    """Run the evaluation, print results and save the confusion-matrix plot."""
    metrics = run_evaluation()

    print_report(metrics)
    print_classification_report(metrics["y_true"], metrics["y_pred"])

    fig = plot_confusion_matrix(metrics["confusion_matrix"])
    saved = save_figure(fig)
    print(f"Interactive confusion matrix saved to: {saved}")


if __name__ == "__main__":
    main()