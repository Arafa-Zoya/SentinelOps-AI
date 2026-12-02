"""
detector.py
===========
Unsupervised anomaly detection for the SentinelOps AI project.

An Isolation Forest is trained on synthetic security events produced by
sentinelops.data_generator. The model never sees the ground-truth label:
it only learns which events are "easy to isolate" (unusual) compared with the
rest of the data.

Model inputs (the ONLY features used)
-------------------------------------
* event_type          (categorical)
* username            (categorical)
* host                (categorical)
* failed_login_count  (numerical)
* is_external_ip      (numerical, 0/1)

Deliberately excluded: label, event_id, timestamp and source_ip.
Excluding label avoids target leakage; the other columns are identifiers
or raw values that would not generalise.

Run the demo from the project root with:
    PYTHONPATH=src python -m sentinelops.detector

All data is synthetic and no network activity is performed.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sentinelops.data_generator import generate_events

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

CATEGORICAL_FEATURES = ["event_type", "username", "host"]
NUMERICAL_FEATURES = ["failed_login_count", "is_external_ip"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

RANDOM_STATE = 42

# Assumed share of anomalies the analyst expects (an operating assumption that
# sets the decision cut-off). It is NOT computed from the label column.
DEFAULT_CONTAMINATION = 0.15


# --------------------------------------------------------------------------- #
# Model construction
# --------------------------------------------------------------------------- #

def build_detector(contamination: float = DEFAULT_CONTAMINATION) -> Pipeline:
    """Create an untrained preprocessing + Isolation Forest pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            # Turn text categories into 0/1 columns; unseen values are ignored
            # instead of raising an error when scoring new events.
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            # Put numeric features on a comparable scale.
            ("numerical", StandardScaler(), NUMERICAL_FEATURES),
        ]
    )
    forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocessor), ("model", forest)])


def _validate_columns(events: pd.DataFrame) -> None:
    """Raise a clear error if a required feature column is missing."""
    missing = [col for col in FEATURE_COLUMNS if col not in events.columns]
    if missing:
        raise ValueError(f"events is missing required columns: {missing}")


def train_detector(
    events: pd.DataFrame,
    contamination: float = DEFAULT_CONTAMINATION,
) -> Pipeline:
    """Fit the pipeline on events using only the approved feature columns."""
    _validate_columns(events)
    detector = build_detector(contamination)
    # label, event_id, timestamp and source_ip are never passed to the model.
    detector.fit(events[FEATURE_COLUMNS])
    return detector


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def detect_anomalies(
    events: pd.DataFrame,
    detector: Pipeline | None = None,
) -> pd.DataFrame:
    """Return a copy of events with anomaly predictions and scores.

    Parameters
    ----------
    events : pandas.DataFrame
        Events containing at least the five feature columns.
    detector : sklearn.pipeline.Pipeline, optional
        A pipeline from train_detector. If omitted, one is trained on
        events itself (unsupervised, so no labels are needed).

    Returns
    -------
    pandas.DataFrame
        Copy of the input with two added columns:
        anomaly_prediction (1 = suspicious/anomaly, 0 = normal) and
        anomaly_score (higher = more anomalous).
    """
    _validate_columns(events)
    if detector is None:
        detector = train_detector(events)

    features = events[FEATURE_COLUMNS]
    result = events.copy()  # never modify the caller's dataframe

    # IsolationForest.predict gives -1 for anomalies and 1 for normal points.
    result["anomaly_prediction"] = (detector.predict(features) == -1).astype(int)
    # score_samples is higher for NORMAL points, so negate it for readability.
    result["anomaly_score"] = -detector.score_samples(features)
    return result


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #

def main() -> None:
    """Generate synthetic events, detect anomalies and print a summary."""
    events = generate_events(n_events=1000, seed=42)
    results = detect_anomalies(events)

    print(f"Total events: {len(results)}")
    print(f"Detected anomalies: {int(results['anomaly_prediction'].sum())}")

    print("\nTop 10 most anomalous events:")
    preview_cols = [
        "event_id",
        "event_type",
        "username",
        "host",
        "failed_login_count",
        "is_external_ip",
        "anomaly_prediction",
        "anomaly_score",
    ]
    top = results.sort_values("anomaly_score", ascending=False).head(10)
    print(top[preview_cols].round({"anomaly_score": 3}).to_string(index=False))

    # The ground-truth label is used ONLY here, after training, to measure the
    # synthetic benchmark. It is never given to the model.
    precision = precision_score(results["label"], results["anomaly_prediction"])
    recall = recall_score(results["label"], results["anomaly_prediction"])
    print(
        "\nSynthetic benchmark (not real-world performance): "
        f"precision={precision:.2f}, recall={recall:.2f}"
    )


if __name__ == "__main__":
    main()