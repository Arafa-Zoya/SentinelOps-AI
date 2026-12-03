import numpy as np
import pandas as pd
import pytest

from sentinelops.data_generator import generate_events
from sentinelops.detector import (
    train_detector,
    detect_anomalies,
    FEATURE_COLUMNS,
)
from sentinelops.incident_engine import (
    score_event,
    severity_from_score,
    investigate_events,
    recommend_action,
)
from sentinelops.response_engine import (
    ResponseEngine,
    ResponseEngineError,
    InvalidDecisionError,
    InvalidTransitionError,
    UnknownIncidentError,
    SIMULATION_LABEL,
)
from sentinelops.evaluation import (
    compute_metrics,
    plot_confusion_matrix,
)


# --------------------------------------------------
# 1. SYNTHETIC DATA GENERATION
# --------------------------------------------------

def test_generate_events_has_expected_columns():
    events = generate_events(n_events=100, seed=42)

    expected = {
        "timestamp", "event_id", "source_ip", "username",
        "host", "event_type", "failed_login_count",
        "is_external_ip", "label",
    }

    assert expected.issubset(events.columns)
    assert len(events) == 100


def test_generate_events_is_reproducible():
    first = generate_events(n_events=100, seed=42)
    second = generate_events(n_events=100, seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_generate_events_has_sequential_ids():
    events = generate_events(n_events=20, seed=42)

    assert events["event_id"].iloc[0] == "EVT-000001"
    assert events["event_id"].iloc[-1] == "EVT-000020"


def test_generate_events_are_time_sorted():
    events = generate_events(n_events=100, seed=42)

    assert events["timestamp"].is_monotonic_increasing


def test_generate_events_rejects_invalid_size():
    with pytest.raises(ValueError):
        generate_events(n_events=0)


def test_generate_events_rejects_invalid_ratio():
    with pytest.raises(ValueError):
        generate_events(n_events=100, suspicious_ratio=1.5)


# --------------------------------------------------
# 2. ANOMALY DETECTION
# --------------------------------------------------

def test_detector_trains_successfully():
    events = generate_events(n_events=200, seed=42)

    detector = train_detector(events)

    assert detector is not None


def test_detector_returns_predictions_and_scores():
    events = generate_events(n_events=200, seed=42)
    detector = train_detector(events)

    results = detect_anomalies(events, detector)

    assert "anomaly_prediction" in results.columns
    assert "anomaly_score" in results.columns
    assert set(results["anomaly_prediction"].unique()).issubset({0, 1})
    assert np.isfinite(results["anomaly_score"]).all()


def test_detector_does_not_modify_input():
    events = generate_events(n_events=100, seed=42)
    original = events.copy(deep=True)

    detect_anomalies(events)

    pd.testing.assert_frame_equal(events, original)


def test_detector_rejects_missing_features():
    events = generate_events(n_events=100, seed=42)
    events = events.drop(columns=[FEATURE_COLUMNS[0]])

    with pytest.raises(ValueError):
        train_detector(events)


# --------------------------------------------------
# 3. INCIDENT INVESTIGATION AND RISK SCORING
# --------------------------------------------------

@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (75, "Critical"),
        (55, "High"),
        (35, "Medium"),
        (0, "Low"),
    ],
)
def test_severity_classification(score, expected):
    assert severity_from_score(score) == expected


def test_score_event_returns_valid_risk_score():
    event = pd.Series({
        "anomaly_score": 0.8,
        "failed_login_count": 20,
        "is_external_ip": 1,
        "event_type": "failed_login",
        "username": "admin.demo",
        "timestamp": pd.Timestamp("2026-12-03 02:00:00"),
    })

    score, factors = score_event(event)

    assert 0 <= score <= 100
    assert isinstance(factors, list)
    assert len(factors) > 0


def test_recommended_action_is_simulation_only():
    action = recommend_action("failed_login", "Critical")

    assert "Simulation only" in action


def test_investigation_returns_expected_columns():
    events = generate_events(n_events=200, seed=42)
    original = events.copy(deep=True)

    incidents = investigate_events(events)

    expected = {
        "incident_id", "severity", "risk_score",
        "anomaly_prediction", "anomaly_score",
        "investigation_summary", "recommended_action",
        "response_status",
    }

    assert expected.issubset(incidents.columns)
    assert incidents["anomaly_prediction"].eq(1).all()
    assert incidents["risk_score"].between(0, 100).all()
    assert incidents["incident_id"].is_unique
    assert incidents["response_status"].eq("Pending Approval").all()

    pd.testing.assert_frame_equal(events, original)


# --------------------------------------------------
# 4. SIMULATED RESPONSE ENGINE AND AUDIT LOG
# --------------------------------------------------

def sample_incident():
    return {
        "incident_id": "INC-TEST-001",
        "severity": "High",
        "event_type": "failed_login",
    }


def test_register_incident():
    engine = ResponseEngine()

    incident_id = engine.register_incident(sample_incident())

    assert incident_id == "INC-TEST-001"
    assert engine.get_status(incident_id) == "Pending Approval"


def test_duplicate_incident_is_rejected():
    engine = ResponseEngine()
    incident = sample_incident()

    engine.register_incident(incident)

    with pytest.raises(ResponseEngineError):
        engine.register_incident(incident)


def test_approve_incident_creates_audit_entries():
    engine = ResponseEngine()
    incident = sample_incident()

    engine.register_incident(incident)
    entries = engine.apply_decision(
        "INC-TEST-001",
        "approve",
        analyst="Test Analyst",
        note="Approved for simulation",
    )

    assert len(entries) > 0
    assert engine.get_status("INC-TEST-001") == "Approved (Simulated)"
    assert all(entry.analyst_decision == "approve" for entry in entries)
    assert all(entry.simulation_status == SIMULATION_LABEL for entry in entries)


def test_reject_incident():
    engine = ResponseEngine()
    engine.register_incident(sample_incident())

    entries = engine.apply_decision("INC-TEST-001", "reject")

    assert len(entries) == 1
    assert engine.get_status("INC-TEST-001") == "Rejected"


def test_resolve_incident():
    engine = ResponseEngine()
    engine.register_incident(sample_incident())

    engine.apply_decision("INC-TEST-001", "approve")
    entries = engine.apply_decision("INC-TEST-001", "resolve")

    assert engine.get_status("INC-TEST-001") == "Resolved"
    assert len(entries) == 1
    assert entries[0].action


def test_invalid_decision_is_rejected():
    engine = ResponseEngine()
    engine.register_incident(sample_incident())

    with pytest.raises(InvalidDecisionError):
        engine.apply_decision("INC-TEST-001", "delete")


def test_cannot_approve_incident_twice():
    engine = ResponseEngine()
    engine.register_incident(sample_incident())

    engine.apply_decision("INC-TEST-001", "approve")

    with pytest.raises(InvalidTransitionError):
        engine.apply_decision("INC-TEST-001", "approve")


def test_unknown_incident_is_rejected():
    engine = ResponseEngine()

    with pytest.raises(UnknownIncidentError):
        engine.get_status("INC-UNKNOWN")


def test_audit_log_dataframe_contains_records():
    engine = ResponseEngine()
    engine.register_incident(sample_incident())
    engine.apply_decision("INC-TEST-001", "reject")

    audit = engine.audit_log_dataframe()

    assert len(audit) == 1
    assert "incident_id" in audit.columns
    assert "timestamp" in audit.columns


# --------------------------------------------------
# 5. MODEL EVALUATION
# --------------------------------------------------

def test_compute_metrics():
    actual = pd.Series([0, 0, 1, 1])
    predicted = pd.Series([0, 1, 1, 1])

    metrics = compute_metrics(actual, predicted)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(0.8)
    np.testing.assert_array_equal(
        metrics["confusion_matrix"],
        np.array([[1, 1], [0, 2]]),
    )


def test_confusion_matrix_plot():
    matrix = np.array([[10, 2], [3, 15]])

    figure = plot_confusion_matrix(matrix)

    assert figure is not None
    assert len(figure.data) == 1
