"""
incident_engine.py
==================
Synthetic incident investigation and enrichment engine for SentinelOps AI.

Pipeline
--------
1. Run the Isolation Forest detector on the events.
2. Keep only the events predicted as anomalies.
3. Enrich each flagged event with an incident ID, a deterministic risk score,
   a severity level, a plain-language summary and a defensive recommendation.

Safety notes
------------
* All data is synthetic (documentation IP ranges, fictional users and hosts).
* Nothing is executed. Recommended actions are text suggestions only; no
  network connections are made and no hosts or accounts are modified.
* The ground-truth ``label`` column is NEVER used for risk scoring.
* A flagged event is a statistical signal, not proof of an attack. Summaries
  only restate facts present in the event data.

Run the demo from the project root with:
    PYTHONPATH=src python -m sentinelops.incident_engine
"""

import textwrap

import pandas as pd

from sentinelops.data_generator import PRIVILEGED_USERNAMES, generate_events
from sentinelops.detector import detect_anomalies

# --------------------------------------------------------------------------- #
# Risk-scoring configuration (all weights are documented and add up to 100)
# --------------------------------------------------------------------------- #

# Component 1: model anomaly score, up to 35 points.
ANOMALY_MAX_POINTS = 35.0
ANOMALY_SCORE_FLOOR = 0.35   # scores at or below this contribute 0 points
ANOMALY_SCORE_CEIL = 0.65    # scores at or above this contribute full points

# Component 2: failed login count, up to 20 points (capped at 30 failures).
FAILED_MAX_POINTS = 20.0
FAILED_COUNT_CAP = 30

# Component 3: external source IP indicator, 15 points.
EXTERNAL_IP_POINTS = 15.0

# Component 4: event type, up to 20 points.
EVENT_TYPE_POINTS = {
    "privilege_escalation": 20.0,
    "suspicious_process": 18.0,
    "external_file_access": 15.0,
    "account_lockout": 12.0,
    "failed_login": 8.0,
    "successful_login": 3.0,
}

# Component 5: privileged or service account involved, 5 points.
PRIVILEGED_ACCOUNT_POINTS = 5.0

# Component 6: activity outside 06:00-21:59, 5 points.
OFF_HOURS_POINTS = 5.0

# Severity thresholds (minimum risk score for each level).
SEVERITY_THRESHOLDS = [("Critical", 75), ("High", 55), ("Medium", 35), ("Low", 0)]
SEVERITY_ORDER = [name for name, _ in SEVERITY_THRESHOLDS]

DEFAULT_RESPONSE_STATUS = "Pending Approval"

# Safe, defensive recommendations. They are suggestions for an analyst to
# review; nothing here is executed by this program.
BASE_ACTIONS = {
    "failed_login": "Review authentication logs for repeated failures on this account and confirm whether the user was affected.",
    "account_lockout": "Review the account lockout cause with the account owner and check recent sign-in history.",
    "successful_login": "Verify the sign-in with the account owner and review recent authentication logs for this account.",
    "privilege_escalation": "Review recent privilege changes for this account and confirm they were approved.",
    "external_file_access": "Review the accessed files and confirm that the external access was expected.",
    "suspicious_process": "Review the process activity on this host and compare it with approved software.",
}
SEVERE_ACTION_SUFFIX = {
    "Critical": " Consider isolating the (simulated) host and requiring a credential reset after analyst approval.",
    "High": " Consider requiring a credential review and increasing monitoring on this host.",
}


# --------------------------------------------------------------------------- #
# Risk scoring
# --------------------------------------------------------------------------- #

def score_event(row: pd.Series) -> tuple[float, list[str]]:
    """Return (risk_score, list of human-readable risk factors) for one event.

    The score is a transparent weighted sum of observable features. It does
    not use the ground-truth label.
    """
    factors = []

    # 1. Model anomaly score, rescaled between a floor and a ceiling.
    span = ANOMALY_SCORE_CEIL - ANOMALY_SCORE_FLOOR
    scaled = (row["anomaly_score"] - ANOMALY_SCORE_FLOOR) / span
    anomaly_points = max(0.0, min(1.0, scaled)) * ANOMALY_MAX_POINTS
    factors.append(f"model anomaly score {row['anomaly_score']:.3f} (+{anomaly_points:.1f})")

    # 2. Failed login count.
    failed = int(row["failed_login_count"])
    failed_points = min(failed, FAILED_COUNT_CAP) / FAILED_COUNT_CAP * FAILED_MAX_POINTS
    if failed > 0:
        factors.append(f"{failed} failed login attempt(s) (+{failed_points:.1f})")

    # 3. External source IP.
    external_points = EXTERNAL_IP_POINTS if int(row["is_external_ip"]) == 1 else 0.0
    if external_points:
        factors.append(f"source IP is in an external range (+{external_points:.1f})")

    # 4. Event type.
    type_points = EVENT_TYPE_POINTS.get(row["event_type"], 0.0)
    factors.append(f"event type {row['event_type']} (+{type_points:.1f})")

    # 5. Privileged or service account.
    privileged_points = PRIVILEGED_ACCOUNT_POINTS if row["username"] in PRIVILEGED_USERNAMES else 0.0
    if privileged_points:
        factors.append(f"privileged or service account {row['username']} (+{privileged_points:.1f})")

    # 6. Off-hours activity (uses the timestamp, which the model itself ignores).
    hour = pd.Timestamp(row["timestamp"]).hour
    off_hours_points = OFF_HOURS_POINTS if (hour < 6 or hour >= 22) else 0.0
    if off_hours_points:
        factors.append(f"activity at {hour:02d}:00, outside 06:00-21:59 (+{off_hours_points:.1f})")

    total = (anomaly_points + failed_points + external_points
             + type_points + privileged_points + off_hours_points)
    return round(min(100.0, total), 1), factors


def severity_from_score(risk_score: float) -> str:
    """Map a 0-100 risk score to Critical, High, Medium or Low."""
    for name, minimum in SEVERITY_THRESHOLDS:
        if risk_score >= minimum:
            return name
    return "Low"


# --------------------------------------------------------------------------- #
# Text generation
# --------------------------------------------------------------------------- #

def build_summary(row: pd.Series, risk_score: float, severity: str, factors: list[str]) -> str:
    """Write an evidence-based summary using only facts from the event data."""
    location = "an external-range" if int(row["is_external_ip"]) == 1 else "an internal-range"
    return (
        f"{severity} incident (risk {risk_score:.1f}/100): an event of type {row['event_type']} "
        f"was recorded for user {row['username']} on host {row['host']} from "
        f"{location} address {row['source_ip']} at {row['timestamp']}. "
        f"Risk factors: {'; '.join(factors)}. "
        "This is a statistical anomaly flag from synthetic data; it does not "
        "confirm malicious intent and needs analyst review."
    )


def recommend_action(event_type: str, severity: str) -> str:
    """Return a safe, defensive recommendation (text only, never executed)."""
    action = BASE_ACTIONS.get(event_type, "Review the related logs and confirm the activity with the owner.")
    action += SEVERE_ACTION_SUFFIX.get(severity, "")
    return action + " (Simulation only: no action has been taken.)"


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def investigate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Detect anomalies and return enriched incidents for the flagged events.

    Parameters
    ----------
    events : pandas.DataFrame
        Events with the columns produced by ``generate_events``.

    Returns
    -------
    pandas.DataFrame
        One row per flagged event (in the original event order) containing the
        original columns plus ``anomaly_prediction``, ``anomaly_score``,
        ``incident_id``, ``severity``, ``risk_score``,
        ``investigation_summary``, ``recommended_action`` and
        ``response_status``. The input dataframe is not modified.
    """
    detected = detect_anomalies(events)
    flagged = detected[detected["anomaly_prediction"] == 1].copy()

    new_columns = ["incident_id", "severity", "risk_score",
                   "investigation_summary", "recommended_action", "response_status"]
    if flagged.empty:
        return flagged.reindex(columns=list(flagged.columns) + new_columns).reset_index(drop=True)

    flagged = flagged.reset_index(drop=True)

    scored = [score_event(row) for _, row in flagged.iterrows()]
    flagged["risk_score"] = [score for score, _ in scored]
    flagged["severity"] = flagged["risk_score"].apply(severity_from_score)
    flagged["incident_id"] = [f"INC-{i:06d}" for i in range(1, len(flagged) + 1)]
    flagged["investigation_summary"] = [
        build_summary(row, row["risk_score"], row["severity"], factors)
        for (_, row), (_, factors) in zip(flagged.iterrows(), scored)
    ]
    flagged["recommended_action"] = [
        recommend_action(row["event_type"], row["severity"]) for _, row in flagged.iterrows()
    ]
    flagged["response_status"] = DEFAULT_RESPONSE_STATUS

    # Put the incident columns first for readability.
    front = ["incident_id", "severity", "risk_score", "response_status"]
    rest = [col for col in flagged.columns if col not in front]
    return flagged[front + rest]


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #

def main() -> None:
    """Generate synthetic events, investigate them and print a summary."""
    events = generate_events(n_events=1000, seed=42)
    incidents = investigate_events(events)

    print("SentinelOps AI - Incident Engine (synthetic data, simulation only)")
    print(f"Total events:        {len(events)}")
    print(f"Incidents generated: {len(incidents)}")

    print("\nSeverity distribution:")
    counts = incidents["severity"].value_counts()
    for level in SEVERITY_ORDER:
        print(f"  {level:<9}{int(counts.get(level, 0))}")

    print("\nTop 5 highest-risk incidents:")
    top = incidents.sort_values(["risk_score", "incident_id"], ascending=[False, True]).head(5)
    for _, row in top.iterrows():
        print(f"\n{row['incident_id']} | {row['severity']} | risk {row['risk_score']:.1f} | {row['response_status']}")
        print(textwrap.fill(row["investigation_summary"], width=100, initial_indent="  ", subsequent_indent="  "))
        print(textwrap.fill("Recommended: " + row["recommended_action"], width=100,
                            initial_indent="  ", subsequent_indent="  "))


if __name__ == "__main__":
    main()