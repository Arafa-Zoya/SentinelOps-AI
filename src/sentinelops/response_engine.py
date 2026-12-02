"""
response_engine.py
==================
Simulated incident response engine for SentinelOps AI.

The engine takes incidents produced by ``sentinelops.incident_engine`` and
lets an analyst approve, reject or resolve them. Approving an incident
"performs" defensive actions such as host isolation, a credential reset
recommendation and increased monitoring.

SAFETY: THIS IS A SIMULATION ONLY
---------------------------------
* No real system, network or account is ever modified or contacted.
* This module imports no networking, subprocess or operating-system tools.
  A "simulated action" only adds a labelled record to an in-memory audit log.
* All incidents are synthetic (documentation IP ranges, fictional users/hosts).

Lifecycle
---------
    Pending Approval --approve--> Approved (Simulated) --resolve--> Resolved
    Pending Approval --reject---> Rejected

Run the demo from the project root with:
    PYTHONPATH=src python -m sentinelops.response_engine
"""

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta

import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

SIMULATION_LABEL = "SIMULATED - no real system, network or account was changed"

DECISIONS = ("approve", "reject", "resolve")
SEVERITIES = ("Critical", "High", "Medium", "Low")

STATUS_PENDING = "Pending Approval"
STATUS_APPROVED = "Approved (Simulated)"
STATUS_REJECTED = "Rejected"
STATUS_RESOLVED = "Resolved"

# Status an incident must currently have for each decision to be allowed.
REQUIRED_STATUS = {
    "approve": STATUS_PENDING,
    "reject": STATUS_PENDING,
    "resolve": STATUS_APPROVED,
}
# Status the incident moves to after each decision.
NEW_STATUS = {
    "approve": STATUS_APPROVED,
    "reject": STATUS_REJECTED,
    "resolve": STATUS_RESOLVED,
}

# Catalogue of simulated defensive actions (descriptions are informational).
ACTION_CATALOG = {
    "isolate_host": "Simulate network isolation of the affected host",
    "recommend_credential_reset": "Simulate a recommendation to reset the account credentials",
    "increase_monitoring": "Simulate increased logging and monitoring on the host and account",
    "review_authentication_logs": "Simulate a review of authentication logs for the account",
}

# Which simulated actions are planned for each severity level.
ACTIONS_BY_SEVERITY = {
    "Critical": ["isolate_host", "recommend_credential_reset", "increase_monitoring"],
    "High": ["recommend_credential_reset", "increase_monitoring"],
    "Medium": ["review_authentication_logs", "increase_monitoring"],
    "Low": ["increase_monitoring"],
}


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #

class ResponseEngineError(Exception):
    """Base class for all response engine errors."""


class InvalidDecisionError(ResponseEngineError, ValueError):
    """Raised when the analyst decision is not approve, reject or resolve."""


class MissingIncidentIDError(ResponseEngineError, ValueError):
    """Raised when an incident has no usable incident_id."""


class UnknownIncidentError(ResponseEngineError, ValueError):
    """Raised when a decision refers to an incident that is not registered."""


class InvalidTransitionError(ResponseEngineError, ValueError):
    """Raised when a decision is not allowed in the incident's current status."""


# --------------------------------------------------------------------------- #
# Audit log entry
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class AuditEntry:
    """One immutable audit-log record."""

    incident_id: str
    action: str
    analyst_decision: str
    timestamp: str
    simulation_status: str
    analyst: str = "analyst"
    note: str = ""

    def to_dict(self) -> dict:
        """Return the entry as a plain dictionary."""
        return asdict(self)


# --------------------------------------------------------------------------- #
# Response engine
# --------------------------------------------------------------------------- #

class ResponseEngine:
    """In-memory, simulation-only incident response workflow."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        """Create an engine.

        Parameters
        ----------
        clock : callable, optional
            Function returning the current datetime. Defaults to UTC now; pass
            a fixed clock to make audit timestamps reproducible.
        """
        self._clock = clock or (lambda: datetime.now(UTC))
        self._incidents: dict[str, dict] = {}
        self._status: dict[str, str] = {}
        self._audit_log: list[AuditEntry] = []

    # ---- registration ---------------------------------------------------- #

    @staticmethod
    def _normalize_incident(incident: Mapping | pd.Series) -> dict:
        """Convert a dict or Series into a validated plain dictionary copy."""
        if isinstance(incident, pd.Series):
            data = incident.to_dict()
        elif isinstance(incident, Mapping):
            data = dict(incident)
        else:
            raise TypeError("incident must be a dict or a pandas Series.")

        incident_id = data.get("incident_id")
        if incident_id is None or pd.isna(incident_id) or not str(incident_id).strip():
            raise MissingIncidentIDError("Incident is missing a valid 'incident_id'.")
        data["incident_id"] = str(incident_id).strip()

        if data.get("severity") not in SEVERITIES:
            raise ResponseEngineError(
                f"Incident {data['incident_id']} has invalid severity "
                f"{data.get('severity')!r}; expected one of {SEVERITIES}."
            )
        return data

    def register_incident(self, incident: Mapping | pd.Series) -> str:
        """Add an incident to the engine in 'Pending Approval' status.

        Returns the incident ID. Registering the same ID twice is an error.
        """
        data = self._normalize_incident(incident)
        incident_id = data["incident_id"]
        if incident_id in self._incidents:
            raise ResponseEngineError(f"Incident {incident_id} is already registered.")
        self._incidents[incident_id] = data
        self._status[incident_id] = STATUS_PENDING
        return incident_id

    # ---- decisions ------------------------------------------------------- #

    def apply_decision(self, incident_id: str, decision: str,
                       analyst: str = "analyst", note: str = "") -> list[AuditEntry]:
        """Apply an analyst decision to a registered incident.

        Parameters
        ----------
        incident_id : str
            ID of a registered incident.
        decision : str
            One of "approve", "reject" or "resolve" (case-insensitive).
        analyst : str
            Fictional analyst name recorded in the audit log.
        note : str
            Optional free-text comment.

        Returns
        -------
        list of AuditEntry
            The audit records created by this decision. Approving creates one
            record per simulated action; reject and resolve create one record.
        """
        if not isinstance(incident_id, str) or not incident_id.strip():
            raise MissingIncidentIDError("An incident_id is required.")
        incident_id = incident_id.strip()

        cleaned = decision.strip().lower() if isinstance(decision, str) else ""
        if cleaned not in DECISIONS:
            raise InvalidDecisionError(
                f"Invalid decision {decision!r}; choose one of {DECISIONS}."
            )

        if incident_id not in self._incidents:
            raise UnknownIncidentError(f"Incident {incident_id} is not registered.")

        current = self._status[incident_id]
        required = REQUIRED_STATUS[cleaned]
        if current != required:
            raise InvalidTransitionError(
                f"Cannot {cleaned} incident {incident_id}: status is "
                f"'{current}', but '{required}' is required."
            )

        # Decide which simulated actions this decision "performs".
        if cleaned == "approve":
            actions = ACTIONS_BY_SEVERITY[self._incidents[incident_id]["severity"]]
        elif cleaned == "reject":
            actions = ["no_action_rejected_by_analyst"]
        else:
            actions = ["close_incident"]

        entries = [self._record(incident_id, action, cleaned, analyst, note)
                   for action in actions]
        self._status[incident_id] = NEW_STATUS[cleaned]
        return entries

    def process(self, incident: Mapping | pd.Series, decision: str,
                analyst: str = "analyst", note: str = "") -> list[AuditEntry]:
        """Convenience method: register the incident if new, then apply a decision."""
        data = self._normalize_incident(incident)
        if data["incident_id"] not in self._incidents:
            self.register_incident(data)
        return self.apply_decision(data["incident_id"], decision, analyst, note)

    # ---- helpers and read-only views ------------------------------------ #

    def _record(self, incident_id: str, action: str, decision: str,
                analyst: str, note: str) -> AuditEntry:
        """Create an audit entry, append it to the log and return it."""
        entry = AuditEntry(
            incident_id=incident_id,
            action=action,
            analyst_decision=decision,
            timestamp=self._clock().isoformat(timespec="seconds"),
            simulation_status=SIMULATION_LABEL,
            analyst=analyst,
            note=note,
        )
        self._audit_log.append(entry)
        return entry

    def get_status(self, incident_id: str) -> str:
        """Return the current response status of a registered incident."""
        if incident_id not in self._status:
            raise UnknownIncidentError(f"Incident {incident_id} is not registered.")
        return self._status[incident_id]

    def audit_log(self) -> list[AuditEntry]:
        """Return a copy of the audit log (oldest entry first)."""
        return list(self._audit_log)

    def audit_log_dataframe(self) -> pd.DataFrame:
        """Return the audit log as a pandas DataFrame."""
        columns = list(AuditEntry.__dataclass_fields__)
        return pd.DataFrame([e.to_dict() for e in self._audit_log], columns=columns)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #

def _fixed_clock() -> Callable[[], datetime]:
    """Return a clock that advances one minute per call (reproducible demo)."""
    current = datetime(2025, 1, 8, 9, 0, 0, tzinfo=UTC)

    def tick() -> datetime:
        nonlocal current
        value = current
        current += timedelta(minutes=1)
        return value

    return tick


def main() -> None:
    """Run a small demonstration with synthetic incidents."""
    # Imported here so response_engine itself has no dependency on the detector.
    from sentinelops.data_generator import generate_events
    from sentinelops.incident_engine import investigate_events

    print("SentinelOps AI - Response Engine demo")
    print(SIMULATION_LABEL.upper())

    incidents = investigate_events(generate_events(n_events=1000, seed=42))
    top = incidents.sort_values(["risk_score", "incident_id"], ascending=[False, True]).head(3)
    first, second, third = (row for _, row in top.iterrows())

    engine = ResponseEngine(clock=_fixed_clock())

    # 1. Approve the highest-risk incident, then resolve it.
    engine.process(first, "approve", analyst="analyst.demo", note="Reviewed synthetic evidence.")
    engine.apply_decision(first["incident_id"], "resolve", analyst="analyst.demo")

    # 2. Reject the second incident.
    engine.process(second, "reject", analyst="analyst.demo", note="Judged to be expected activity.")

    # 3. Approve the third incident and leave it open.
    engine.process(third, "Approve", analyst="analyst.sample")

    print("\nFinal incident statuses:")
    for row in (first, second, third):
        print(f"  {row['incident_id']} ({row['severity']}): {engine.get_status(row['incident_id'])}")

    print("\nAudit log:")
    log = engine.audit_log_dataframe()
    print(log[["incident_id", "action", "analyst_decision", "timestamp"]].to_string(index=False))
    print(f"\nEvery entry is marked: {SIMULATION_LABEL}")

    # Validation demos: each call below is expected to be rejected.
    print("\nValidation checks (all expected to fail safely):")
    checks = [
        ("invalid decision", lambda: engine.apply_decision(first["incident_id"], "delete")),
        ("unknown incident", lambda: engine.apply_decision("INC-999999", "approve")),
        ("missing incident ID", lambda: engine.register_incident({"severity": "High"})),
        ("resolve before approve", lambda: engine.process(
            {"incident_id": "INC-DEMO-1", "severity": "Low"}, "resolve")),
    ]
    for name, action in checks:
        try:
            action()
        except ResponseEngineError as error:
            print(f"  {name}: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()