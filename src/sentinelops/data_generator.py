"""
data_generator.py
=================
Synthetic security-event generator for the SentinelOps AI project.

This module creates a reproducible, fully *synthetic* dataset of security
events (logins, privilege changes, file access, ...) so that detection models
can be trained and evaluated without using any real logs.

Safety and ethics notes
-----------------------
* No real security logs are read and no network activity is performed.
* All IP addresses come from the reserved documentation ranges defined in
  RFC 5737 (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24).
* Usernames and hostnames are fictional.

Labels
------
* ``label = 0`` -> normal (benign) event
* ``label = 1`` -> suspicious event

The normal and suspicious distributions deliberately overlap (for example,
some normal users mistype passwords and some suspicious events look ordinary),
so the data is useful for practising ML evaluation instead of being trivially
separable. Results on this data are synthetic benchmark results only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

# The six event types required by the project.
EVENT_TYPES = [
    "successful_login",
    "failed_login",
    "privilege_escalation",
    "external_file_access",
    "suspicious_process",
    "account_lockout",
]

# RFC 5737 documentation networks. We treat 192.0.2.0/24 as the "internal"
# network and the other two as "external" networks. These are NOT real hosts.
INTERNAL_PREFIX = "192.0.2"
EXTERNAL_PREFIXES = ["198.51.100", "203.0.113"]

# Fictional identities (nothing here belongs to a real person or system).
USERNAMES = [
    "alice.demo", "bob.test", "carol.sample", "dev.mehta", "eve.fictional",
    "frank.example", "gita.lab", "hari.demo", "ivy.test", "jay.sample",
    "kiran.lab", "lena.example",
]
PRIVILEGED_USERNAMES = ["admin.demo", "svc.backup", "root.sim"]
HOSTS = [
    "ws-demo-01", "ws-demo-02", "ws-demo-03", "ws-demo-04",
    "srv-files-demo", "srv-db-demo", "srv-web-demo", "vpn-gw-demo",
]
SERVER_HOSTS = ["srv-files-demo", "srv-db-demo", "srv-web-demo", "vpn-gw-demo"]

# Fixed start date so the output never depends on the real clock.
START_TIME = pd.Timestamp("2025-01-01 00:00:00")
N_DAYS = 7  # events are spread over one synthetic week


# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #

def _hour_weights(business_bias: bool) -> np.ndarray:
    """Return a probability vector over the 24 hours of a day.

    Normal activity peaks during business hours (09:00-17:59); suspicious
    activity is shifted towards night-time hours (00:00-05:59 and 22:00-23:59).
    """
    weights = np.ones(24)
    if business_bias:
        weights[9:18] = 8.0          # busy working hours
        weights[7:9] = 3.0           # early arrivals
        weights[18:21] = 2.0         # late finishers
    else:
        weights[0:6] = 6.0           # night-time
        weights[22:24] = 5.0
        weights[9:18] = 1.5          # still some activity in the daytime
    return weights / weights.sum()


def _make_timestamps(rng: np.random.Generator, size: int, business_bias: bool) -> pd.DatetimeIndex:
    """Create ``size`` synthetic timestamps within the synthetic week."""
    days = rng.integers(0, N_DAYS, size=size)
    hours = rng.choice(24, size=size, p=_hour_weights(business_bias))
    minutes = rng.integers(0, 60, size=size)
    seconds = rng.integers(0, 60, size=size)
    offsets = pd.to_timedelta(days, unit="D") + pd.to_timedelta(hours, unit="h") \
        + pd.to_timedelta(minutes, unit="m") + pd.to_timedelta(seconds, unit="s")
    return START_TIME + offsets


def _make_ips(rng: np.random.Generator, external_flags: np.ndarray) -> list[str]:
    """Build documentation-range IPs; ``external_flags`` picks internal/external."""
    ips = []
    for is_external in external_flags:
        last_octet = int(rng.integers(1, 255))
        if is_external:
            prefix = EXTERNAL_PREFIXES[int(rng.integers(0, len(EXTERNAL_PREFIXES)))]
        else:
            prefix = INTERNAL_PREFIX
        ips.append(f"{prefix}.{last_octet}")
    return ips


def _failed_counts(rng: np.random.Generator, event_types: np.ndarray, suspicious: bool) -> np.ndarray:
    """Generate ``failed_login_count`` consistent with each event type.

    Suspicious failed logins / lockouts have large counts (brute-force-like);
    normal ones are small (typos). Other event types get 0 or a small value.
    """
    n = len(event_types)
    counts = np.zeros(n, dtype=int)
    is_failed = event_types == "failed_login"
    is_lockout = event_types == "account_lockout"

    if suspicious:
        counts[is_failed] = rng.integers(5, 31, size=is_failed.sum())
        counts[is_lockout] = rng.integers(8, 41, size=is_lockout.sum())
        # Other suspicious events sometimes follow a few failed attempts.
        other = ~(is_failed | is_lockout)
        counts[other] = rng.poisson(1.0, size=other.sum())
    else:
        counts[is_failed] = np.clip(rng.poisson(1.0, size=is_failed.sum()) + 1, 1, 5)
        counts[is_lockout] = rng.integers(3, 7, size=is_lockout.sum())
    return counts


def _build_group(rng: np.random.Generator, size: int, suspicious: bool) -> pd.DataFrame:
    """Create ``size`` events that are all normal or all suspicious."""
    if size == 0:
        return pd.DataFrame()

    # Event-type probabilities (same order as EVENT_TYPES). The two profiles
    # overlap on purpose: normal users also fail logins, admins sometimes
    # escalate privileges, and so on.
    if suspicious:
        type_probs = [0.05, 0.30, 0.20, 0.20, 0.15, 0.10]
        external_prob = 0.75
        user_pool = USERNAMES + PRIVILEGED_USERNAMES * 3   # attackers target admins
        host_pool = SERVER_HOSTS * 3 + HOSTS
    else:
        type_probs = [0.68, 0.19, 0.02, 0.04, 0.01, 0.06]
        external_prob = 0.06
        user_pool = USERNAMES + PRIVILEGED_USERNAMES
        host_pool = HOSTS

    event_types = rng.choice(EVENT_TYPES, size=size, p=type_probs)
    external_flags = rng.random(size) < external_prob

    return pd.DataFrame({
        "timestamp": _make_timestamps(rng, size, business_bias=not suspicious),
        "source_ip": _make_ips(rng, external_flags),
        "username": rng.choice(user_pool, size=size),
        "host": rng.choice(host_pool, size=size),
        "event_type": event_types,
        "failed_login_count": _failed_counts(rng, event_types, suspicious),
        "is_external_ip": external_flags.astype(int),
        "label": int(suspicious),
    })


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def generate_events(n_events: int = 1000, seed: int = 42,
                    suspicious_ratio: float = 0.15) -> pd.DataFrame:
    """Generate a reproducible DataFrame of synthetic security events.

    Parameters
    ----------
    n_events : int, default 1000
        Total number of events to create (must be a positive integer).
    seed : int, default 42
        Seed for NumPy's random generator. The same seed and arguments always
        produce an identical DataFrame.
    suspicious_ratio : float, default 0.15
        Fraction of events labelled suspicious (between 0 and 1).

    Returns
    -------
    pandas.DataFrame
        Columns: ``timestamp``, ``event_id``, ``source_ip``, ``username``,
        ``host``, ``event_type``, ``failed_login_count``, ``is_external_ip``,
        ``label``. Rows are sorted by time. ``label`` is 0 for normal events
        and 1 for suspicious events.

    Examples
    --------
    >>> df = generate_events(n_events=200, seed=7)
    >>> df.shape[0]
    200
    >>> df.equals(generate_events(n_events=200, seed=7))
    True
    """
    # --- Input validation -------------------------------------------------- #
    if not isinstance(n_events, (int, np.integer)) or n_events <= 0:
        raise ValueError("n_events must be a positive integer.")
    if not 0.0 <= suspicious_ratio <= 1.0:
        raise ValueError("suspicious_ratio must be between 0 and 1.")

    # A single Generator object holds all randomness, which keeps the output
    # deterministic: same seed -> same sequence of random draws.
    rng = np.random.default_rng(seed)

    # --- Decide how many events of each class ----------------------------- #
    n_suspicious = int(round(n_events * suspicious_ratio))
    n_normal = n_events - n_suspicious

    # --- Build each class separately, then combine ------------------------ #
    normal = _build_group(rng, n_normal, suspicious=False)
    suspicious = _build_group(rng, n_suspicious, suspicious=True)
    df = pd.concat([normal, suspicious], ignore_index=True)

    # --- Sort by time so the data looks like a real event stream ---------- #
    # A stable sort keeps ties in a fixed order, preserving determinism.
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    # --- Assign sequential event IDs after sorting ------------------------ #
    df.insert(1, "event_id", [f"EVT-{i:06d}" for i in range(1, len(df) + 1)])

    # --- Final column order and dtypes ------------------------------------ #
    columns = ["timestamp", "event_id", "source_ip", "username", "host",
               "event_type", "failed_login_count", "is_external_ip", "label"]
    return df[columns]


if __name__ == "__main__":
    # Small demo: run `python -m sentinelops.data_generator` from the src folder.
    demo = generate_events(n_events=1000, seed=42)
    print(demo.head(10).to_string(index=False))
    print("\nLabel counts (0 = normal, 1 = suspicious):")
    print(demo["label"].value_counts().sort_index().to_string())
    print("\nEvent types:")
    print(demo["event_type"].value_counts().to_string())
