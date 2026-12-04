"""Turn one raw session record into model features.

Training and the streaming scorer both call `build_features`, so the model always
sees inputs built the same way. Decisions behind each feature: eda.ipynb, Section 7.

A record is a mapping of column name -> raw value as read from the CSV (strings,
or NaN/None/"" when empty). Nothing here raises on a bad value: a field that cannot
be parsed becomes NaN (imputed by the model pipeline) and raises a data-quality flag.
"""
import json
import math
import re
from datetime import datetime

SENSORS = ["accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot"]
PERMISSIONS = ["accounts", "camera", "contacts", "loc.coarse", "loc.fine",
               "net.state", "phone.state", "sms", "storage.read", "wifi.state"]

FEATURES = [
    "sensor_consistency", "retry_count", "visible_network_count", "ram_used_ratio",
    "log_handshake_ms", "log_step_ratio", "battery_missing",
    "n_sensors", "var_mean", "var_max", "var_min", "n_total",
    *[f"has_{s}" for s in SENSORS],
    "n_perms", *[f"perm_{p}" for p in PERMISSIONS],
]
# Emitted next to the score, not fed to the model: they are always 0 in training.
FLAGS = ["ts_invalid", "payload_invalid", "perms_invalid", "numeric_invalid", "ua_unparsed", "ua_mismatch"]

# Never missing in training, so missing or unparseable here means a broken record.
REQUIRED_NUMERIC = ["retry_count", "visible_network_count", "ram_used_ratio", "handshake_ms", "step_ratio"]

NAN = float("nan")

UA_PATTERNS = [
    re.compile(r"gcapp-(?P<ver>\d+\.\d+\.\d+)-(?P<channel>\w+) (?P<os>os_\w+)", re.I),             # gcapp-4.0.8-STABLE os_a
    re.compile(r"(?P<os>OS_\w+) GCApp v(?P<ver>\d+\.\d+\.\d+) \[(?P<channel>\w+)\]", re.I),        # OS_A GCApp v4.8.1 [stable]
    re.compile(r"GCApp/(?P<ver>\d+\.\d+\.\d+) \((?P<os>os_\w+); build=(?P<channel>\w+)\)", re.I),  # GCApp/3.1.1 (os_c; build=stable)
]


def _number(value):
    """A finite float, or None when missing or unparseable ("-", "", NaN, "abc")."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _text(value):
    """A stripped non-empty string, or None. Pandas gives NaN for empty cells, csv.DictReader gives ""."""
    return (value.strip() or None) if isinstance(value, str) else None


def parse_timestamp(value):
    """UTC datetime from an ISO 8601 string, or None."""
    text = _text(value)
    try:
        return datetime.fromisoformat(text) if text else None
    except ValueError:
        return None


def parse_ua(value):
    """Normalise the three client string formats to {"version", "os", "channel"}, or None if unrecognised."""
    text = _text(value)
    for pattern in UA_PATTERNS:
        m = pattern.fullmatch(text) if text else None
        if m:
            return {"version": m["ver"], "os": m["os"].lower(), "channel": m["channel"].lower()}
    return None


def _sensor_features(value):
    """Summaries of the sensor JSON, or None if it is not valid JSON of {sensor: {mean, var, n}}."""
    try:
        stats = {name: (_number(s["var"]), _number(s["n"])) for name, s in json.loads(value).items()}
    except (TypeError, ValueError, KeyError, AttributeError):
        return None
    if not stats or any(v is None or n is None for v, n in stats.values()):
        return None  # empty, or a statistic that is not a finite number (json.loads turns 1e999 into inf)
    variances = [v for v, _ in stats.values()]
    return {
        "n_sensors": len(stats),  # an unknown sensor name still counts here
        "var_mean": sum(variances) / len(variances),
        "var_max": max(variances),
        "var_min": min(variances),
        "n_total": sum(n for _, n in stats.values()),
        **{f"has_{s}": float(s in stats) for s in SENSORS},
    }


def _permission_features(value):
    """Count and multi-hot flags of the ';'-separated permission list, or None if missing."""
    text = _text(value)
    if text is None:
        return None
    held = {p.strip() for p in text.split(";") if p.strip()}
    return {"n_perms": len(held), **{f"perm_{p}": float(p in held) for p in PERMISSIONS}}


def build_features(record):
    """Return (features, flags) for one raw session. Features follow FEATURES; missing values are NaN."""
    num = {c: _number(record.get(c)) for c in [*REQUIRED_NUMERIC, "sensor_consistency", "battery_level"]}
    handshake, step = num["handshake_ms"], num["step_ratio"]
    sensors = _sensor_features(record.get("sensor_payload"))
    perms = _permission_features(record.get("granted_permissions"))
    ua = parse_ua(record.get("client_ua"))

    features = {
        "sensor_consistency": num["sensor_consistency"],
        "retry_count": num["retry_count"],
        "visible_network_count": num["visible_network_count"],
        "ram_used_ratio": num["ram_used_ratio"],
        "log_handshake_ms": math.log1p(handshake) if handshake is not None and handshake >= 0 else None,
        "log_step_ratio": math.log(step) if step is not None and step > 0 else None,
        "battery_missing": float(num["battery_level"] is None),
        **(sensors or {}),
        **(perms or {}),
    }
    # Only finite numbers or NaN reach the model (an overflowing sum becomes NaN too): the imputer rejects inf.
    features = {name: NAN if (x := _number(features.get(name))) is None else x for name in FEATURES}

    os_family, channel = _text(record.get("os_family")), _text(record.get("app_build_channel"))
    flags = {
        "ts_invalid": int(parse_timestamp(record.get("event_ts")) is None),
        "payload_invalid": int(sensors is None),
        "perms_invalid": int(perms is None),  # never missing in training
        # A required field missing/unparseable, or a value the log transform cannot take.
        "numeric_invalid": int(any(num[c] is None for c in REQUIRED_NUMERIC)
                               or math.isnan(features["log_handshake_ms"]) or math.isnan(features["log_step_ratio"])),
        "ua_unparsed": int(ua is None),
        "ua_mismatch": int(ua is not None and ((os_family is not None and ua["os"] != os_family.lower())
                                               or (channel is not None and ua["channel"] != channel.lower()))),
    }
    return features, flags
