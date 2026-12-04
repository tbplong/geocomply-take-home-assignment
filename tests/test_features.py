"""The parser is the trust boundary: bad records must become NaN + a flag, never an exception."""
import math

import pytest

from src.features import FEATURES, FLAGS, build_features, parse_ua

GOOD = {
    "session_id": "s_1", "account_id": "acct_1", "event_ts": "2026-10-04T05:24:22.173758Z",
    "sensor_payload": '{"gyro":{"mean":-0.71,"var":0.6,"n":26},"accel":{"mean":0.4,"var":1.0,"n":14}}',
    "granted_permissions": "contacts;phone.state;wifi.state",
    "client_ua": "gcapp-4.0.8-STABLE os_a", "os_family": "os_a", "app_build_channel": "stable",
    "handshake_ms": "33.18", "retry_count": "0", "sensor_consistency": "0.839", "step_ratio": "0.00013",
    "visible_network_count": "5", "battery_level": "", "ram_used_ratio": "0.627",
}


def test_good_record():
    features, flags = build_features(GOOD)
    assert list(features) == FEATURES and list(flags) == FLAGS
    assert features["n_sensors"] == 2 and features["has_gyro"] == 1 and features["has_baro"] == 0
    assert features["var_mean"] == pytest.approx(0.8) and features["var_min"] == 0.6 and features["n_total"] == 40
    assert features["n_perms"] == 3 and features["perm_contacts"] == 1 and features["perm_sms"] == 0
    assert features["log_handshake_ms"] == pytest.approx(math.log1p(33.18))
    assert features["battery_missing"] == 1
    assert not any(flags.values())


@pytest.mark.parametrize("field, value, flag, nan_features", [
    # The four kinds of breakage found in stream_sessions.csv (eda.ipynb, Section 5).
    ("event_ts", float("nan"), "ts_invalid", []),
    ("sensor_payload", '{"baro":{"mean":-1.05,"var":1.275,"n":28},"rot":{"mean":1.68,"var":1.796,"n":58},"', "payload_invalid",
     ["n_sensors", "var_mean", "has_baro"]),
    ("retry_count", "-", "numeric_invalid", ["retry_count"]),
    ("handshake_ms", "N/A", "numeric_invalid", ["log_handshake_ms"]),
    # Breakage not seen yet.
    ("handshake_ms", "", "numeric_invalid", ["log_handshake_ms"]),  # empty cell, as csv.DictReader gives it
    ("step_ratio", "0", "numeric_invalid", ["log_step_ratio"]),
    ("granted_permissions", "", "perms_invalid", ["n_perms", "perm_sms"]),
    ("sensor_payload", "[1, 2]", "payload_invalid", ["n_sensors"]),
    ("sensor_payload", '{"gyro":{"mean":0,"var":1e999,"n":3}}', "payload_invalid", ["var_mean"]),  # inf would crash the model
    ("client_ua", "curl/8.0", "ua_unparsed", []),
    ("os_family", "os_b", "ua_mismatch", []),
])
def test_one_broken_field(field, value, flag, nan_features):
    features, flags = build_features({**GOOD, field: value})
    assert flags[flag] == 1
    assert sum(flags.values()) == 1, "only the broken field should raise a flag"
    assert all(math.isnan(features[f]) for f in nan_features)
    assert features["sensor_consistency"] == 0.839, "the rest of the record is still used"


def test_garbage_record_never_raises():
    features, flags = build_features({"session_id": "x", "event_ts": 42, "sensor_payload": {"not": "a string"}})
    assert list(features) == FEATURES
    assert flags["ts_invalid"] and flags["payload_invalid"] and flags["numeric_invalid"] and flags["ua_unparsed"]


def test_unknown_values_are_counted_not_rejected():
    features, _ = build_features({**GOOD, "granted_permissions": "sms;bluetooth",
                                  "sensor_payload": '{"thermo":{"mean":0,"var":1,"n":3}}'})
    assert features["n_perms"] == 2 and features["perm_sms"] == 1
    assert features["n_sensors"] == 1 and features["has_gyro"] == 0


def test_three_ua_formats_normalise_the_same():
    parsed = [parse_ua(s) for s in ["gcapp-4.8.1-BETA os_b", "OS_B GCApp v4.8.1 [beta]", "GCApp/4.8.1 (os_b; build=beta)"]]
    assert parsed == [{"version": "4.8.1", "os": "os_b", "channel": "beta"}] * 3
