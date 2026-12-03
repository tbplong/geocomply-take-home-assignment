"""The scorer must score broken records, and send to dead letters only what it cannot score at all."""
import json

import joblib
import pytest

from src.config import MODEL_PATH
from src.scorer import load_model, score_batch
from tests.test_features import GOOD

ARTIFACT = load_model(MODEL_PATH)


def message(record):
    return {"data": json.dumps(record)}


def test_good_and_broken_records_are_scored():
    scored, dead = score_batch(ARTIFACT, [
        ("1-0", message(GOOD)),
        ("2-0", message({**GOOD, "session_id": "s_2", "sensor_payload": '{"baro":{"mean":-1.0', "retry_count": "-"})),
    ])
    assert dead == []
    (_, good), (_, broken) = scored
    assert good["session_id"] == "s_1" and good["flags"] == "" and 0 <= good["risk_score"] <= 1
    assert broken["flags"] == "payload_invalid;numeric_invalid" and 0 <= broken["risk_score"] <= 1


@pytest.mark.parametrize("fields", [
    {"data": '{"session_id": "s_9", "sensor_pay'},   # truncated message
    {"data": "[1, 2]"},                              # not an object
    message({**GOOD, "session_id": ""}),             # nothing to attach a score to
    {"other": "x"},                                  # no data field
    None,                                            # entry deleted from the stream
])
def test_unscorable_message_goes_to_dead_letters_and_the_batch_survives(fields):
    scored, dead = score_batch(ARTIFACT, [("1-0", message(GOOD)), ("2-0", fields)])
    assert [m for m, _ in scored] == ["1-0"]
    assert [m for m, _ in dead] == ["2-0"] and dead[0][1]["error"]


def test_feature_mismatch_refuses_to_load(tmp_path):
    joblib.dump({**ARTIFACT, "features": ARTIFACT["features"][:-1]}, tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="different features"):
        load_model(tmp_path / "old.joblib")
