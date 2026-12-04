"""Score every session from the Redis stream `sessions` and write the result to the stream `scores`.

    python -m src.scorer

Runs as one consumer of the group `scorers`; start more instances to share the load.
Reads up to BATCH messages at a time: each message is parsed on its own, the model runs once per batch.
- A broken field is scored anyway (the model imputes it) and named in `flags`.
- A message that cannot be scored at all goes to `sessions:dead` with the error; the rest of the batch is scored.
- The batch's outputs, dead letters and acknowledgements are written in one Redis transaction, so a crashed
  scorer neither loses nor duplicates a session: unacknowledged messages are re-read on restart.
- If the model will not load, the scorer exits with an error; sessions wait in Redis until it is fixed.
"""
import json
import logging
import math
import socket
import sys
import time
from collections import Counter

import joblib
import pandas as pd
import redis
import sklearn

from src.config import DEAD_LETTERS, GROUP, MODEL_PATH, REDIS_URL, SCORES, SESSIONS
from src.features import FEATURES, _text, build_features

OUTPUT_COLUMNS = ["session_id", "account_id", "risk_score", "alert", "alert_reason", "flags", "latency_ms", "model_version"]
BATCH = 100
REPORT_EVERY = 1000
# Fail closed: imputed medians look like normal traffic, so a record missing several model inputs would get a
# low score (a stripped record would pass). Above MAX_IMPUTED such inputs it is alerted for review instead.
MAX_IMPUTED = 1
NATURALLY_MISSING = {"sensor_consistency"}  # missing in 4% of training sessions; every other input never is

log = logging.getLogger("scorer")


def load_model(path):
    artifact = joblib.load(path)
    if artifact["features"] != FEATURES:
        raise ValueError("the model was trained on different features than src/features.py builds")
    if artifact["sklearn_version"] != sklearn.__version__:
        log.warning("model saved with scikit-learn %s, running %s", artifact["sklearn_version"], sklearn.__version__)
    return artifact


def parse(fields):
    """(session_id, account_id, features, flags) of one stream message. Raises only if it cannot be scored at all."""
    record = json.loads(fields["data"])
    if not isinstance(record, dict):
        raise ValueError("message data is not a JSON object")
    session_id = _text(record.get("session_id"))
    if session_id is None:
        raise ValueError("no session_id")
    features, flags = build_features(record)
    return session_id, _text(record.get("account_id")) or "", features, flags


def alert_reason(risk, features, threshold):
    """"broken_record" if too many inputs had to be imputed to trust the score, "risk" above the threshold, else ""."""
    imputed = sum(math.isnan(x) for name, x in features.items() if name not in NATURALLY_MISSING)
    if imputed > MAX_IMPUTED:
        return "broken_record"
    return "risk" if risk >= threshold else ""


def score_batch(artifact, messages):
    """Split [(message_id, fields)] into scored outputs and dead letters, both as [(message_id, record)]."""
    parsed, dead = [], []
    for msg_id, fields in messages:
        try:
            parsed.append((msg_id, *parse(fields or {})))
        except Exception as e:  # anything a bad message can trigger: it must not stop the stream
            dead.append((msg_id, {"source_id": msg_id, "error": repr(e)[:500],
                                  "data": str((fields or {}).get("data", ""))[:10_000]}))
    if not parsed:
        return [], dead
    # Safe as one call: build_features only returns finite numbers or NaN.
    risks = artifact["model"].predict_proba(pd.DataFrame([p[3] for p in parsed], columns=FEATURES))[:, 1]
    now_ms = int(time.time() * 1000)
    scored = []
    for (msg_id, session_id, account_id, features, flags), risk in zip(parsed, risks):
        reason = alert_reason(risk, features, artifact["threshold"])
        scored.append((msg_id, {
            "session_id": session_id,
            "account_id": account_id,
            "risk_score": round(float(risk), 6),
            "alert": int(reason != ""),
            "alert_reason": reason,
            "flags": ";".join(name for name, raised in flags.items() if raised),
            "latency_ms": now_ms - int(msg_id.split("-")[0]),  # since the message entered Redis
            "model_version": artifact["trained_at"],
        }))
    return scored, dead


def publish(r, messages, scored, dead, counts):
    """Write outputs and dead letters and acknowledge the batch in one transaction (all or nothing), then log it."""
    with r.pipeline(transaction=True) as tx:
        for _, out in scored:
            tx.xadd(SCORES, out)
        for _, out in dead:
            tx.xadd(DEAD_LETTERS, out)
        tx.xack(SESSIONS, GROUP, *(msg_id for msg_id, _ in messages))
        tx.execute()
    for _, out in scored:
        if out["alert_reason"] == "broken_record":
            log.warning("session %s too broken to trust its score (%s): alerted for review", out["session_id"], out["flags"])
        elif out["flags"]:
            log.warning("session %s scored with broken fields: %s", out["session_id"], out["flags"])
    for msg_id, out in dead:
        log.error("message %s sent to %s: %s", msg_id, DEAD_LETTERS, out["error"])
    counts.update(scored=len(scored), alerts=sum(o["alert"] for _, o in scored),
                  review=sum(o["alert_reason"] == "broken_record" for _, o in scored),
                  flagged=sum(bool(o["flags"]) for _, o in scored), dead=len(dead))


def report(r, counts, busy):
    lag = next((g["lag"] for g in r.xinfo_groups(SESSIONS) if g["name"] == GROUP), None)
    log.info("%s: scored %d (alerts %d, %d of them broken records; broken fields %d), dead letters %d, waiting in stream %s",
             "progress" if busy else "caught up",
             counts["scored"], counts["alerts"], counts["review"], counts["flagged"], counts["dead"], lag)


def join_group(r):
    try:
        r.xgroup_create(SESSIONS, GROUP, id="0", mkstream=True)  # "0": a late scorer still gets the whole stream
    except redis.ResponseError as e:
        if "BUSYGROUP" not in str(e):  # the group already exists: fine
            raise


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        artifact = load_model(MODEL_PATH)
    except Exception as e:
        log.critical("cannot load model %s: %r. Exiting; sessions stay queued in Redis.", MODEL_PATH, e)
        sys.exit(1)
    log.info("model %s loaded (trained %s, alert threshold %.3f)", MODEL_PATH.name, artifact["trained_at"], artifact["threshold"])

    r = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    join_group(r)
    consumer = socket.gethostname()
    log.info("consuming %s as %s/%s", SESSIONS, GROUP, consumer)

    counts, reported = Counter(), 0
    read_from = "0"  # first, messages this consumer took before a crash and never acknowledged
    while True:
        reply = r.xreadgroup(GROUP, consumer, {SESSIONS: read_from}, count=BATCH, block=2000)
        messages = reply[0][1] if reply else []
        if read_from == "0" and not messages:
            read_from = ">"  # backlog done, now only new messages
            continue
        if messages:
            publish(r, messages, *score_batch(artifact, messages), counts)

        done = counts["scored"] + counts["dead"]
        if done - reported >= REPORT_EVERY or (not messages and done > reported):
            report(r, counts, busy=bool(messages))
            reported = done


if __name__ == "__main__":
    main()
