"""Replay stream_sessions.csv into the Redis stream `sessions`, one message per row, at REPLAY_RATE rows/s.

    python -m src.producer

Each message carries the raw row as JSON, untouched: validating it is the scorer's job,
exactly as it would be for events arriving from real clients.
"""
import csv
import json
import logging
import time

import redis

from src.config import REDIS_URL, REPLAY_RATE, SESSIONS, STREAM_CSV

log = logging.getLogger("producer")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    r = redis.Redis.from_url(REDIS_URL)
    sent = 0
    start = time.monotonic()
    with open(STREAM_CSV, newline="", encoding="utf-8") as f:
        for sent, row in enumerate(csv.DictReader(f), 1):
            r.xadd(SESSIONS, {"data": json.dumps(row)})
            if sent % 1000 == 0:
                log.info("replayed %d sessions", sent)
            if REPLAY_RATE > 0:
                time.sleep(max(0.0, start + sent / REPLAY_RATE - time.monotonic()))
    log.info("done: replayed %d sessions from %s in %.1f s", sent, STREAM_CSV.name, time.monotonic() - start)


if __name__ == "__main__":
    main()
