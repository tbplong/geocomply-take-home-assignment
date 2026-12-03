"""Print the `scores` stream as CSV, oldest first.

    python -m src.export > output/scores.csv
"""
import csv
import sys

import redis

from src.config import REDIS_URL, SCORES
from src.scorer import OUTPUT_COLUMNS


def main():
    r = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    writer = csv.DictWriter(sys.stdout, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    start = "-"
    while batch := r.xrange(SCORES, min=start, count=1000):
        writer.writerows(fields for _, fields in batch)
        start = "(" + batch[-1][0]  # exclusive: continue after the last id


if __name__ == "__main__":
    main()
