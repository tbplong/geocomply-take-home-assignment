"""Settings shared by the producer, the scorer and the export. Anything machine-specific comes from the environment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
MODEL_PATH = ROOT / os.environ.get("MODEL_PATH", "models/model.joblib")  # relative to ROOT; an absolute path is kept
STREAM_CSV = ROOT / "stream_sessions.csv"
REPLAY_RATE = float(os.environ.get("REPLAY_RATE", "200"))  # sessions per second; 0 = as fast as possible

SESSIONS = "sessions"            # raw sessions, written by the producer
SCORES = "scores"                # one scored record per session, written by the scorer
DEAD_LETTERS = "sessions:dead"   # messages the scorer could not score, with the error
GROUP = "scorers"                # consumer group: every scorer instance shares the work
