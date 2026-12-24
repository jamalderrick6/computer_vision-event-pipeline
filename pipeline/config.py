import os
from pathlib import Path

# Default: the dev cluster from scripts/devdb.sh (port 5433). Never 5432, which another service
# may own on a developer machine; use DATABASE_URL for anything else (e.g. docker-compose).
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    f"postgresql+psycopg://pipeline@127.0.0.1:{os.environ.get('PIPELINE_PGPORT', '5433')}"
    "/pipeline_dev",
)
EXPORT_DIR = os.environ.get(
    "EXPORT_DIR", str(Path(__file__).resolve().parents[1] / "data" / "exports")
)
YOLO_WEIGHTS = os.environ.get("YOLO_WEIGHTS", "models/yolo11n.pt")
TRIGGERS_PATH = os.environ.get("TRIGGERS_PATH", "config/triggers.yaml")

# Class stability of a track, from its per-second observations (track_seen events):
#   insufficient_observations: fewer than CLASS_MIN_OBS observations (too few to judge)
#   class_uncertain:           >= CLASS_MIN_OBS observations and top-class share < CLASS_MIN_SHARE
#   stable:                    otherwise
# 3 and 0.75 are starting values, not tuned; see README Known limits.
CLASS_MIN_OBS = 3
CLASS_MIN_SHARE = 0.75

# Track direction (image axes) from the first and last observation of a track in an episode.
# Movement shorter than this fraction of the mean bbox height counts as "little_movement".
DIRECTION_MIN_MOVE = 0.5

# Report writer. The model is overridable; the key is read from ANTHROPIC_API_KEY only.
REPORT_MODEL = os.environ.get(
    "REPORT_MODEL", "claude-sonnet-5-5"
)  # Opus: REPORT_MODEL=claude-opus-5-5
REPORT_EFFORT = os.environ.get("REPORT_EFFORT", "medium")
# writer-v1 = the original prompt/input; writer-v2 adds the precomputed "aggregates" block
REPORT_PROMPT_VERSION = os.environ.get("REPORT_PROMPT_VERSION", "writer-v2")
REPORT_MAX_TOKENS = 16000
