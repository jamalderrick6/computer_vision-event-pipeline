import os

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://pipeline:pipeline@127.0.0.1:5432/pipeline"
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
