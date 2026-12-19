import os

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://pipeline:pipeline@127.0.0.1:5432/pipeline"
)
YOLO_WEIGHTS = os.environ.get("YOLO_WEIGHTS", "models/yolo11n.pt")
TRIGGERS_PATH = os.environ.get("TRIGGERS_PATH", "config/triggers.yaml")

# A track is "class-uncertain" when its most frequent class covers less than this share of its
# per-second observations. 0.75 is a starting choice, not a tuned value; see README Known limits.
CLASS_MIN_SHARE = 0.75
