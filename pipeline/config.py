import os

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://pipeline:pipeline@127.0.0.1:5432/pipeline"
)
YOLO_WEIGHTS = os.environ.get("YOLO_WEIGHTS", "models/yolo11n.pt")
TRIGGERS_PATH = os.environ.get("TRIGGERS_PATH", "config/triggers.yaml")
