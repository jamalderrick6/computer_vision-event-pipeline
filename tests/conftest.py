import cv2
import numpy as np
import pytest
from sqlalchemy import StaticPool, create_engine

from pipeline import config
from pipeline.db import make_session_factory
from pipeline.models import Base


@pytest.fixture
def session():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def tiny_video(tmp_path):
    """Generated 64x48 10 fps, 3 s video; a white square moves right. A few KB, not committed."""
    path = tmp_path / "tiny.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(30):
        f = np.zeros((48, 64, 3), np.uint8)
        cv2.rectangle(f, (2 * i, 10), (2 * i + 8, 18), (255, 255, 255), -1)
        w.write(f)
    w.release()
    assert path.stat().st_size > 0
    return str(path)


@pytest.fixture(autouse=True)
def _exports_go_to_tmp(tmp_path, monkeypatch):
    """draft and claimcheck runs export automatically: never into the real data/exports."""
    monkeypatch.setattr(config, "EXPORT_DIR", str(tmp_path / "exports"))
