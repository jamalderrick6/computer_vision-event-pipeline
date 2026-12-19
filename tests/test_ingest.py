from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from pipeline.detector import Detection, FrameResult
from pipeline.ingest import ingest
from pipeline.models import Event
from pipeline.rules import CameraRules, Rule

START = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


class StubDetector:
    """Scripted detections: track 1 'person' moves down across y=25 on frames 4->5;
    track 2 'car' present only on frames 0-2."""

    def track(self, video_path, vid_stride=1):
        for i in range(30):
            dets = []
            if 0 <= i <= 29:
                dets.append(Detection(1, "person", 0.9, (10, 2 * i, 14, 2 * i + 4)))
            if i <= 2:
                dets.append(Detection(2, "car", 0.8, (40, 5, 50, 15)))
            yield FrameResult(i, tuple(dets))


RULES = CameraRules(
    rules=(Rule("gate", "line_crossing", ("person",), ((0.0, 25.0), (30.0, 25.0))),)
)


def test_ingest_fills_events(session, tiny_video):
    stats = ingest(session, StubDetector(), tiny_video, "cam1", START, rules=RULES)
    ev = session.scalars(select(Event)).all()
    kinds = [e.kind for e in ev]
    # 3 s video at 10 fps: track 1 on every second (0,1,2) -> 3 track_seen; track 2 in sec 0 -> 1
    assert kinds.count("track_seen") == 4
    assert kinds.count("first_seen") == 2
    assert kinds.count("last_seen") == 2
    assert kinds.count("line_crossing") == 1
    assert stats["events"] == len(ev) == 9
    assert stats["frames_processed"] == 30
    crossing = next(e for e in ev if e.kind == "line_crossing")
    assert crossing.rule_name == "gate" and crossing.track_id == 1
    # centre y = 2i+2 crosses 25 between i=11 (24) and i=12 (26) -> frame 12 -> t = 1.2 s
    assert crossing.video_time_seconds == pytest.approx(1.2)
    assert (crossing.wall_time.replace(tzinfo=UTC) - START).total_seconds() == pytest.approx(1.2)
    assert crossing.clip_ref["path"] == tiny_video and "bytes" not in crossing.clip_ref


def test_wall_time_from_start(session, tiny_video):
    ingest(session, StubDetector(), tiny_video, "cam1", START)
    last = session.scalars(
        select(Event).where(Event.kind == "last_seen", Event.track_id == 2)
    ).one()
    assert last.video_time_seconds == pytest.approx(0.2)
    assert (last.wall_time.replace(tzinfo=UTC) - START).total_seconds() == pytest.approx(0.2)


def test_reingest_refused_without_replace(session, tiny_video):
    ingest(session, StubDetector(), tiny_video, "cam1", START)
    with pytest.raises(RuntimeError):
        ingest(session, StubDetector(), tiny_video, "cam1", START)
    ingest(session, StubDetector(), tiny_video, "cam1", START, replace=True)
    assert len(session.scalars(select(Event).where(Event.kind == "first_seen")).all()) == 2


def test_missing_video(session):
    with pytest.raises(FileNotFoundError):
        ingest(session, StubDetector(), "nope.mp4", "cam1", START)


class StridedStub:
    """Mimics the real detector: yields every Nth frame, frame_index = ORIGINAL index."""

    def __init__(self):
        self.seen_stride = None

    def track(self, video_path, vid_stride=1):
        self.seen_stride = vid_stride
        for i in range(0, 30, vid_stride):
            yield FrameResult(i, (Detection(1, "car", 0.9, (10, 5, 20, 15)),))


def test_vid_stride_keeps_original_timeline(session, tiny_video):
    det = StridedStub()
    stats = ingest(session, det, tiny_video, "cam1", START, vid_stride=2)
    assert det.seen_stride == 2
    assert stats["vid_stride"] == 2 and stats["frames_processed"] == 15
    assert stats["source_fps"] == 10.0
    last = session.scalars(select(Event).where(Event.kind == "last_seen")).one()
    assert last.video_time_seconds == pytest.approx(2.8)  # frame 28 / 10 fps, not 14 / 10
