"""CLI: python -m pipeline.ingest --video PATH --camera-id cam1 --start-time ISO8601"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
from sqlalchemy import func, select

from pipeline import config
from pipeline.detector import Detector
from pipeline.eventbuilder import build_events
from pipeline.models import Camera, Event
from pipeline.rules import CameraRules, load_rules


def video_fps(path: str) -> float:
    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if not fps or fps <= 0:
        raise ValueError(f"could not read fps from {path}")
    return float(fps)


def ingest(
    session,
    detector: Detector,
    video: str,
    camera_id: str,
    start_time: datetime,
    rules: CameraRules | None = None,
    replace: bool = False,
    vid_stride: int = 1,
) -> dict:
    """Run detection+tracking and store events. Returns measured stats (nothing estimated)."""
    video = str(video)
    if not Path(video).is_file():
        raise FileNotFoundError(video)
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=UTC)
    fps = video_fps(video)

    cam = session.get(Camera, camera_id)
    if cam is None:
        session.add(Camera(id=camera_id, name=camera_id, start_time=start_time))
        session.flush()

    existing = session.scalar(
        select(func.count())
        .select_from(Event)
        .where(Event.camera_id == camera_id, Event.clip_ref["path"].as_string() == video)
    )
    if existing:
        if not replace:
            raise RuntimeError(
                f"{existing} events already exist for {camera_id} / {video}; pass --replace"
            )
        session.query(Event).filter(
            Event.camera_id == camera_id, Event.clip_ref["path"].as_string() == video
        ).delete(synchronize_session=False)

    t0 = time.perf_counter()
    frame_count = 0

    def counted():
        nonlocal frame_count
        for fr in detector.track(video, vid_stride):
            frame_count += 1
            yield fr

    rows = build_events(
        counted(),
        fps=fps,
        camera_id=camera_id,
        start_time=start_time,
        video_path=video,
        rules=rules,
    )
    elapsed = time.perf_counter() - t0

    session.add_all(
        Event(
            camera_id=r.camera_id,
            kind=r.kind,
            rule_name=r.rule_name,
            video_time_seconds=r.video_time_seconds,
            wall_time=r.wall_time,
            track_id=r.track_id,
            cls=r.cls,
            confidence=r.confidence,
            bbox=r.bbox,
            clip_ref=r.clip_ref,
        )
        for r in rows
    )
    session.commit()
    by_kind: dict[str, int] = {}
    for r in rows:
        by_kind[r.kind] = by_kind.get(r.kind, 0) + 1
    return {
        "vid_stride": vid_stride,
        "source_fps": fps,
        "frames_processed": frame_count,
        "processing_fps": round(frame_count / elapsed, 2) if elapsed > 0 else None,
        "wall_seconds": round(elapsed, 2),
        "events": len(rows),
        "events_by_kind": by_kind,
        "tracks": len({r.track_id for r in rows}),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.ingest")
    ap.add_argument("--video", required=True)
    ap.add_argument("--camera-id", required=True)
    ap.add_argument(
        "--start-time", help="ISO8601 wall time of frame 0 (default: camera start_time)"
    )
    ap.add_argument("--vid-stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--replace", action="store_true", help="delete prior events for this video")
    ap.add_argument("--weights", default=config.YOLO_WEIGHTS)
    ap.add_argument("--rules", default=config.TRIGGERS_PATH)
    args = ap.parse_args(argv)

    if args.vid_stride < 1:
        ap.error("--vid-stride must be >= 1")
    if not Path(args.weights).is_file():
        print(
            f"weights not found at {args.weights}. Download is deliberately manual; see README.",
            file=sys.stderr,
        )
        return 2

    from pipeline.db import make_engine, make_session_factory
    from pipeline.detector import YoloByteTrackDetector

    rules = None
    if Path(args.rules).is_file():
        rules = load_rules(args.rules).get(args.camera_id)
    engine = make_engine()
    with make_session_factory(engine)() as session:
        if args.start_time:
            start = datetime.fromisoformat(args.start_time)
        else:
            cam = session.get(Camera, args.camera_id)
            if cam is None or cam.start_time is None:
                ap.error("no --start-time given and the camera has none registered")
            start = cam.start_time
        stats = ingest(
            session,
            YoloByteTrackDetector(args.weights),
            args.video,
            args.camera_id,
            start,
            rules=rules,
            replace=args.replace,
            vid_stride=args.vid_stride,
        )
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
