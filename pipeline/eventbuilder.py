"""Turn per-frame detections into event rows. Pure logic, no DB or video access."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from pipeline.detector import FrameResult
from pipeline.rules import CameraRules, RuleState, evaluate


@dataclass
class EventRow:
    camera_id: str
    kind: str
    rule_name: str | None
    video_time_seconds: float
    wall_time: datetime
    track_id: int
    cls: str
    confidence: float
    bbox: list[float]
    clip_ref: dict


def build_events(
    frames: Iterable[FrameResult],
    *,
    fps: float,
    camera_id: str,
    start_time: datetime,
    video_path: str,
    rules: CameraRules | None = None,
) -> list[EventRow]:
    """Per track: first_seen, last_seen, one track_seen per whole video second in which the track
    appears (its first detection in that second), plus line_crossing / zone_entry events evaluated
    on every frame. clip_ref points at the source video and the second the event falls in."""
    state = RuleState()
    rule_list = rules.rules if rules else ()
    seen_seconds: set[tuple[int, int]] = set()
    first: dict[int, EventRow] = {}
    last: dict[int, tuple[float, object, str]] = {}  # tid -> (t, detection, cls)
    out: list[EventRow] = []

    def row(kind, t, d, rule=None):
        sec = int(t)
        return EventRow(
            camera_id=camera_id,
            kind=kind,
            rule_name=rule,
            video_time_seconds=t,
            wall_time=start_time + timedelta(seconds=t),
            track_id=d.track_id,
            cls=d.cls,
            confidence=d.confidence,
            bbox=list(d.bbox),
            clip_ref={"path": video_path, "start_s": float(sec), "end_s": float(sec + 1)},
        )

    for fr in frames:
        t = fr.frame_index / fps
        for d in fr.detections:
            if d.track_id not in first:
                first[d.track_id] = row("first_seen", t, d)
            last[d.track_id] = (t, d, d.cls)
            key = (d.track_id, int(t))
            if key not in seen_seconds:
                seen_seconds.add(key)
                out.append(row("track_seen", t, d))
            for name in evaluate(rule_list, state, d.track_id, d.cls, d.bbox):
                rtype = next(r.type for r in rule_list if r.name == name)
                out.append(row(rtype, t, d, rule=name))

    for tid, ev in first.items():
        out.append(ev)
        t, d, _ = last[tid]
        out.append(row("last_seen", t, d))
    out.sort(key=lambda e: (e.video_time_seconds, e.track_id, e.kind))
    return out
