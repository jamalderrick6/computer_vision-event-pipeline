"""Per-track class summary. The detector re-labels one vehicle (car/truck/bus) between frames, so
statements use the track's MOST FREQUENT class, and the claim check marks a class statement
`uncertain` when the track changes class often."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from pipeline import config

STABLE = "stable"
CLASS_UNCERTAIN = "class_uncertain"
INSUFFICIENT = "insufficient_observations"


@dataclass(frozen=True)
class TrackClass:
    track_id: int
    dominant: str
    share: float  # dominant count / observations
    observations: int
    changes: int  # adjacent observations whose class differs, in time order
    counts: dict[str, int]
    state: str  # STABLE | CLASS_UNCERTAIN | INSUFFICIENT


def summarize_track_classes(
    events: Iterable,
    min_share: float = config.CLASS_MIN_SHARE,
    min_obs: int = config.CLASS_MIN_OBS,
) -> dict[int, TrackClass]:
    """Uses `track_seen` events only (one per track per second), so each second counts once.
    Ties go to the class observed first. Needs .kind .track_id .cls .video_time_seconds."""
    per: dict[int, list] = defaultdict(list)
    for e in events:
        if e.kind == "track_seen" and e.track_id is not None:
            per[e.track_id].append(e)
    out: dict[int, TrackClass] = {}
    for tid, evs in per.items():
        evs.sort(key=lambda e: e.video_time_seconds)
        seq = [e.cls for e in evs]
        counts = Counter(seq)
        top = max(counts.values())
        dominant = next(c for c in seq if counts[c] == top)
        share = top / len(seq)
        changes = sum(1 for a, b in zip(seq, seq[1:], strict=False) if a != b)
        if len(seq) < min_obs:
            state = INSUFFICIENT
        elif share < min_share:
            state = CLASS_UNCERTAIN
        else:
            state = STABLE
        out[tid] = TrackClass(tid, dominant, share, len(seq), changes, dict(counts), state)
    return out


def track_class_summaries(session, camera_id: str, video_path: str, track_ids) -> dict:
    """Class summaries of whole tracks (all their per-second observations in that video). The
    writer and the claim check both call this, so they always agree on a track's class state."""
    from sqlalchemy import select

    from pipeline.models import Event

    ids = sorted(set(track_ids))
    if not ids:
        return {}
    seen = session.scalars(
        select(Event).where(
            Event.camera_id == camera_id, Event.kind == "track_seen", Event.track_id.in_(ids)
        )
    ).all()
    return summarize_track_classes(e for e in seen if e.clip_ref["path"] == video_path)


def track_direction(events: Iterable) -> tuple[str, list[int]]:
    """Image-axis direction of one track from its first and last event (by video time), using bbox
    centres. Returns (label, [first_event_id, last_event_id]).
    Labels: down_frame, up_frame, left_frame, right_frame, and the diagonals down_right_frame,
    down_left_frame, up_right_frame, up_left_frame (8 sectors of 45 degrees, image axes: x right,
    y down), plus little_movement and unknown (fewer than two distinct times).
    Needs .id .video_time_seconds .bbox ([x1, y1, x2, y2]). Pure; the claim check reuses it."""
    obs = sorted(events, key=lambda e: (e.video_time_seconds, e.id))
    if len(obs) < 2 or obs[0].video_time_seconds == obs[-1].video_time_seconds:
        return "unknown", []
    a, b = obs[0], obs[-1]
    ax, ay = (a.bbox[0] + a.bbox[2]) / 2, (a.bbox[1] + a.bbox[3]) / 2
    bx, by = (b.bbox[0] + b.bbox[2]) / 2, (b.bbox[1] + b.bbox[3]) / 2
    dx, dy = bx - ax, by - ay
    height = ((a.bbox[3] - a.bbox[1]) + (b.bbox[3] - b.bbox[1])) / 2
    ids = [a.id, b.id]
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < config.DIRECTION_MIN_MOVE * height:
        return "little_movement", ids
    # A component counts when it is at least sin(22.5 deg) of the movement (45-degree sectors).
    tol = 0.3827 * dist
    vert = ("down" if dy > 0 else "up") if abs(dy) >= tol else ""
    horiz = ("right" if dx > 0 else "left") if abs(dx) >= tol else ""
    return "_".join(p for p in (vert, horiz) if p) + "_frame", ids


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.tracks")
    ap.add_argument("--camera-id", required=True)
    ap.add_argument("--min-share", type=float, default=config.CLASS_MIN_SHARE)
    args = ap.parse_args(argv)
    from sqlalchemy import select

    from pipeline.db import make_engine, make_session_factory
    from pipeline.models import Event

    with make_session_factory(make_engine())() as s:
        evs = s.scalars(
            select(Event).where(Event.camera_id == args.camera_id, Event.kind == "track_seen")
        ).all()
    tcs = summarize_track_classes(evs, args.min_share)
    multi = [t for t in tcs.values() if len(t.counts) > 1]
    states = Counter(t.state for t in tcs.values())
    print(f"camera={args.camera_id} min_share={args.min_share} min_obs={config.CLASS_MIN_OBS}")
    print(f"tracks={len(tcs)}  with>1 class={len(multi)}  states={dict(states)}")
    print("dominant class counts:", dict(Counter(t.dominant for t in tcs.values())))
    for t in sorted(multi, key=lambda t: t.share)[:8]:
        print(f"  track {t.track_id}: {t.counts} share={t.share:.2f} changes={t.changes} {t.state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
