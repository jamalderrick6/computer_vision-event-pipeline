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
