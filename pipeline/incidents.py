"""Phase 2: incident assembly from line_crossing / zone_entry events, plus ffmpeg clips.

CLI:
  python -m pipeline.incidents preview --camera-id cam_day   # counts only, writes nothing
  python -m pipeline.incidents build   --camera-id cam_day [--replace] [--no-clips]
  python -m pipeline.incidents list    [--camera-id cam_day]
"""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from sqlalchemy import delete, select

from pipeline import config
from pipeline.models import Event, Incident, IncidentEvent, Report
from pipeline.rules import CameraRules, load_rules
from pipeline.tracks import summarize_track_classes

TRIGGER_KINDS = ("line_crossing", "zone_entry")


@dataclass(frozen=True)
class Trigger:
    event_id: int | None
    video_path: str
    t: float
    wall_time: datetime
    rule_name: str
    kind: str


@dataclass
class IncidentSpec:
    video_path: str
    start_s: float
    end_s: float
    wall_start: datetime
    wall_end: datetime
    rule_names: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    trigger_event_ids: list[int | None] = field(default_factory=list)

    @property
    def trigger_name(self) -> str:
        return ",".join(sorted(set(self.rule_names)))

    @property
    def trigger_type(self) -> str:
        k = sorted(set(self.kinds))
        return k[0] if len(k) == 1 else "mixed"


def assemble(
    triggers: list[Trigger],
    before_s: float,
    after_s: float,
    max_incident_s: float,
    durations: dict[str, float] | None = None,
) -> list[IncidentSpec]:
    """Each trigger opens a window [t - before, t + after]. Overlapping windows merge into one
    incident, unless the merged incident would exceed max_incident_s: then a new incident starts
    (its window may overlap the previous one, so context is never cut). Pure function."""
    durations = durations or {}
    specs: list[IncidentSpec] = []
    cur: IncidentSpec | None = None
    for tr in sorted(triggers, key=lambda x: (x.video_path, x.t, x.rule_name)):
        ws = max(0.0, tr.t - before_s)
        we = tr.t + after_s
        if tr.video_path in durations:
            we = min(we, durations[tr.video_path])
        wall0 = tr.wall_time - timedelta(seconds=tr.t - ws)
        wall1 = tr.wall_time + timedelta(seconds=we - tr.t)
        if (
            cur is not None
            and cur.video_path == tr.video_path
            and ws <= cur.end_s
            and (we - cur.start_s) <= max_incident_s
        ):
            if we > cur.end_s:
                cur.end_s, cur.wall_end = we, wall1
        else:
            cur = IncidentSpec(tr.video_path, ws, we, wall0, wall1)
            specs.append(cur)
        cur.rule_names.append(tr.rule_name)
        cur.kinds.append(tr.kind)
        cur.trigger_event_ids.append(tr.event_id)
    return specs


def video_duration(path: str) -> float | None:
    cap = cv2.VideoCapture(path)
    try:
        fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        return n / fps if fps and n else None
    finally:
        cap.release()


def extract_clip(video: str, start_s: float, end_s: float, out_path: str) -> None:
    """Re-encoded (accurate cut), audio dropped, scaled to at most 1280 px wide.
    NOTE: pixel coordinates in the clip are NOT the original frame's coordinates."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-to",
        f"{end_s:.3f}",
        "-i",
        video,
        "-an",
        "-vf",
        "scale='min(1280,iw)':-2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "26",
        "-movflags",
        "+faststart",
        out_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _triggers(session, camera_id: str, exclude: frozenset[str] = frozenset()) -> list[Trigger]:
    q = select(Event).where(Event.camera_id == camera_id, Event.kind.in_(TRIGGER_KINDS))
    if exclude:
        q = q.where(Event.rule_name.not_in(exclude))
    return [
        Trigger(e.id, e.clip_ref["path"], e.video_time_seconds, e.wall_time, e.rule_name, e.kind)
        for e in session.scalars(q)
    ]


def _durations(triggers: list[Trigger]) -> dict[str, float]:
    out = {}
    for p in {t.video_path for t in triggers}:
        d = video_duration(p) if Path(p).is_file() else None
        if d:
            out[p] = d
    return out


def preview(session, camera_id: str, rules: CameraRules) -> dict:
    """Counts only. Per rule: its trigger events, distinct tracks, and how many incidents that rule
    would produce ALONE; then the combined count. Nothing is written."""
    trig = _triggers(session, camera_id)
    dur = _durations(trig)
    tcs = summarize_track_classes(
        session.scalars(
            select(Event).where(Event.camera_id == camera_id, Event.kind == "track_seen")
        )
    )
    out: dict = {"camera_id": camera_id, "rules": {}}
    for r in rules.rules:
        mine = [t for t in trig if t.rule_name == r.name]
        ids = {
            e.track_id
            for e in session.scalars(
                select(Event).where(Event.camera_id == camera_id, Event.rule_name == r.name)
            )
        }
        specs = assemble(mine, rules.before_s, rules.after_s, rules.max_incident_s, dur)
        out["rules"][r.name] = {
            "type": r.type,
            "comparison_only": r.comparison_only,
            "trigger_events": len(mine),
            "tracks": len(ids),
            "incidents_alone": len(specs),
            "dominant_class_of_tracks": dict(Counter(tcs[i].dominant for i in ids if i in tcs)),
            "class_states_of_tracks": dict(Counter(tcs[i].state for i in ids if i in tcs)),
        }
    skip = {r.name for r in rules.rules if r.comparison_only}
    real = [t for t in trig if t.rule_name not in skip]
    out["combined_incidents"] = len(
        assemble(real, rules.before_s, rules.after_s, rules.max_incident_s, dur)
    )
    out["combined_incl_comparison"] = len(
        assemble(trig, rules.before_s, rules.after_s, rules.max_incident_s, dur)
    )
    combined = assemble(real, rules.before_s, rules.after_s, rules.max_incident_s, dur)
    out["windows"] = [(round(s.start_s, 1), round(s.end_s, 1), s.trigger_name) for s in combined]
    return out


def build_incidents(
    session,
    camera_id: str,
    rules: CameraRules,
    *,
    make_clips: bool = True,
    replace: bool = False,
    clip_dir: str = "data/clips",
) -> list[Incident]:
    skip = frozenset(r.name for r in rules.rules if r.comparison_only)
    trig = _triggers(session, camera_id, skip)
    specs = assemble(trig, rules.before_s, rules.after_s, rules.max_incident_s, _durations(trig))
    old = session.scalars(select(Incident).where(Incident.camera_id == camera_id)).all()
    if old:
        if not replace:
            raise RuntimeError(f"{len(old)} episodes already exist for {camera_id}; pass --replace")
        ids = [i.id for i in old]
        if session.scalars(select(Report.id).where(Report.incident_id.in_(ids))).first():
            raise RuntimeError("cannot replace episodes that already have reports")
        session.execute(delete(IncidentEvent).where(IncidentEvent.incident_id.in_(ids)))
        session.execute(delete(Incident).where(Incident.id.in_(ids)))
        session.flush()
    made: list[Incident] = []
    for sp in specs:
        inc = Incident(
            camera_id=camera_id,
            trigger_name=sp.trigger_name,
            trigger_type=sp.trigger_type,
            window_start_s=sp.start_s,
            window_end_s=sp.end_s,
            wall_start=sp.wall_start,
            wall_end=sp.wall_end,
        )
        session.add(inc)
        session.flush()
        for ev in session.scalars(
            select(Event).where(
                Event.camera_id == camera_id,
                Event.video_time_seconds >= sp.start_s,
                Event.video_time_seconds <= sp.end_s,
            )
        ):
            # Comparison-only rule events stay in `events` but never belong to an episode, so the
            # writer cannot see or cite them.
            if ev.rule_name in skip:
                continue
            if ev.clip_ref["path"] == sp.video_path:
                session.add(IncidentEvent(incident_id=inc.id, event_id=ev.id))
        if make_clips:
            out = str(Path(clip_dir) / f"{camera_id}_incident{inc.id}.mp4")
            extract_clip(sp.video_path, sp.start_s, sp.end_s, out)
            inc.clip_ref = {
                "path": out,
                "start_s": sp.start_s,
                "end_s": sp.end_s,
                "source": sp.video_path,
            }
        made.append(inc)
    session.commit()
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.incidents")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preview", "build", "list"):
        p = sub.add_parser(name)
        p.add_argument("--camera-id", required=name != "list")
        if name != "list":
            p.add_argument("--rules", default=config.TRIGGERS_PATH)
    sub.choices["build"].add_argument("--replace", action="store_true")
    sub.choices["build"].add_argument("--no-clips", action="store_true")
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory

    with make_session_factory(make_engine())() as s:
        if args.cmd == "list":
            q = select(Incident).order_by(Incident.camera_id, Incident.window_start_s)
            if args.camera_id:
                q = q.where(Incident.camera_id == args.camera_id)
            for i in s.scalars(q):
                n = s.query(IncidentEvent).filter_by(incident_id=i.id).count()
                print(
                    f"#{i.id} {i.camera_id} {i.trigger_type}:{i.trigger_name} "
                    f"{i.window_start_s:.1f}-{i.window_end_s:.1f}s events={n} "
                    f"clip={(i.clip_ref or {}).get('path')}"
                )
            return 0
        rules = load_rules(args.rules).get(args.camera_id)
        if rules is None or not rules.rules:
            print(f"no rules for {args.camera_id} in {args.rules}")
            return 2
        if args.cmd == "preview":
            res = preview(s, args.camera_id, rules)
            print(
                f"camera={res['camera_id']} window=-{rules.before_s}s/+{rules.after_s}s "
                f"max_incident={rules.max_incident_s}s"
            )
            for name, r in res["rules"].items():
                tag = " [comparison only]" if r["comparison_only"] else ""
                print(
                    f"  rule {name} ({r['type']}){tag}: trigger_events={r['trigger_events']} "
                    f"tracks={r['tracks']} episodes_alone={r['incidents_alone']}"
                )
                print(
                    f"      track dominant class: {r['dominant_class_of_tracks']}  "
                    f"class states: {r['class_states_of_tracks']}"
                )
            print(
                f"  combined episodes (comparison-only rules excluded): {res['combined_incidents']}"
            )
            if res["combined_incl_comparison"] != res["combined_incidents"]:
                print(
                    "  combined episodes incl. comparison-only rules: "
                    f"{res['combined_incl_comparison']}"
                )
            for w in res["windows"]:
                print(f"    {w[0]}-{w[1]}s  {w[2]}")
            return 0
        made = build_incidents(
            s, args.camera_id, rules, make_clips=not args.no_clips, replace=args.replace
        )
        print(f"built {len(made)} episodes for {args.camera_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
