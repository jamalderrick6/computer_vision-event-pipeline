"""Phase 3: cited report draft for one episode (stored in the `incidents` table).

The writer sees ONLY structured events and per-track summaries, never video or images. Its output
must be a strict JSON array of {"text", "event_ids"}; anything else is rejected and retried.

CLI:
  python -m pipeline.writer input --incident-id N    # print the exact writer input; no network
  python -m pipeline.writer draft --incident-id N    # call the LLM (needs ANTHROPIC_API_KEY)
  python -m pipeline.writer show  --report-id N
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

from sqlalchemy import select

from pipeline import config
from pipeline.llm import AnthropicLLM, LLMClient
from pipeline.models import Event, Incident, IncidentEvent, Report, ReportStatement
from pipeline.tracks import INSUFFICIENT, summarize_track_classes, track_direction

log = logging.getLogger("pipeline.writer")

PROMPT_VERSION = "writer-v1"

SYSTEM_PROMPT = """\
You write short factual summaries of one time window ("episode") of video-analytics events from a \
single fixed camera. You receive JSON only: events and per-track summaries produced by an object \
detector and tracker. You never see video or images, so you know nothing beyond the JSON.

OUTPUT
Reply with a JSON array and nothing else: no prose, no markdown fences. Each element is an object \
with exactly two keys:
  "text": one short factual sentence.
  "event_ids": a non-empty array of integer ids copied from the "events" list that support the \
sentence. Cite the smallest set that supports it. Never cite an id that is not in "events".
Write 3 to 8 statements, one fact each. If the events support fewer, write fewer.

RULES
1. Report only what the events show: counts, directions, class mix and time spans. Do not infer \
intent, cause, speed, danger, identity or anything off-screen. Do not call the episode an \
incident, accident or violation.
2. Counts: count distinct track_id values and call them "tracked vehicles" (a track is the \
tracker's identity, not a verified vehicle).
3. Class: name a class (car, truck, bus, motorcycle, ...) only for a track whose class_state is \
"stable", and then only its "dominant_class". For a track whose class_state is \
"class_uncertain" or "insufficient_observations", write "a vehicle" and never name a class for \
it, even in a class mix. A class-mix statement may cover stable tracks only, e.g. "4 of the 6 \
tracked vehicles were consistently classified as cars".
4. Direction: use only the track's "direction" field, in image terms: down_frame = "moving \
down the frame", up_frame = "moving up the frame", left_frame / right_frame likewise, \
down_right_frame = "moving down and to the right in the frame" (same for the other \
diagonals), little_movement = "barely moved". If direction is "unknown", say nothing about \
direction. Never say toward or away \
from the camera, and never use compass or traffic terms.
5. Time: "video_s" is seconds from the start of the video file; "wall_utc" is UTC. A time span is \
the first and last time of the cited events. State a duration only as last minus first of the \
cited events.
6. Events of kind line_crossing or zone_entry record a configured rule firing, named in \
"rule_name". Describe them as "crossed line <rule_name>" or "entered zone <rule_name>".
7. Do not write a statement the events do not support.

INPUT
{"episode": {...}, "tracks": [...], "events": [...]}. Each track has class_state, dominant_class, \
class_counts, span_s, direction and the event_ids belonging to it."""


class DraftRejected(ValueError):
    """The writer's output broke the output contract."""


def _utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_writer_input(session, incident_id: int) -> dict:
    inc = session.get(Incident, incident_id)
    if inc is None:
        raise ValueError(f"no episode with id {incident_id}")
    members = session.scalars(
        select(Event)
        .join(IncidentEvent, IncidentEvent.event_id == Event.id)
        .where(IncidentEvent.incident_id == incident_id)
        .order_by(Event.video_time_seconds, Event.id)
    ).all()
    if not members:
        raise ValueError(f"episode {incident_id} has no events")
    paths = {e.clip_ref["path"] for e in members}
    if len(paths) > 1:
        raise ValueError(f"episode {incident_id} mixes videos: {sorted(paths)}")
    video_path = paths.pop()

    track_ids = sorted({e.track_id for e in members if e.track_id is not None})
    seen = session.scalars(
        select(Event).where(
            Event.camera_id == inc.camera_id,
            Event.kind == "track_seen",
            Event.track_id.in_(track_ids),
        )
    ).all()
    tcs = summarize_track_classes(e for e in seen if e.clip_ref["path"] == video_path)

    tracks = []
    for tid in track_ids:
        mine = [e for e in members if e.track_id == tid]
        tc = tcs.get(tid)
        direction, basis = track_direction(mine)
        tracks.append(
            {
                "track_id": tid,
                "class_state": tc.state if tc else INSUFFICIENT,
                "dominant_class": tc.dominant if tc else mine[0].cls,
                "class_counts": tc.counts if tc else {},
                "observations": tc.observations if tc else 0,
                "span_s": [
                    round(mine[0].video_time_seconds, 2),
                    round(mine[-1].video_time_seconds, 2),
                ],
                "first_wall_utc": _utc(mine[0].wall_time),
                "last_wall_utc": _utc(mine[-1].wall_time),
                "track_started_in_episode": any(e.kind == "first_seen" for e in mine),
                "track_ended_in_episode": any(e.kind == "last_seen" for e in mine),
                "direction": direction,
                "direction_event_ids": basis,
                "event_ids": [e.id for e in mine],
            }
        )
    events = []
    for e in members:
        row = {
            "id": e.id,
            "kind": e.kind,
            "video_s": round(e.video_time_seconds, 2),
            "wall_utc": _utc(e.wall_time),
            "track_id": e.track_id,
            "class": e.cls,
            "confidence": round(e.confidence, 2) if e.confidence is not None else None,
        }
        if e.rule_name:
            row["rule_name"] = e.rule_name
        events.append(row)
    return {
        "episode": {
            "episode_id": inc.id,
            "camera_id": inc.camera_id,
            "video_window_s": [round(inc.window_start_s, 2), round(inc.window_end_s, 2)],
            "window_wall_utc": [_utc(inc.wall_start), _utc(inc.wall_end)]
            if inc.wall_start
            else None,
            "triggered_by": inc.trigger_name.split(","),
        },
        "tracks": tracks,
        "events": events,
    }


def parse_statements(text: str, valid_ids: set[int]) -> list[dict]:
    """Strict contract: a non-empty JSON array of {"text": str, "event_ids": [int, ...]} with
    exactly those two keys, non-empty event_ids, every id in the episode. No fences, no prose."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DraftRejected(f"output is not valid JSON ({exc.msg} at char {exc.pos})") from exc
    if not isinstance(data, list) or not data:
        raise DraftRejected("output must be a non-empty JSON array of statements")
    out = []
    for i, item in enumerate(data, 1):
        if not isinstance(item, dict) or set(item) != {"text", "event_ids"}:
            raise DraftRejected(
                f"statement {i} must be an object with exactly 'text' and 'event_ids'"
            )
        t, ids = item["text"], item["event_ids"]
        if not isinstance(t, str) or not t.strip():
            raise DraftRejected(f"statement {i} has empty or non-string 'text'")
        if not isinstance(ids, list) or not ids:
            raise DraftRejected(f"statement {i} has no event_ids")
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
            raise DraftRejected(f"statement {i}: event_ids must be integers")
        unknown = sorted(set(ids) - valid_ids)
        if unknown:
            raise DraftRejected(f"statement {i} cites ids not in the episode's events: {unknown}")
        out.append({"text": t.strip(), "event_ids": list(dict.fromkeys(ids))})
    return out


def draft_report(session, llm: LLMClient, incident_id: int, *, max_retries: int = 2) -> Report:
    """Ask the writer for a cited draft. Up to 1 + max_retries attempts, each logged in
    reports.raw_output["attempts"] (with the raw text and token usage). A contract violation is
    retried with the reason appended; an exception from the LLM call aborts at once. If no attempt
    yields a valid draft the report is stored with status 'failed' and no statements."""
    inp = build_writer_input(session, incident_id)
    valid = {e["id"] for e in inp["events"]}
    base = "Episode data (JSON):\n" + json.dumps(inp, separators=(",", ":"))
    attempts: list[dict] = []
    statements: list[dict] | None = None
    note: str | None = None
    model = getattr(llm, "model", None)
    for n in range(1, max_retries + 2):
        user = (
            base
            if note is None
            else (
                f"{base}\n\nYour previous reply was rejected: {note}\n"
                "Reply again with only the JSON array."
            )
        )
        try:
            resp = llm.complete(SYSTEM_PROMPT, user)
        except Exception as exc:  # network/auth/API errors: record and stop, do not hammer
            attempts.append({"attempt": n, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            log.error(
                "episode %s attempt %d: LLM call failed: %s", incident_id, n, type(exc).__name__
            )
            break
        model = resp.model or model
        rec = {
            "attempt": n,
            "model": resp.model,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "latency_s": resp.latency_s,
            "stop_reason": resp.stop_reason,
            "request_id": resp.request_id,
            "raw_text": resp.text,
        }
        try:
            if resp.stop_reason in ("max_tokens", "refusal"):
                raise DraftRejected(f"model stopped with stop_reason={resp.stop_reason}")
            statements = parse_statements(resp.text, valid)
            rec["ok"] = True
            attempts.append(rec)
            log.info(
                "episode %s attempt %d: accepted %d statements", incident_id, n, len(statements)
            )
            break
        except DraftRejected as exc:
            rec.update(ok=False, rejected_because=str(exc))
            attempts.append(rec)
            note = str(exc)
            log.warning("episode %s attempt %d rejected: %s", incident_id, n, exc)

    def total(key):
        vals = [a[key] for a in attempts if a.get(key) is not None]
        return sum(vals) if vals else None

    report = Report(
        incident_id=incident_id,
        status="draft" if statements else "failed",
        model=model,
        prompt_version=PROMPT_VERSION,
        raw_output={
            "input": inp,
            "attempts": attempts,
            "usage": {
                "attempts": len(attempts),
                "input_tokens": total("input_tokens"),
                "output_tokens": total("output_tokens"),
                "latency_s": round(sum(a.get("latency_s") or 0 for a in attempts), 3),
            },
        },
    )
    session.add(report)
    session.flush()
    for pos, st in enumerate(statements or [], 1):
        session.add(
            ReportStatement(
                report_id=report.id, position=pos, text=st["text"], event_ids=st["event_ids"]
            )
        )
    session.commit()
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.writer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("input", "draft"):
        p = sub.add_parser(name)
        p.add_argument("--incident-id", type=int, required=True, help="episode id")
    sub.choices["draft"].add_argument("--model", default=config.REPORT_MODEL)
    sub.add_parser("show").add_argument("--report-id", type=int, required=True)
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with make_session_factory(make_engine())() as s:
        if args.cmd == "input":
            print(json.dumps(build_writer_input(s, args.incident_id), indent=1))
            return 0
        if args.cmd == "draft":
            rep = draft_report(s, AnthropicLLM(model=args.model), args.incident_id)
            u = rep.raw_output["usage"]
            print(
                f"report {rep.id} status={rep.status} model={rep.model} attempts={u['attempts']} "
                f"tokens in/out={u['input_tokens']}/{u['output_tokens']}"
            )
            args.report_id = rep.id
        rep = s.get(Report, args.report_id)
        if rep is None:
            print(f"no report {args.report_id}")
            return 2
        print(f"report {rep.id} episode={rep.incident_id} status={rep.status}")
        for st in s.scalars(
            select(ReportStatement)
            .where(ReportStatement.report_id == rep.id)
            .order_by(ReportStatement.position)
        ):
            print(f"  {st.position}. {st.text}  {st.event_ids}")
        for a in (rep.raw_output or {}).get("attempts", []):
            if not a.get("ok"):
                print(
                    f"  attempt {a['attempt']} failed: "
                    f"{a.get('rejected_because') or a.get('error')}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
