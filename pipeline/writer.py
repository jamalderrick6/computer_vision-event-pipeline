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
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime

from sqlalchemy import select

from pipeline import claimagg, config
from pipeline.llm import AnthropicLLM, LLMClient, LLMConfigError
from pipeline.models import Event, Incident, IncidentEvent, Report, ReportStatement
from pipeline.pricing import PRICE_CHECKED, PRICE_SOURCE, cost_usd
from pipeline.tracks import INSUFFICIENT, track_class_summaries, track_direction

log = logging.getLogger("pipeline.writer")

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


def _derive_v2(v1: str) -> str:
    """writer-v2 = writer-v1 with the counting rule replaced: the model quotes precomputed
    "aggregates" and never counts. Each replacement must hit exactly once (checked at import)."""
    edits = [
        (
            '2. Counts: count distinct track_id values and call them "tracked vehicles" '
            "(a track is the tracker's identity, not a verified vehicle).",
            "2. Counts: NEVER count anything yourself. Every number of tracked vehicles (distinct "
            "tracks), of tracks with a stable class, of cars, trucks, buses or motorcycles, of "
            "tracks moving in a direction, of line crossings or zone entries, and of tracks "
            'without a reliable class must be copied exactly from the "aggregates" block. Call '
            'tracks "tracked vehicles" (a track is the tracker\'s identity, not a verified '
            'vehicle). If you need a number that "aggregates" does not give, do not state a '
            "number. Aggregate figures describe the WHOLE episode. When you mean only some "
            'vehicles (the ones you cite, or one named track) say so: write "of the cited '
            'vehicles", "including", "among them", or name the track ("tracked vehicle 259"), '
            "and do not attach an aggregate figure to it. A statement that quotes an aggregate "
            "figure cites at least one event of the group it counts (for a rule count, events of "
            "that rule).",
        ),
        (
            'A class-mix statement may cover stable tracks only, e.g. "4 of the 6 tracked vehicles '
            'were consistently classified as cars".',
            "A class-mix statement may cover stable tracks only and takes its numbers from "
            '"aggregates" (stable_class_counts and distinct_tracks), e.g. "N of the M tracked '
            'vehicles were consistently classified as cars". Tracks without a reliable class are '
            "in no class count: never add them to one.",
        ),
        (
            'If direction is "unknown", say nothing about direction.',
            'If direction is "unknown", say nothing about direction. Counts of tracks per '
            'direction come from "aggregates.direction_counts"; "unknown" is not a direction.',
        ),
        (
            'Describe them as "crossed line <rule_name>" or "entered zone <rule_name>".',
            'Describe them as "crossed line <rule_name>" or "entered zone <rule_name>". How many '
            'tracks crossed or entered comes from "aggregates.rule_events" (distinct_tracks).',
        ),
        (
            '{"episode": {...}, "tracks": [...], "events": [...]}. Each track has',
            '{"episode": {...}, "aggregates": {...}, "tracks": [...], "events": [...]}. '
            '"aggregates" holds whole-episode figures computed in code: distinct_tracks, '
            "tracks_with_stable_class, stable_class_counts, tracks_without_reliable_class "
            "(tracks_class_uncertain + tracks_insufficient_observations), direction_counts and "
            "rule_events. Each track has",
        ),
    ]
    out = v1
    for old, new in edits:
        assert out.count(old) == 1, f"writer-v2 edit does not apply: {old[:50]!r}"
        out = out.replace(old, new)
    return out


SYSTEM_PROMPT_V2 = _derive_v2(SYSTEM_PROMPT)


def _derive_v3(v2: str) -> str:
    """writer-v3 = writer-v2 with: one claim per statement, times written as "21.04 s" and copied
    from a cited event, and whole-episode figures cited by aggregate KEY ("aggregate_keys") instead
    of by hand-picked events. Each replacement must hit exactly once (checked at import)."""
    out_start, out_end = v2.index("OUTPUT\n"), v2.index("\n\nRULES")
    output = (
        "OUTPUT\n"
        "Reply with a JSON array and nothing else: no prose, no markdown fences. Each element is "
        "an object with exactly three keys:\n"
        '  "text": one short factual sentence that makes ONE claim.\n'
        '  "event_ids": an array of integer ids copied from the "events" list that support the '
        "sentence (it may be empty only when aggregate_keys is not). Cite the smallest set that "
        'supports it. Never cite an id that is not in "events".\n'
        '  "aggregate_keys": an array of keys copied from the "aggregates" block ("agg:..."), '
        "one for each whole-episode figure the sentence quotes (empty when it quotes none). A key "
        "stands for all the events of the tracks it counts; cite exactly the key of the group the "
        "figure counts, never another.\n"
        "Write 3 to 12 statements. If the events support fewer, write fewer."
    )
    out = v2[:out_start] + output + v2[out_end:]
    edits = [
        (
            'must be copied exactly from the "aggregates" block.',
            'must be copied exactly from the "value" of an entry of the "aggregates" block.',
        ),
        (
            "A statement that quotes an aggregate figure cites at least one event of the group it "
            "counts (for a rule count, events of that rule).",
            "A statement that quotes an aggregate figure cites that aggregate's key in "
            '"aggregate_keys".',
        ),
        (
            'takes its numbers from "aggregates" (stable_class_counts and distinct_tracks), e.g. '
            '"N of the M tracked vehicles were consistently classified as cars".',
            'takes its numbers from "aggregates" (the "agg:stable_class:<class>" entries), e.g. '
            '"N tracked vehicles were consistently classified as cars".',
        ),
        (
            'Counts of tracks per direction come from "aggregates.direction_counts"; "unknown" is '
            "not a direction.",
            'Counts of tracks per direction come from the "agg:direction:<label>" entries of '
            '"aggregates"; "unknown" is not a direction, so state no count for it.',
        ),
        (
            'How many tracks crossed or entered comes from "aggregates.rule_events" '
            "(distinct_tracks).",
            'How many tracks crossed or entered comes from the "agg:rule:<kind>:<rule_name>" entry '
            'of "aggregates".',
        ),
        (
            "State a duration only as last minus first of the cited events.",
            "State a duration only as last minus first of the cited events. Write every time as "
            'seconds with two decimals followed by " s", e.g. "21.04 s", copied from the "video_s" '
            'of an event you list in event_ids; never write "video second", "video seconds" '
            'or "video_s". A time is not evidenced by an aggregate key (except an '
            '"agg:rule:..." key, whose events are the rule\'s own events), so cite the event.',
        ),
        (
            "7. Do not write a statement the events do not support.",
            "7. Do not write a statement the events do not support.\n"
            "8. One claim per statement: one figure, or one class, or one direction, or one named "
            'track. Never join several figures with "and" or commas; write another statement '
            "instead.",
        ),
        (
            '"aggregates": {...}, "tracks": [...], "events": [...]}. "aggregates" holds '
            "whole-episode figures computed in code: distinct_tracks, tracks_with_stable_class, "
            "stable_class_counts, tracks_without_reliable_class (tracks_class_uncertain + "
            "tracks_insufficient_observations), direction_counts and rule_events. Each track has",
            '"aggregates": {...}, "tracks": [...], "events": [...]}. "aggregates" maps each key '
            'to {"what", "value", "event_ids"}: a whole-episode figure computed in code and the '
            'events of the tracks it counts. Quote "value" and cite the key. Each track has',
        ),
    ]
    for old, new in edits:
        assert out.count(old) == 1, f"writer-v3 edit does not apply: {old[:50]!r}"
        out = out.replace(old, new)
    return out


SYSTEM_PROMPT_V3 = _derive_v3(SYSTEM_PROMPT_V2)
# version -> (system prompt, whether the writer input carries the "aggregates" block)
PROMPTS: dict[str, tuple[str, bool]] = {
    "writer-v1": (SYSTEM_PROMPT, False),
    "writer-v2": (SYSTEM_PROMPT_V2, True),
    "writer-v3": (SYSTEM_PROMPT_V3, True),
}
# versions whose aggregates are keyed (citable) and whose statements carry "aggregate_keys"
KEYED_AGGREGATES = {"writer-v3"}


class DraftRejected(ValueError):
    """The writer's output broke the output contract."""


def _utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def resolve_prompt(version: str | None) -> tuple[str, str, bool]:
    """(version, system prompt, input carries the aggregates block)."""
    version = version or config.REPORT_PROMPT_VERSION
    if version not in PROMPTS:
        raise ValueError(f"unknown prompt version {version!r}; choose one of {sorted(PROMPTS)}")
    system, with_aggregates = PROMPTS[version]
    return version, system, with_aggregates


def build_writer_input(session, incident_id: int, prompt_version: str | None = None) -> dict:
    """The exact JSON the writer sees. writer-v1: episode, tracks, events. writer-v2 adds an
    "aggregates" block computed here, in code, from the same events and track summaries."""
    _, _, with_aggregates = resolve_prompt(prompt_version)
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
    tcs = track_class_summaries(session, inc.camera_id, video_path, track_ids)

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
    version = resolve_prompt(prompt_version)[0]
    facts = claimagg.episode_facts({e.id: e for e in members}, tcs) if with_aggregates else None
    if not with_aggregates:
        aggregates = {}
    elif version in KEYED_AGGREGATES:
        aggregates = {"aggregates": claimagg.aggregate_catalog(facts, tcs)}
    else:
        aggregates = {"aggregates": claimagg.episode_aggregates(facts, tcs)}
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
        **aggregates,
        "tracks": tracks,
        "events": events,
    }


def parse_statements(
    text: str, valid_ids: set[int], valid_keys: set[str] | None = None
) -> list[dict]:
    """Strict contract. Without `valid_keys` (writer-v1/v2): a non-empty JSON array of
    {"text": str, "event_ids": [int, ...]} with exactly those two keys, non-empty event_ids, every
    id in the episode. With `valid_keys` (writer-v3): exactly "text", "event_ids" and
    "aggregate_keys"; event_ids may be empty only when aggregate_keys is not; every key must be
    one of `valid_keys`. No fences, no prose."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DraftRejected(f"output is not valid JSON ({exc.msg} at char {exc.pos})") from exc
    if not isinstance(data, list) or not data:
        raise DraftRejected("output must be a non-empty JSON array of statements")
    keyed = valid_keys is not None
    want = {"text", "event_ids", "aggregate_keys"} if keyed else {"text", "event_ids"}
    out = []
    for i, item in enumerate(data, 1):
        if not isinstance(item, dict) or set(item) != want:
            names = " and ".join(f"'{k}'" for k in sorted(want))
            raise DraftRejected(f"statement {i} must be an object with exactly {names}")
        t, ids = item["text"], item["event_ids"]
        keys = item.get("aggregate_keys", [])
        if not isinstance(t, str) or not t.strip():
            raise DraftRejected(f"statement {i} has empty or non-string 'text'")
        if not isinstance(ids, list) or (not ids and not (keyed and keys)):
            raise DraftRejected(f"statement {i} has no event_ids")
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
            raise DraftRejected(f"statement {i}: event_ids must be integers")
        unknown = sorted(set(ids) - valid_ids)
        if unknown:
            raise DraftRejected(f"statement {i} cites ids not in the episode's events: {unknown}")
        st = {"text": t.strip(), "event_ids": list(dict.fromkeys(ids))}
        if keyed:
            if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
                raise DraftRejected(f"statement {i}: aggregate_keys must be an array of strings")
            bad = sorted(set(keys) - valid_keys)
            if bad:
                raise DraftRejected(f"statement {i} cites aggregate keys that do not exist: {bad}")
            st["aggregate_keys"] = list(dict.fromkeys(keys))
        out.append(st)
    return out


def draft_report(
    session,
    llm: LLMClient,
    incident_id: int,
    *,
    max_retries: int = 2,
    prompt_version: str | None = None,
) -> Report:
    """Ask the writer for a cited draft. Up to 1 + max_retries attempts, each logged in
    reports.raw_output["attempts"] (with the raw text and token usage). A contract violation is
    retried with the reason appended; an exception from the LLM call aborts at once. If no attempt
    yields a valid draft the report is stored with status 'failed' and no statements."""
    version, system, _ = resolve_prompt(prompt_version)
    inp = build_writer_input(session, incident_id, version)
    valid = {e["id"] for e in inp["events"]}
    valid_keys = set(inp["aggregates"]) if version in KEYED_AGGREGATES else None
    data_json = json.dumps(inp, separators=(",", ":"))
    base = "Episode data (JSON):\n" + data_json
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
            resp = llm.complete(system, user)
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
            "cache_read_input_tokens": resp.cache_read_input_tokens,
            "cache_creation_input_tokens": resp.cache_creation_input_tokens,
            "cost_usd": cost_usd(
                resp.model,
                resp.input_tokens,
                resp.output_tokens,
                resp.cache_read_input_tokens,
                resp.cache_creation_input_tokens,
            ),
            "raw_text": resp.text,
        }
        try:
            if resp.stop_reason in ("max_tokens", "refusal"):
                raise DraftRejected(f"model stopped with stop_reason={resp.stop_reason}")
            statements = parse_statements(resp.text, valid, valid_keys)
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

    answered = [a for a in attempts if "model" in a]  # attempts that got an API response
    costs = [a["cost_usd"] for a in answered]

    report = Report(
        incident_id=incident_id,
        status="draft" if statements else "failed",
        model=model,
        prompt_version=version,
        raw_output={
            "input": inp,
            "attempts": attempts,
            "usage": {
                "attempts": len(attempts),
                "input_tokens": total("input_tokens"),
                "output_tokens": total("output_tokens"),
                "latency_s": round(sum(a.get("latency_s") or 0 for a in attempts), 3),
                # None unless every answered attempt could be priced
                "cost_usd": round(sum(costs), 6) if costs and None not in costs else None,
                "price_source": PRICE_SOURCE,
                "price_checked": PRICE_CHECKED,
            },
            # input_sha256: byte-identical system prompt + first user message (what the model
            # saw). It covers the prompt version and the aggregates block, so a writer-v1 and a
            # writer-v2 draft never share it, while two models on the same version do.
            # data_sha256: the episode data alone (events, tracks and, in v2, aggregates);
            # system_prompt_sha256: the instructions alone. Together they say which part differs.
            "input_sha256": hashlib.sha256((system + "\n---\n" + base).encode()).hexdigest(),
            "data_sha256": hashlib.sha256(data_json.encode()).hexdigest(),
            "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        },
    )
    session.add(report)
    session.flush()
    for pos, st in enumerate(statements or [], 1):
        session.add(
            ReportStatement(
                report_id=report.id,
                position=pos,
                text=st["text"],
                event_ids=st["event_ids"],
                aggregate_keys=st.get("aggregate_keys", []),
            )
        )
    session.commit()
    return report


def format_report(rep: Report, statements) -> str:
    """Plain-text summary for pasting: identity, exact-input hash, per-attempt API usage, cost and
    client-side latency, then the statements. Every number is read back from the stored log."""
    raw = rep.raw_output or {}
    u = raw.get("usage", {})
    lines = [
        f"report {rep.id}  episode {rep.incident_id}  status {rep.status}",
        f"model {rep.model}  prompt {rep.prompt_version}  input_sha256 {raw.get('input_sha256')}",
        f"data_sha256 {raw.get('data_sha256')}  "
        f"system_prompt_sha256 {raw.get('system_prompt_sha256')}",
    ]
    for a in raw.get("attempts", []):
        if "model" in a:
            lines.append(
                f"  attempt {a['attempt']}: {'ok' if a.get('ok') else 'REJECTED'}  "
                f"tokens in/out {a['input_tokens']}/{a['output_tokens']} "
                f"(cache read/write {a['cache_read_input_tokens']}/"
                f"{a['cache_creation_input_tokens']})  "
                f"latency {a['latency_s']} s (client wall time)  cost ${a['cost_usd']}  "
                f"stop {a['stop_reason']}  request {a['request_id']}"
            )
            if not a.get("ok"):
                lines.append(f"      reason: {a.get('rejected_because')}")
                lines.append(f"      raw text starts: {a['raw_text'][:300]!r}")
        else:
            lines.append(f"  attempt {a['attempt']}: API error  {a.get('error')}")
    lines.append(
        f"total: attempts {u.get('attempts')}  tokens in/out {u.get('input_tokens')}/"
        f"{u.get('output_tokens')}  latency {u.get('latency_s')} s  cost ${u.get('cost_usd')}  "
        f"(prices {u.get('price_source')} checked {u.get('price_checked')})"
    )
    for st in statements:
        chk = f"  [{st.check_status}: {st.check_reason}]" if st.check_status else ""
        keys = f" keys={st.aggregate_keys}" if st.aggregate_keys else ""
        lines.append(f"  {st.position}. {st.text}  ids={st.event_ids}{keys}{chk}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.writer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("input", "draft"):
        p = sub.add_parser(name)
        p.add_argument("--incident-id", type=int, required=True, help="episode id")
        p.add_argument(
            "--prompt-version",
            default=config.REPORT_PROMPT_VERSION,
            choices=sorted(PROMPTS),
            help="writer-v1: original input; writer-v2: adds the aggregates block "
            "(env REPORT_PROMPT_VERSION sets the default)",
        )
    sub.choices["draft"].add_argument("--model", default=config.REPORT_MODEL)
    sub.add_parser("show").add_argument("--report-id", type=int, required=True)
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with make_session_factory(make_engine())() as s:
        if args.cmd == "input":
            print(
                json.dumps(build_writer_input(s, args.incident_id, args.prompt_version), indent=1)
            )
            return 0
        if args.cmd == "draft":
            try:
                llm = AnthropicLLM(model=args.model)
            except LLMConfigError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            rep = draft_report(s, llm, args.incident_id, prompt_version=args.prompt_version)
            args.report_id = rep.id
        rep = s.get(Report, args.report_id)
        if rep is None:
            print(f"no report {args.report_id}")
            return 2
        stmts = s.scalars(
            select(ReportStatement)
            .where(ReportStatement.report_id == rep.id)
            .order_by(ReportStatement.position)
        ).all()
        print(format_report(rep, stmts))
        if args.cmd == "draft":
            from pipeline.export import auto_export

            auto_export(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
