"""Phase 4: claim check. Deterministic first; an optional LLM check is off by default.

Each statement becomes `supported`, `unsupported` or `uncertain`, with a reason for the operator.
`supported` means at least one claim in the statement was positively verified against the events it
cites and none failed; a statement with nothing checkable is `uncertain`, never `supported`.

What is checked (all from the cited events, nothing else):
  citations  every id exists and belongs to this episode
  counts     "N tracked vehicles" / "N of the M ..." / "a vehicle" vs distinct tracks cited
  class      a class word about a track that is not class-stable is `uncertain` (reason shown);
             a class word that disagrees with a stable track's dominant class is `unsupported`
  direction  image-space direction phrases vs track_direction() of the cited events
  time       video seconds, UTC wall times and durations vs the cited events' times
  rules      a named rule must appear on a cited event
  wording    terms the events cannot support (speed, accident, toward the camera, ...)

CLI: python -m pipeline.claimcheck run --report-id N [--llm-check]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass

from sqlalchemy import select

from pipeline import config
from pipeline.llm import LLMClient
from pipeline.models import Event, Incident, IncidentEvent, Report, ReportStatement
from pipeline.pricing import cost_usd
from pipeline.tracks import STABLE, TrackClass, track_class_summaries, track_direction

SUPPORTED, UNSUPPORTED, UNCERTAIN = "supported", "unsupported", "uncertain"

# Stated numbers are compared with events whose times were rounded to 0.01 s in the writer input.
ROUNDING_SLACK_S = 0.05

NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
CLASS_WORDS = {
    "car": "car",
    "cars": "car",
    "truck": "truck",
    "trucks": "truck",
    "bus": "bus",
    "buses": "bus",
    "motorcycle": "motorcycle",
    "motorcycles": "motorcycle",
    "motorbike": "motorcycle",
    "motorbikes": "motorcycle",
}
_NUM = r"(\d+|" + "|".join(NUMBER_WORDS) + r")"
_NOUN = r"(vehicles?|tracks?|" + "|".join(CLASS_WORDS) + r")"
RE_OF = re.compile(rf"\b{_NUM}\s+of\s+(?:the\s+)?{_NUM}\s+(?:tracked\s+)?{_NOUN}\b")
RE_COUNT = re.compile(rf"\b{_NUM}\s+(?:tracked\s+)?{_NOUN}\b")
RE_ONE = re.compile(rf"\b(?:a|an)\s+(?:tracked\s+)?{_NOUN}\b")
RE_FRAME = re.compile(r"((?:\S+\s+){0,8})\bframe\b")
RE_SECONDS = re.compile(r"(?<![\w.:])(\d+(?:\.(\d+))?)\s*(?:s|sec|secs|second|seconds)\b(?!\w)")
RE_WALL = re.compile(r"\b(\d{1,2}):(\d{2}):(\d{2}(?:\.(\d+))?)\s*(?:z|utc)?(?!\w)", re.I)
RE_DURATION_BEFORE = re.compile(
    r"\b(for|lasting|lasted|over|spanning|spans?|span of|duration of|within|took|period of)\s+$"
)
RE_AMBIGUOUS_BEFORE = re.compile(r"\b(first|last|next|previous)\s+$")
DENY = re.compile(
    r"\b(incidents?|accidents?|collisions?|crash(?:ed|es)?|violations?|speeding|speed|km/?h|mph|"
    r"dangerous|suspicious|illegal|reckless|drivers?|plates?|towards? the camera|"
    r"away from the camera)\b"
)


@dataclass
class Finding:
    kind: str
    status: str
    reason: str


def _num(tok: str) -> int:
    return int(tok) if tok.isdigit() else NUMBER_WORDS[tok]


def _noun_class(noun: str) -> str | None:
    return CLASS_WORDS.get(noun)


def _utc_seconds_of_day(dt) -> float:
    from datetime import UTC

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    dt = dt.astimezone(UTC)
    return dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6


def _fmt_ids(ids) -> str:
    return ", ".join(str(i) for i in sorted(ids))


def _check_counts(clean, tids, tcs):
    """Returns (findings, handled_class). handled_class=True when an 'N of M' form took over."""
    out: list[Finding] = []
    k = len(tids)
    of = list(RE_OF.finditer(clean))
    if of:
        for m in of:
            n, mm, noun = _num(m.group(1)), _num(m.group(2)), m.group(3)
            cls = _noun_class(noun)
            if cls is None:
                rest = RE_OF.sub(" ", clean)
                mentioned = {
                    CLASS_WORDS[w] for w in re.findall(r"\b\w+\b", rest) if w in CLASS_WORDS
                }
                if len(mentioned) != 1:
                    out.append(
                        Finding(
                            "count",
                            UNCERTAIN,
                            f"'{m.group(0)}': cannot tell which single class N refers to",
                        )
                    )
                    continue
                cls = next(iter(mentioned))
            if mm > k:
                out.append(
                    Finding(
                        "count",
                        UNSUPPORTED,
                        f"states {mm} tracked vehicles but the cited events cover {k}",
                    )
                )
            elif mm < k:
                out.append(
                    Finding(
                        "count",
                        UNCERTAIN,
                        f"states {mm} tracked vehicles but the cited events cover {k}",
                    )
                )
            else:
                out.append(Finding("count", SUPPORTED, f"{k} tracks cited, as stated"))
            stable_cls = [t for t in tids if tcs[t].state == STABLE and tcs[t].dominant == cls]
            if n > len(stable_cls):
                out.append(
                    Finding(
                        "class",
                        UNSUPPORTED,
                        f"states {n} {cls} but only {len(stable_cls)} cited tracks are "
                        f"class-stable {cls}",
                    )
                )
            elif n < len(stable_cls):
                out.append(
                    Finding(
                        "class",
                        UNCERTAIN,
                        f"states {n} {cls} but {len(stable_cls)} cited tracks are "
                        f"class-stable {cls}",
                    )
                )
            else:
                out.append(
                    Finding(
                        "class", SUPPORTED, f"{n} cited class-stable tracks are {cls}, as stated"
                    )
                )
        return out, True

    nonstable = {t: tcs[t].state for t in tids if tcs[t].state != STABLE}
    counts = []  # (n, noun); "a vehicle" counts as 1
    scratch = clean
    for m in RE_COUNT.finditer(scratch):
        counts.append((_num(m.group(1)), m.group(2)))
    scratch = RE_COUNT.sub(" ", scratch)
    for m in RE_ONE.finditer(scratch):
        counts.append((1, m.group(1)))
    for n, noun in counts:
        cls = _noun_class(noun)
        if cls is None:  # generic: vehicles / tracks
            if n > k:
                out.append(
                    Finding(
                        "count", UNSUPPORTED, f"states {n} but the cited events cover {k} tracks"
                    )
                )
            elif n < k:
                out.append(
                    Finding(
                        "count",
                        UNCERTAIN,
                        f"states {n} but the cited events cover {k} tracks "
                        "(citation is broader than the statement)",
                    )
                )
            else:
                out.append(Finding("count", SUPPORTED, f"{k} tracks cited, as stated"))
        elif not nonstable:  # class-noun count, only meaningful when every cited track is stable
            have = len([t for t in tids if tcs[t].dominant == cls])
            if n > have:
                out.append(
                    Finding(
                        "count",
                        UNSUPPORTED,
                        f"states {n} {cls} but only {have} cited tracks are {cls}",
                    )
                )
            elif n < have:
                out.append(
                    Finding(
                        "count", UNCERTAIN, f"states {n} {cls} but {have} cited tracks are {cls}"
                    )
                )
            else:
                out.append(Finding("count", SUPPORTED, f"{have} cited {cls} tracks, as stated"))
    return out, False


def _check_class(clean, tids, tcs):
    mentioned = {CLASS_WORDS[w] for w in re.findall(r"\b\w+\b", clean) if w in CLASS_WORDS}
    if not mentioned or not tids:
        return []
    nonstable = {t: tcs[t] for t in tids if tcs[t].state != STABLE}
    if nonstable:
        why = ", ".join(
            f"track {t} is {c.state} (classes seen {c.counts})"
            for t, c in sorted(nonstable.items())
        )
        return [
            Finding(
                "class",
                UNCERTAIN,
                f"names a class ({', '.join(sorted(mentioned))}) about a track whose class "
                f"is not reliable: {why}; the writer should have said 'a vehicle'",
            )
        ]
    bad = [t for t in tids if tcs[t].dominant not in mentioned]
    if bad:
        why = ", ".join(f"track {t} is stable {tcs[t].dominant}" for t in sorted(bad))
        return [Finding("class", UNSUPPORTED, f"names {sorted(mentioned)} but {why}")]
    return [Finding("class", SUPPORTED, "named class matches the stable dominant class")]


def _claimed_direction(clean: str):
    """Returns (label or None, ambiguous_reason or None)."""
    labels = set()
    for m in RE_FRAME.finditer(clean):
        words = re.findall(r"\b(down|up|left|right)(?:ward)?\b", m.group(1))
        v = {w for w in words if w in ("down", "up")}
        h = {w for w in words if w in ("left", "right")}
        if len(v) > 1 or len(h) > 1:
            return None, "mixes opposite directions"
        if v or h:
            labels.add("_".join([*v, *h]) + "_frame")
    if re.search(r"\b(barely moved|hardly moved|little movement|did not move)\b", clean):
        labels.add("little_movement")
    if len(labels) > 1:
        return None, f"claims several directions ({', '.join(sorted(labels))}); cannot attribute"
    return (next(iter(labels)) if labels else None), None


def _check_direction(clean, by_track):
    label, problem = _claimed_direction(clean)
    if problem:
        return [Finding("direction", UNCERTAIN, problem)]
    if label is None:
        return []
    bad, unknown, ok = [], [], []
    for tid, evs in sorted(by_track.items()):
        got, _ = track_direction(evs)
        (unknown if got == "unknown" else ok if got == label else bad).append((tid, got))
    out = []
    if bad:
        why = ", ".join(f"track {t} shows {g}" for t, g in bad)
        out.append(Finding("direction", UNSUPPORTED, f"claims {label} but {why}"))
    if unknown:
        out.append(
            Finding(
                "direction",
                UNCERTAIN,
                f"claims {label} but the cited events of track(s) "
                f"{_fmt_ids(t for t, _ in unknown)} do not include two observations "
                "at different times",
            )
        )
    if ok and not bad and not unknown:
        out.append(Finding("direction", SUPPORTED, f"{label} matches the cited events"))
    return out


_NOUN_WORDS = (
    r"(?:tracked\s+|distinct\s+)*"
    r"(?:vehicles?|tracks?|cars?|trucks?|buses|bus|motorcycles?|events?|times|%|percent)"
)
RE_NOUN_AFTER = re.compile(rf"\s*(?:(?:to|and|-)\s*\d+(?:\.\d+)?\s*)?{_NOUN_WORDS}")
RE_DURATION_AFTER = re.compile(r"\s*,?\s*(apart|long|in duration)\b")
DURATION_TOL_S = 0.06  # a duration stated to 1-2 decimals; coarser statements get half a unit
RE_VIDEO_S = re.compile(r"\bvideo_s\s*[:=]?\s*(\d+(?:\.(\d+))?)(?![\w:])")
RE_RANGE_PRE = re.compile(
    r"(?<![\w.:])(\d+(?:\.(\d+))?)\s+(?:to|and|until|through)\s+(\d+(?:\.(\d+))?)"
    r"\s*(?:s|sec|secs|second|seconds)\b(?!\w)"
)
RE_RANGE_CONT = re.compile(
    r"\s*(?:to|and|until|through|-|\u2013|\u2014)\s+(\d+(?:\.(\d+))?)"
    r"\s*(?:s|sec|secs|second|seconds)?(?![\w:])"
)
# Time-like tokens the checker does not verify; each makes the statement uncertain.
RE_VIDEO_S_BARE = re.compile(r"\bvideo_s\b")
RE_OTHER_UNIT = re.compile(
    r"(?<![\w.:])\d+(?:\.\d+)?\s*(?:ms|msecs?|milliseconds?|mins?|minutes?|hrs?|hours?|frames?)\b"
    r"|\bframes?\s+\d+"
)
RE_CLOCKISH = re.compile(r"(?<![\w.:])\d{1,3}:\d{2}(?::\d{2})?(?:\.\d+)?(?![\w:])")
RE_AFTER_TIME_WORD = re.compile(
    r"\b(?:at|around|about|by|from|until|till|after|before|since|between|during)\s+"
    r"(\d+(?:\.\d+)?)(?![\w:])"
)
RE_BARE_DECIMAL = re.compile(r"(?<![\w.:])\d+\.\d+(?![\w.:])")


def _parse_unit_times(text: str):
    """Finds point-in-time and duration tokens. Returns (tokens, leftover) where each token is
    (value, decimals, label, is_duration, before_ctx) and leftover is the text with every parsed
    token blanked out (so the caller can look for time-like text that was NOT parsed)."""
    toks: dict[int, tuple] = {}
    spans: list[tuple[int, int]] = []

    def point(pos, value, d, label, ctx):
        toks.setdefault(pos, (value, d, label, ctx))

    def continuation(end):
        c = RE_RANGE_CONT.match(text, end)
        if c and not RE_NOUN_AFTER.match(text, c.end(1)):
            point(
                c.start(1), float(c.group(1)), len(c.group(2) or ""), f"{float(c.group(1)):g} s", ""
            )
            spans.append((c.start(), c.end()))

    for m in RE_RANGE_PRE.finditer(text):
        point(m.start(1), float(m.group(1)), len(m.group(2) or ""), f"{float(m.group(1)):g} s", "")
        point(m.start(3), float(m.group(3)), len(m.group(4) or ""), f"{float(m.group(3)):g} s", "")
        spans.append((m.start(), m.end()))
    for m in RE_VIDEO_S.finditer(text):
        v = float(m.group(1))
        point(m.start(1), v, len(m.group(2) or ""), f"video_s {v:g}", "")
        spans.append((m.start(), m.end()))
        continuation(m.end())
    durations: dict[int, bool] = {}
    for m in RE_SECONDS.finditer(text):
        v = float(m.group(1))
        before = text[max(0, m.start() - 22) : m.start()]
        point(m.start(1), v, len(m.group(2) or ""), f"{v:g} s", before)
        durations.setdefault(m.start(1), bool(RE_DURATION_AFTER.match(text, m.end())))
        spans.append((m.start(), m.end()))
        continuation(m.end())
    leftover = text
    for a, b in spans:
        leftover = leftover[:a] + " " * (b - a) + leftover[b:]
    out = [
        (v, d, label, ctx, durations.get(pos, False))
        for pos, (v, d, label, ctx) in sorted(toks.items())
    ]
    return out, leftover


def _unparsed_time_tokens(leftover: str) -> list[str]:
    found: list[str] = []
    for rx in (RE_VIDEO_S_BARE, RE_OTHER_UNIT, RE_CLOCKISH):
        found += [m.group(0).strip() for m in rx.finditer(leftover)]
    for m in RE_AFTER_TIME_WORD.finditer(leftover):
        if not RE_NOUN_AFTER.match(leftover, m.end(1)):
            found.append(m.group(0).strip())
    for m in RE_BARE_DECIMAL.finditer(leftover):
        if not any(m.group(0) in f for f in found):
            found.append(m.group(0))
    return found


def _check_times(text, cited):
    out: list[Finding] = []
    vtimes = [e.video_time_seconds for e in cited]
    wtimes = [_utc_seconds_of_day(e.wall_time) for e in cited]
    span = (max(vtimes) - min(vtimes)) if vtimes else 0.0
    for m in RE_WALL.finditer(text):
        h, mi, sec = int(m.group(1)), int(m.group(2)), float(m.group(3))
        d = len(m.group(4) or "")
        stated = h * 3600 + mi * 60 + sec
        tol = 10 ** (-d) + ROUNDING_SLACK_S  # wall times are often truncated, not rounded
        if any(abs(stated - w) <= tol for w in wtimes):
            out.append(
                Finding("time", SUPPORTED, f"UTC time {m.group(0).strip()} matches a cited event")
            )
        else:
            out.append(
                Finding(
                    "time",
                    UNSUPPORTED,
                    f"UTC time {m.group(0).strip()} is not within {tol:.2f} s of any cited event",
                )
            )
    text_wo_wall = RE_WALL.sub(" ", text)
    tokens, leftover = _parse_unit_times(text_wo_wall)
    for value, d, label, before, is_after_duration in tokens:
        if RE_AMBIGUOUS_BEFORE.search(before):
            out.append(
                Finding(
                    "time",
                    UNCERTAIN,
                    f"'{label}' is relative to something the events do not define",
                )
            )
        elif is_after_duration or RE_DURATION_BEFORE.search(before):
            tol = max(DURATION_TOL_S, 0.5 * 10 ** (-d))
            if len(set(vtimes)) < 2:
                out.append(
                    Finding(
                        "time",
                        UNCERTAIN,
                        f"states a duration of {value:g} s but fewer than two distinct cited "
                        "event times exist to measure it",
                    )
                )
            elif abs(value - span) <= tol:
                out.append(
                    Finding(
                        "time",
                        SUPPORTED,
                        f"duration {value:g} s matches the cited events' span {span:.2f} s",
                    )
                )
            else:
                out.append(
                    Finding(
                        "time",
                        UNSUPPORTED,
                        f"states a duration of {value:g} s but the cited events span {span:.2f} s",
                    )
                )
        else:
            tol = 0.5 * 10 ** (-d) + ROUNDING_SLACK_S
            if any(abs(value - t) <= tol for t in vtimes):
                out.append(Finding("time", SUPPORTED, f"{label} matches a cited event"))
            else:
                out.append(
                    Finding(
                        "time",
                        UNSUPPORTED,
                        f"video time {value:g} s is not within {tol:.2f} s of any cited "
                        f"event (cited times {min(vtimes):.2f}-{max(vtimes):.2f} s)",
                    )
                )
    unparsed = _unparsed_time_tokens(leftover)
    if unparsed:
        shown = ", ".join(f"'{t}'" for t in unparsed)
        out.append(
            Finding(
                "time",
                UNCERTAIN,
                f"time-like text the checker cannot parse was not verified: {shown}",
            )
        )
    return out


_RE_DISTINCT = re.compile(
    rf"\b{_NUM}\s+(?:distinct|different|unique|separate)\s+(?:tracked\s+)?{_NOUN}\b"
)


def _check_distinct(clean, tids, tcs):
    """'N distinct vehicles' is a claim about the whole window. The citation only proves the tracks
    it covers, so anything but an exact match with the cited tracks stays uncertain."""
    out: list[Finding] = []
    k = len(tids)
    for m in _RE_DISTINCT.finditer(clean):
        n, noun = _num(m.group(1)), m.group(2)
        cls = _noun_class(noun)
        have = k if cls is None else len([t for t in tids if tcs[t].dominant == cls])
        if n == have:
            out.append(Finding("count", SUPPORTED, f"{n} distinct tracks cited, as stated"))
        else:
            out.append(
                Finding(
                    "count",
                    UNCERTAIN,
                    f"states {n} distinct {noun} but the cited events cover only {have} "
                    "tracks; a whole-window distinct count cannot be verified from the citation",
                )
            )
    return out


def check_statement(text: str, event_ids, members: dict, tcs: dict[int, TrackClass]):
    """Pure. members: {event id: event}, tcs: {track id: TrackClass} for the whole episode.
    Returns (status, reason)."""
    missing = [i for i in event_ids if i not in members]
    if missing:
        return UNSUPPORTED, f"cites event ids that are not in this episode: {_fmt_ids(missing)}"
    cited = [members[i] for i in event_ids]
    by_track: dict[int, list] = {}
    for e in cited:
        if e.track_id is not None:
            by_track.setdefault(e.track_id, []).append(e)
    tids = sorted(by_track)

    rule_names = sorted(
        {e.rule_name for e in members.values() if e.rule_name}, key=len, reverse=True
    )
    lowered = text.lower()
    clean = lowered
    findings: list[Finding] = []
    for name in rule_names:
        if re.search(re.escape(name.lower()), lowered):
            if any(e.rule_name == name for e in cited):
                findings.append(Finding("rule", SUPPORTED, f"rule {name} appears on a cited event"))
            else:
                findings.append(
                    Finding(
                        "rule",
                        UNSUPPORTED,
                        f"mentions rule {name} but no cited event belongs to it",
                    )
                )
        clean = clean.replace(name.lower(), " RULE ")  # rule names contain 'trucks', 'lane', ...

    bad_terms = sorted({m.group(0) for m in DENY.finditer(clean)})
    if bad_terms:
        findings.append(
            Finding(
                "wording",
                UNSUPPORTED,
                f"uses terms the events cannot support: {', '.join(bad_terms)}",
            )
        )

    count_findings, of_form = _check_counts(clean, tids, tcs)
    findings += count_findings
    findings += _check_distinct(clean, tids, tcs)
    if not of_form:
        findings += _check_class(clean, tids, tcs)
    findings += _check_direction(clean, by_track)
    findings += _check_times(clean.replace(" RULE ", " "), cited)

    if not findings:
        return UNCERTAIN, "no deterministic check applies to this statement; nothing was verified"
    if any(f.status == UNSUPPORTED for f in findings):
        status = UNSUPPORTED
    elif any(f.status == UNCERTAIN for f in findings):
        status = UNCERTAIN
    else:
        status = SUPPORTED
    if status == SUPPORTED:
        return status, "verified: " + "; ".join(f.reason for f in findings)
    reasons = [f"{f.kind}: {f.reason}" for f in findings if f.status in (UNSUPPORTED, UNCERTAIN)]
    verified = [f.kind for f in findings if f.status == SUPPORTED]
    tail = f" (verified: {', '.join(verified)})" if verified else ""
    return status, "; ".join(reasons) + tail


JUDGE_SYSTEM = """\
You check whether ONE statement is supported by the cited events from a video-analytics episode. \
You get JSON: the statement, its cited events, and the tracks they belong to. Use only that data. \
Reply with a JSON object and nothing else: {"verdict": "supported" | "unsupported" | "uncertain", \
"reason": "<one sentence>"}. "supported" only if every factual claim in the statement follows from \
the cited events."""


def _llm_judge(llm: LLMClient, statement: ReportStatement, stored_input: dict):
    ids = set(statement.event_ids)
    events = [e for e in stored_input["events"] if e["id"] in ids]
    tracks = [t for t in stored_input["tracks"] if t["track_id"] in {e["track_id"] for e in events}]
    user = json.dumps(
        {"statement": statement.text, "cited_events": events, "tracks": tracks},
        separators=(",", ":"),
    )
    t0 = time.perf_counter()
    resp = llm.complete(JUDGE_SYSTEM, user)
    call = {
        "statement_id": statement.id,
        "model": resp.model,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "latency_s": resp.latency_s or round(time.perf_counter() - t0, 3),
        "cost_usd": cost_usd(
            resp.model,
            resp.input_tokens,
            resp.output_tokens,
            resp.cache_read_input_tokens,
            resp.cache_creation_input_tokens,
        ),
    }
    try:
        data = json.loads(resp.text)
        verdict, reason = data["verdict"], str(data["reason"])
        if verdict not in (SUPPORTED, UNSUPPORTED, UNCERTAIN):
            raise ValueError(verdict)
    except (ValueError, KeyError, TypeError):
        return None, "LLM check returned unparseable output; ignored", call
    return verdict, reason, call


def check_report(session, report_id: int, *, llm: LLMClient | None = None) -> dict:
    """Run the deterministic check on every statement and store status + reason. With `llm`, a
    second, NON-DETERMINISTIC check may only downgrade a `supported` statement, never upgrade."""
    rep = session.get(Report, report_id)
    if rep is None:
        raise ValueError(f"no report {report_id}")
    if rep.status not in ("draft", "checked"):
        raise ValueError(
            f"report {report_id} has status {rep.status}; only draft/checked can be checked"
        )
    inc = session.get(Incident, rep.incident_id)
    members = {
        e.id: e
        for e in session.scalars(
            select(Event)
            .join(IncidentEvent, IncidentEvent.event_id == Event.id)
            .where(IncidentEvent.incident_id == inc.id)
        )
    }
    video = next(iter(members.values())).clip_ref["path"]
    tcs = track_class_summaries(
        session,
        inc.camera_id,
        video,
        {e.track_id for e in members.values() if e.track_id is not None},
    )
    stmts = session.scalars(
        select(ReportStatement)
        .where(ReportStatement.report_id == rep.id)
        .order_by(ReportStatement.position)
    ).all()
    calls = []
    for st in stmts:
        status, reason = check_statement(st.text, st.event_ids, members, tcs)
        if llm is not None and status == SUPPORTED:
            verdict, why, call = _llm_judge(llm, st, rep.raw_output["input"])
            calls.append(call)
            if verdict in (UNSUPPORTED, UNCERTAIN):
                status, reason = verdict, f"[LLM check, non-deterministic] {why} | {reason}"
            elif verdict is None:
                reason += f" | [LLM check] {why}"
        st.check_status, st.check_reason = status, reason
    rep.status = "checked"
    if calls:
        rep.raw_output = {**rep.raw_output, "llm_check": {"calls": calls}}
    session.commit()
    counts = {
        s: sum(1 for st in stmts if st.check_status == s)
        for s in (SUPPORTED, UNSUPPORTED, UNCERTAIN)
    }
    return {"report_id": rep.id, "statements": len(stmts), **counts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.claimcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--report-id", type=int, required=True)
    run.add_argument(
        "--llm-check",
        action="store_true",
        help="also ask an LLM (non-deterministic; can only downgrade; costs tokens)",
    )
    run.add_argument("--model", default=config.REPORT_MODEL)
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory
    from pipeline.llm import AnthropicLLM, LLMConfigError

    with make_session_factory(make_engine())() as s:
        llm = None
        if args.llm_check:
            try:
                llm = AnthropicLLM(model=args.model)
            except LLMConfigError as exc:
                print(f"error: {exc}")
                return 2
        summary = check_report(s, args.report_id, llm=llm)
        print(summary)
        for st in s.scalars(
            select(ReportStatement)
            .where(ReportStatement.report_id == args.report_id)
            .order_by(ReportStatement.position)
        ):
            print(f"{st.position}. [{st.check_status}] {st.text}\n     {st.check_reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
