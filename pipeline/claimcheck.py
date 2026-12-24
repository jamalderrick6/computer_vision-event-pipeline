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


RE_CLAUSE_SPLIT = re.compile(
    rf"\s*[;,]\s*|:\s+|\s+and\s+(?={_NUM}\b(?!\.\d)(?!\s*(?:s|sec|secs|seconds?)\b))"
)
# "between 21 and 27", "video seconds 21 and 27": the "and" joins the two ends of a time range
RE_RANGE_OPEN = re.compile(
    r"(?:\b(?:between|from)|\bvideo seconds?)\s+\d+(?:\.\d+)?(?:\s*(?:s|sec|secs|seconds?))?\s*$"
)


def split_clauses(text: str) -> list[str]:
    """Clauses of a sentence: split on ';', ',' and on 'and <number>' ("13 ... and 12 ..."), but
    never inside a time range. Shared by the count and the direction checks."""
    out, last = [], 0
    for m in RE_CLAUSE_SPLIT.finditer(text):
        if m.group(0).strip() == "and" or m.group(0).lstrip().startswith("and"):
            if RE_RANGE_OPEN.search(text[last : m.start()]):
                continue
        out.append(text[last : m.start()])
        last = m.end()
    out.append(text[last:])
    return out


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


RE_NO_DIRECTION = re.compile(
    r"\b(?:no determinable direction|no (?:clear |reliable )?direction|undeterminable direction|"
    r"unknown direction|direction (?:could not|cannot|can't|couldn't) be determined|"
    r"direction (?:is|was) unknown|direction (?:is|was) not determinable)\b"
)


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
    if RE_NO_DIRECTION.search(clean):
        labels.add("unknown")
    if len(labels) > 1:
        return None, f"claims several directions ({', '.join(sorted(labels))}); cannot attribute"
    return (next(iter(labels)) if labels else None), None


def _check_direction(clean, by_track):
    """Direction claims, read clause by clause. One distinct direction in the sentence: every
    cited track must show it. Several: a clause that names a track ("..., among them tracked
    vehicle 301") fixes that track's direction to the clause's own; any other cited track must
    show one of the claimed directions."""
    clauses = split_clauses(clean)
    claims: list[tuple[int, str]] = []
    problems = []
    for i, c in enumerate(clauses):
        label, problem = _claimed_direction(c)
        if problem:
            problems.append(problem)
        elif label:
            claims.append((i, label))
    if problems:
        return [Finding("direction", UNCERTAIN, "; ".join(problems))]
    labels = sorted({lab for _, lab in claims})
    if not labels:
        return []
    expected: dict[int, set] = {}  # track id -> labels that are acceptable for it
    if len(labels) > 1:
        own = dict(claims)
        current = None
        for i, c in enumerate(clauses):
            current = own.get(i, current)
            if current is not None:
                for t in _named_track_ids(c):
                    expected[t] = {current}
    allowed_all = set(labels)
    bad, stray, unknown, ok = [], [], [], []
    for tid, evs in sorted(by_track.items()):
        got, _ = track_direction(evs)
        allowed = expected.get(tid, allowed_all)
        if got in allowed:
            ok.append((tid, got))
        elif got == "unknown":
            unknown.append((tid, allowed))
        elif len(labels) > 1 and tid not in expected:
            stray.append((tid, got))  # cannot tell which clause this track was cited for
        else:
            bad.append((tid, got, allowed))
    out = []
    if bad:
        why = ", ".join(f"track {t} shows {g}" for t, g, _ in bad)
        out.append(Finding("direction", UNSUPPORTED, f"claims {'/'.join(labels)} but {why}"))
    if stray:
        why = ", ".join(f"track {t} shows {g}" for t, g in stray)
        out.append(
            Finding(
                "direction",
                UNCERTAIN,
                f"claims {', '.join(labels)} in separate clauses; the cited events of {why}, "
                "which no clause claims, so the citation does not back the statement",
            )
        )
    if unknown:
        out.append(
            Finding(
                "direction",
                UNCERTAIN,
                f"claims {'/'.join(labels)} but the cited events of track(s) "
                f"{_fmt_ids(t for t, _ in unknown)} do not include two observations "
                "at different times",
            )
        )
    if ok and not bad and not stray and not unknown:
        if len(labels) == 1:
            out.append(Finding("direction", SUPPORTED, f"{labels[0]} matches the cited events"))
        else:
            out.append(
                Finding(
                    "direction",
                    SUPPORTED,
                    f"each cited track shows one of the claimed directions ({', '.join(labels)})",
                )
            )
    return out


_NOUN_WORDS = (
    r"(?:tracked\s+|distinct\s+)*"
    r"(?:vehicles?|tracks?|cars?|trucks?|buses|bus|motorcycles?|events?|times|%|percent)"
)
RE_NOUN_AFTER = re.compile(rf"\s*(?:(?:to|and|-)\s*\d+(?:\.\d+)?\s*)?{_NOUN_WORDS}")
RE_DURATION_AFTER = re.compile(r"\s*,?\s*(apart|long|in duration)\b")
DURATION_TOL_S = 0.06  # a duration stated to 1-2 decimals; coarser statements get half a unit
RE_VIDEO_S = re.compile(r"\bvideo_s\s*[:=]?\s*(\d+(?:\.(\d+))?)(?![\w:])")
RE_VIDEO_SECOND = re.compile(r"\bvideo seconds?\s+(\d+(?:\.(\d+))?)(?![\w:])")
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
    """Finds point-in-time and duration tokens. Returns (tokens, leftover, ranges): each token is
    (value, decimals, label, before_ctx, is_duration_by_suffix, in_range); leftover is the text
    with every parsed token blanked out (so the caller can look for time-like text that was NOT
    parsed, or read counts without the numbers that were times); ranges are (low, high, decimals)
    for 'X to Y' / 'between X and Y' pairs."""
    toks: dict[int, list] = {}
    spans: list[tuple[int, int]] = []
    ranges: list[tuple[float, float, int]] = []

    def point(pos, value, d, label, ctx, in_range=False):
        if pos in toks:
            toks[pos][4] = toks[pos][4] or in_range
        else:
            toks[pos] = [value, d, label, ctx, in_range]

    def continuation(end, first_pos, first_value, first_d):
        c = RE_RANGE_CONT.match(text, end)
        if c and not RE_NOUN_AFTER.match(text, c.end(1)):
            v, d = float(c.group(1)), len(c.group(2) or "")
            point(c.start(1), v, d, f"{v:g} s", "", True)
            toks[first_pos][4] = True
            ranges.append((min(first_value, v), max(first_value, v), min(first_d, d)))
            spans.append((c.start(), c.end()))

    for m in RE_RANGE_PRE.finditer(text):
        v1, d1 = float(m.group(1)), len(m.group(2) or "")
        v2, d2 = float(m.group(3)), len(m.group(4) or "")
        point(m.start(1), v1, d1, f"{v1:g} s", "", True)
        point(m.start(3), v2, d2, f"{v2:g} s", "", True)
        ranges.append((min(v1, v2), max(v1, v2), min(d1, d2)))
        spans.append((m.start(), m.end()))
    for m in RE_VIDEO_S.finditer(text):
        v, d = float(m.group(1)), len(m.group(2) or "")
        point(m.start(1), v, d, f"video_s {v:g}", "")
        spans.append((m.start(), m.end()))
        continuation(m.end(), m.start(1), v, d)
    for m in RE_VIDEO_SECOND.finditer(
        text
    ):  # "video second 25.36", "video seconds 21.36 and 27.12"
        v, d = float(m.group(1)), len(m.group(2) or "")
        point(m.start(1), v, d, f"video second {v:g}", "")
        spans.append((m.start(), m.end()))
        continuation(m.end(), m.start(1), v, d)
    durations: dict[int, bool] = {}
    for m in RE_SECONDS.finditer(text):
        v, d = float(m.group(1)), len(m.group(2) or "")
        before = text[max(0, m.start() - 40) : m.start()]
        point(m.start(1), v, d, f"{v:g} s", before)
        durations.setdefault(m.start(1), bool(RE_DURATION_AFTER.match(text, m.end())))
        spans.append((m.start(), m.end()))
        continuation(m.end(), m.start(1), v, d)
    leftover = text
    for a, b in spans:
        leftover = leftover[:a] + " " * (b - a) + leftover[b:]
    out = [
        (v, d, label, ctx, durations.get(pos, False), in_range)
        for pos, (v, d, label, ctx, in_range) in sorted(toks.items())
    ]
    return out, leftover, ranges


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


def _times_without_events(text):
    """A statement that cites only aggregate keys but states a time: nothing to compare it with."""
    tokens, leftover, _ = _parse_unit_times(RE_WALL.sub(" ", text))
    stated = [t[2] for t in tokens] + _unparsed_time_tokens(leftover) + RE_WALL.findall(text)
    if not stated:
        return []
    shown = ", ".join(f"'{t if isinstance(t, str) else ':'.join(t[:3])}'" for t in stated)
    return [
        Finding(
            "time",
            UNCERTAIN,
            f"states a time ({shown}) but cites no event with that time; an aggregate key is not "
            "evidence for a time (only a rule key's own events are)",
        )
    ]


RE_ROLE = {
    "last_seen": re.compile(
        r"\b(?:last (?:seen|observed|appeared)|disappeared|left the (?:frame|scene))\b"
    ),
    "first_seen": re.compile(r"\b(?:first (?:seen|observed|appeared)|appeared|started)\b"),
    "rule": re.compile(r"\b(?:entered|enter|entry|entries|crossed|crossing|cross)\b"),
}
RE_ORDINAL = re.compile(r"\b(first|last)\b(?! (?:seen|observed|appeared))[^.;]{0,25}$")
RULE_KINDS = ("zone_entry", "line_crossing")


def _times_list(times) -> str:
    return ", ".join(f"{t:g}" for t in sorted(set(times)))


def _time_role(before: str):
    """What kind of event a stated time belongs to, from the words just before it: the nearest of
    'last seen', 'first seen/appeared', 'entered/crossed/entry'."""
    best, pos = None, -1
    for role, rx in RE_ROLE.items():
        for m in rx.finditer(before):
            if m.end() > pos:
                best, pos = role, m.end()
    return best


def _check_times(text, cited, episode_rule_events=()):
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
    tokens, leftover, ranges = _parse_unit_times(text_wo_wall)
    for lo, hi, _d in ranges:
        if lo == hi:
            out.append(Finding("time", UNCERTAIN, f"a time range with identical ends ({lo:g} s)"))
    for value, d, label, before, is_after_duration, in_range in tokens:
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
            role = None if in_range else _time_role(before)
            if role is None and not in_range and episode_rule_events and RE_ORDINAL.search(before):
                role = "rule"  # "... the first at 21.36 s and the last at 27.12 s" of a rule count
            kinds = {
                "last_seen": ("last_seen",),
                "first_seen": ("first_seen",),
                "rule": RULE_KINDS,
            }.get(role, ())
            role_times = [e.video_time_seconds for e in cited if e.kind in kinds]
            if role and not role_times:
                out.append(
                    Finding(
                        "time",
                        UNCERTAIN,
                        f"{label} is stated for a {role.replace('_', ' ')} event but no cited "
                        "event of that kind exists to check it against",
                    )
                )
            elif role and not any(abs(value - t) <= tol for t in role_times):
                out.append(
                    Finding(
                        "time",
                        UNSUPPORTED,
                        f"{label} is stated for a {role.replace('_', ' ')} event but the cited "
                        f"such events are at {_times_list(role_times)} s",
                    )
                )
            elif any(abs(value - t) <= tol for t in vtimes):
                ordinal = RE_ORDINAL.search(before) if role == "rule" else None
                ep = [e.video_time_seconds for e in episode_rule_events]
                if ordinal and ep:
                    want = min(ep) if ordinal.group(1) == "first" else max(ep)
                    if abs(value - want) > tol:
                        out.append(
                            Finding(
                                "time",
                                UNSUPPORTED,
                                f"says the {ordinal.group(1)} entry/crossing was at {label} but "
                                f"the episode's {ordinal.group(1)} one is at {want:g} s",
                            )
                        )
                        continue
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


RE_RULE_REF = re.compile(r"\b(?:zone|line)\s+([a-z][a-z0-9]*_[a-z0-9_]*)\b")
RE_NAMED_TRACK = re.compile(
    r"\b(?:vehicles?|tracks?|ids?|tracked as)\s*#?\s*(\d+)\b(?!\.\d)"
    r"((?:\s*(?:,|and|&)\s*#?\d+\b(?!\.\d))*)"
)


def _named_track_ids(clean: str) -> list[int]:
    """Track ids the statement names ("Tracked vehicle 259", "vehicles 259 and 316", "track #7")."""
    out: list[int] = []
    for m in RE_NAMED_TRACK.finditer(clean):
        out.append(int(m.group(1)))
        out += [int(x) for x in re.findall(r"\d+", m.group(2))]
    return list(dict.fromkeys(out))


def _stated_numbers(clean: str, named_ids) -> set:
    nums = {
        int(x)
        for x in re.findall(
            r"(?<![\w.])(\d+)(?!\.\d)(?!\s*(?:s|sec|secs|seconds?)\b)(?![\w])", clean
        )
    }
    nums |= {NUMBER_WORDS[w] for w in re.findall(r"\b\w+\b", clean) if w in NUMBER_WORDS}
    return nums - set(named_ids)


def _key_relevance(keys, catalog, clean, mentioned_rules, named_ids):
    """A cited aggregate key must be the one the statement is about: its figure is the one the
    statement states, and its kind (class, direction, rule, ...) is what the statement talks
    about. Otherwise the citation is evidence for something else (`uncertain`)."""
    from pipeline import claimagg

    out: list[Finding] = []
    stated = _stated_numbers(clean, named_ids)
    said = {CLASS_WORDS[w] for w in re.findall(r"\b\w+\b", clean) if w in CLASS_WORDS}
    labels = {lab for c in split_clauses(clean) for lab in [_claimed_direction(c)[0]] if lab}
    rules = {r.lower() for r in mentioned_rules}
    for k in keys:
        e, kind = catalog[k], k.split(":")[1]
        why = None
        if kind == "rule":
            if k.split(":", 3)[3].lower() not in rules:
                why = f"names no rule {k.split(':', 3)[3]}"
        elif e["value"] not in stated:
            why = f"its figure {e['value']} is not a number the statement states"
        elif kind == "stable_class" and k.split(":")[2] not in said:
            why = f"the statement names no {k.split(':')[2]}"
        elif kind == "direction" and k.split(":")[2] not in labels:
            why = f"the statement claims no {k.split(':')[2]} direction"
        elif k == "agg:no_reliable_class" and not claimagg.RE_UNRELIABLE.search(clean):
            why = "the statement does not talk about tracks without a reliable class"
        elif k == "agg:stable_class_tracks" and not (
            claimagg.RE_STABLE_CUE.search(clean) or claimagg.RE_HAS_STABLE.search(clean)
        ):
            why = "the statement does not talk about tracks with a stable class"
        elif k in ("agg:class_uncertain", "agg:insufficient_observations"):
            why = "the checker cannot read statements about this group"
        if why:
            out.append(
                Finding("key", UNCERTAIN, f"cites {k} but {why}: the key is not evidence for it")
            )
    return out


def check_statement(
    text: str, event_ids, members: dict, tcs: dict[int, TrackClass], aggregate_keys=()
):
    """Pure. members: {event id: event}, tcs: {track id: TrackClass} for the whole episode.
    `aggregate_keys` (writer-v3) are resolved to the member events of the aggregate they name:
    those events count as cited for tracks, directions, classes and rules, but NOT for times (a
    whole-episode key would make any time "match"); a time needs an explicitly cited event or a
    rule key whose events are the rule's own. Returns (status, reason)."""
    missing = [i for i in event_ids if i not in members]
    if missing:
        return UNSUPPORTED, f"cites event ids that are not in this episode: {_fmt_ids(missing)}"
    from pipeline import claimagg

    facts = claimagg.episode_facts(members, tcs)
    keys = list(dict.fromkeys(aggregate_keys or ()))
    catalog = claimagg.aggregate_catalog(facts, tcs) if keys else {}
    bad_keys = [k for k in keys if k not in catalog]
    if bad_keys:
        return UNSUPPORTED, (
            f"cites aggregate keys that this episode does not have: {', '.join(bad_keys)}"
        )
    resolved = set(event_ids) | {i for k in keys for i in catalog[k]["event_ids"]}
    time_ids = set(event_ids) | claimagg.rule_key_event_ids(catalog, keys)
    cited = [members[i] for i in sorted(resolved)]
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
    mentioned_rules = []
    for name in rule_names:
        if re.search(re.escape(name.lower()), lowered):
            mentioned_rules.append(name)
        clean = clean.replace(name.lower(), " RULE ")  # rule names contain 'trucks', 'lane', ...

    findings: list[Finding] = []
    # A statement that names track ids is about THOSE tracks: each id must be among the cited
    # tracks, and direction, class, time and rule claims are then checked against the named
    # tracks' own cited events, not pooled with events of other cited tracks.
    named_ids = _named_track_ids(clean)
    scope_cited, scope_by_track, scope_tids = cited, by_track, tids
    if named_ids:
        in_episode = {e.track_id for e in members.values() if e.track_id is not None}
        for t in named_ids:
            if t not in in_episode:
                findings.append(
                    Finding(
                        "track",
                        UNSUPPORTED,
                        f"names track {t}, which has no events in this episode",
                    )
                )
            elif t not in by_track:
                findings.append(
                    Finding(
                        "track",
                        UNSUPPORTED,
                        f"names track {t} but none of the cited events belong to it "
                        f"(cited tracks: {_fmt_ids(tids) or 'none'})",
                    )
                )
            else:
                findings.append(Finding("track", SUPPORTED, f"track {t} is among the cited tracks"))
        scope_by_track = {t: v for t, v in by_track.items() if t in named_ids}
        scope_tids = sorted(scope_by_track)
        scope_cited = [e for e in cited if e.track_id in scope_by_track]
    time_cited = [
        e
        for e in (members[i] for i in sorted(time_ids))
        if not named_ids or e.track_id in scope_by_track
    ]

    if named_ids and claimagg.RE_UNRELIABLE.search(clean):
        # "... had no reliable class, including tracked vehicle 384": the named track must be one
        for t in (t for t in named_ids if t in facts.tracks):
            if t in facts.nonstable:
                state = tcs[t].state if t in tcs else "no class summary"
                findings.append(
                    Finding("class", SUPPORTED, f"track {t} has no reliable class ({state})")
                )
            else:
                findings.append(
                    Finding(
                        "class",
                        UNSUPPORTED,
                        f"says track {t} has no reliable class but it is stable "
                        f"{facts.dominant[t]}",
                    )
                )

    mentioned_rules_set = set(mentioned_rules)
    known = {n.lower() for n in rule_names}
    for ref in dict.fromkeys(RE_RULE_REF.findall(lowered)):
        if ref not in known:
            findings.append(
                Finding(
                    "rule", UNSUPPORTED, f"names rule {ref}, which has no events in this episode"
                )
            )
    for name in mentioned_rules:
        kinds = {e.kind for e in members.values() if e.rule_name == name}
        mm = re.search(
            rf"\b(enter(?:ed)?|cross(?:ed|ing)?)?\s*(?:the\s+)?(zone|line)\s+{re.escape(name.lower())}",
            lowered,
        )
        if mm:
            verb, noun = mm.group(1) or "", mm.group(2)
            wrong = (
                (noun == "zone" and "zone_entry" not in kinds)
                or (noun == "line" and "line_crossing" not in kinds)
                or (verb.startswith("enter") and "zone_entry" not in kinds)
                or (verb.startswith("cross") and "line_crossing" not in kinds)
            )
            if wrong:
                findings.append(
                    Finding(
                        "rule",
                        UNSUPPORTED,
                        f"says '{(verb + ' ' + noun).strip()} {name}' but this rule's events in "
                        f"the episode are {', '.join(sorted(kinds))}",
                    )
                )
        if any(e.rule_name == name for e in scope_cited):
            which = "a cited event of the named track" if named_ids else "a cited event"
            findings.append(Finding("rule", SUPPORTED, f"rule {name} appears on {which}"))
        else:
            which = "cited event of the named track" if named_ids else "cited event"
            findings.append(
                Finding("rule", UNSUPPORTED, f"mentions rule {name} but no {which} belongs to it")
            )

    bad_terms = sorted({m.group(0) for m in DENY.finditer(clean)})
    if bad_terms:
        findings.append(
            Finding(
                "wording",
                UNSUPPORTED,
                f"uses terms the events cannot support: {', '.join(bad_terms)}",
            )
        )

    # Whole-window claims are compared with the episode's real figures (lazy import: claimagg
    # builds on this module's regexes). If it read a count, the cited-track count check is skipped.
    named = mentioned_rules
    agg, handled, class_used = claimagg.check_aggregates(clean, named, set(scope_tids), facts)
    findings += agg
    of_form = class_used
    if not handled:
        count_findings, of_form = _check_counts(clean, scope_tids, tcs)
        findings += count_findings
    findings += _key_relevance(keys, catalog, clean, mentioned_rules, named_ids)
    class_keys = {k.split(":", 2)[2] for k in keys if k.startswith("agg:stable_class:")}
    if class_keys:  # the class words must be those of the class aggregates the statement cites
        said = {CLASS_WORDS[w] for w in re.findall(r"\b\w+\b", clean) if w in CLASS_WORDS}
        if said - class_keys:
            findings.append(
                Finding(
                    "class",
                    UNSUPPORTED,
                    f"names {sorted(said - class_keys)} but the cited class aggregates are for "
                    f"{sorted(class_keys)}",
                )
            )
        elif said:
            findings.append(
                Finding("class", SUPPORTED, "named class matches the cited class aggregate key")
            )
    if not of_form:
        findings += _check_class(clean, scope_tids, tcs)
    findings += _check_direction(clean, scope_by_track)
    if time_cited:  # nothing to compare times with when every named track is missing
        ep_rule = [
            e
            for e in members.values()
            if e.rule_name in mentioned_rules_set and e.kind in RULE_KINDS
        ]
        findings += _check_times(clean.replace(" RULE ", " "), time_cited, ep_rule)
    elif keys:
        findings += _times_without_events(clean.replace(" RULE ", " "))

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


def _episode_inputs(session, inc):
    """Members (all events of the episode) and class summaries of all its tracks."""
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
    return members, tcs


def cited_track_coverage(session, report_id: int) -> dict:
    """Distinct tracks cited by any statement of the report / distinct tracks in the episode.
    Read-only. A low value means the report's citations (and so the operator's evidence trail)
    cover only part of the episode, whatever the statements say."""
    rep = session.get(Report, report_id)
    if rep is None:
        raise ValueError(f"no report {report_id}")
    inc = session.get(Incident, rep.incident_id)
    members, tcs = _episode_inputs(session, inc)
    in_episode = {e.track_id for e in members.values() if e.track_id is not None}
    from pipeline import claimagg

    sts = session.scalars(select(ReportStatement).where(ReportStatement.report_id == rep.id)).all()
    cited_ids = {i for st in sts for i in st.event_ids}
    cited = {members[i].track_id for i in cited_ids if i in members} - {None}
    # tracks reached through aggregate keys (writer-v3); reported separately because citing
    # "agg:distinct_tracks" reaches every track without pointing at any single event
    keys = {k for st in sts for k in (st.aggregate_keys or [])}
    via_keys: set = set()
    if keys:
        catalog = claimagg.aggregate_catalog(claimagg.episode_facts(members, tcs), tcs)
        via_keys = {
            members[i].track_id
            for k in keys
            if k in catalog
            for i in catalog[k]["event_ids"]
            if i in members
        } - {None}
    n = len(in_episode)
    return {
        "cited_tracks": len(cited),
        "episode_tracks": n,
        "cited_track_coverage": round(len(cited) / n, 4) if n else None,
        "cited_track_coverage_incl_aggregate_keys": (
            round(len(cited | via_keys) / n, 4) if n else None
        ),
    }


def replay_report(session, report_id: int) -> list[dict]:
    """Re-run the current deterministic check on a report's statements WITHOUT writing anything.
    Returns one row per statement: stored status/reason next to the new ones."""
    rep = session.get(Report, report_id)
    if rep is None:
        raise ValueError(f"no report {report_id}")
    inc = session.get(Incident, rep.incident_id)
    members, tcs = _episode_inputs(session, inc)
    rows = []
    for st in session.scalars(
        select(ReportStatement)
        .where(ReportStatement.report_id == rep.id)
        .order_by(ReportStatement.position)
    ):
        new, why = check_statement(st.text, st.event_ids, members, tcs, st.aggregate_keys or [])
        rows.append(
            {
                "report_id": rep.id,
                "position": st.position,
                "text": st.text,
                "stored": st.check_status,
                "new": new,
                "new_reason": why,
            }
        )
    return rows


def export_fixture(session, incident_id: int, report_ids: list[int]) -> dict:
    """A JSON-able snapshot of one episode's events, class summaries and stored statements, so a
    test can replay real statements without a database."""
    inc = session.get(Incident, incident_id)
    members, tcs = _episode_inputs(session, inc)
    return {
        "source": f"episode {incident_id} ({inc.camera_id}) and reports {report_ids}, exported by "
        "`python -m pipeline.claimcheck export-fixture`; events and statements are real run data",
        "events": [
            {
                "id": e.id,
                "kind": e.kind,
                "track_id": e.track_id,
                "video_time_seconds": e.video_time_seconds,
                "wall_time": e.wall_time.isoformat(),
                "rule_name": e.rule_name,
                "cls": e.cls,
                "bbox": e.bbox,
            }
            for e in sorted(members.values(), key=lambda e: e.id)
        ],
        "track_classes": {
            str(t): {
                "dominant": c.dominant,
                "share": c.share,
                "observations": c.observations,
                "changes": c.changes,
                "counts": c.counts,
                "state": c.state,
            }
            for t, c in sorted(tcs.items())
        },
        "statements": [
            {
                "report_id": rid,
                "position": st.position,
                "text": st.text,
                "event_ids": st.event_ids,
                "aggregate_keys": st.aggregate_keys or [],
                "stored_status": st.check_status,
            }
            for rid in report_ids
            for st in session.scalars(
                select(ReportStatement)
                .where(ReportStatement.report_id == rid)
                .order_by(ReportStatement.position)
            )
        ],
    }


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
    members, tcs = _episode_inputs(session, inc)
    stmts = session.scalars(
        select(ReportStatement)
        .where(ReportStatement.report_id == rep.id)
        .order_by(ReportStatement.position)
    ).all()
    calls = []
    for st in stmts:
        status, reason = check_statement(
            st.text, st.event_ids, members, tcs, st.aggregate_keys or []
        )
        if llm is not None and status == SUPPORTED:
            verdict, why, call = _llm_judge(llm, st, rep.raw_output["input"])
            calls.append(call)
            if verdict in (UNSUPPORTED, UNCERTAIN):
                status, reason = verdict, f"[LLM check, non-deterministic] {why} | {reason}"
            elif verdict is None:
                reason += f" | [LLM check] {why}"
        st.check_status, st.check_reason = status, reason
    rep.status = "checked"
    coverage = cited_track_coverage(session, rep.id)
    rep.raw_output = {**rep.raw_output, "claim_check": coverage}
    if calls:
        rep.raw_output = {**rep.raw_output, "llm_check": {"calls": calls}}
    session.commit()
    counts = {
        s: sum(1 for st in stmts if st.check_status == s)
        for s in (SUPPORTED, UNSUPPORTED, UNCERTAIN)
    }
    return {"report_id": rep.id, "statements": len(stmts), **counts, **coverage}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.claimcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="check a report and store statuses (writes)")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--report-id", type=int)
    which.add_argument(
        "--incident-id",
        type=int,
        help="check every draft/checked report of this episode (failed ones are skipped)",
    )
    run.add_argument(
        "--prompt-version",
        help="with --incident-id: only reports drafted with this prompt version",
    )
    run.add_argument(
        "--llm-check",
        action="store_true",
        help="also ask an LLM (non-deterministic; can only downgrade; costs tokens)",
    )
    run.add_argument("--model", default=config.REPORT_MODEL)
    rp = sub.add_parser("replay", help="re-check stored statements, print old vs new (read-only)")
    rp.add_argument("--report-id", type=int, action="append", required=True)
    ex = sub.add_parser("export-fixture", help="snapshot an episode + statements as JSON")
    ex.add_argument("--incident-id", type=int, required=True)
    ex.add_argument("--report-id", type=int, action="append", default=[])
    ex.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory
    from pipeline.llm import AnthropicLLM, LLMConfigError

    with make_session_factory(make_engine())() as s:
        if args.cmd == "export-fixture":
            data = export_fixture(s, args.incident_id, args.report_id)
            with open(args.out, "w") as fh:
                json.dump(data, fh, indent=1)
            print(
                f"wrote {args.out}: {len(data['events'])} events, "
                f"{len(data['statements'])} statements"
            )
            return 0
        if args.cmd == "replay":
            for rid in args.report_id:
                rows = replay_report(s, rid)
                changed = [r for r in rows if r["stored"] != r["new"]]
                cov = cited_track_coverage(s, rid)
                print(
                    f"report {rid}: {len(rows)} statements, {len(changed)} change status; "
                    f"cited_track_coverage={cov['cited_track_coverage']} "
                    f"({cov['cited_tracks']}/{cov['episode_tracks']} tracks)"
                )
                for r in rows:
                    mark = "  <-- CHANGED" if r["stored"] != r["new"] else ""
                    print(f"  s{r['position']}: {r['stored']} -> {r['new']}{mark}")
                    print(f"      {r['text']}")
                    print(f"      {r['new_reason']}")
            return 0
        llm = None
        if args.llm_check:
            try:
                llm = AnthropicLLM(model=args.model)
            except LLMConfigError as exc:
                print(f"error: {exc}")
                return 2
        if args.report_id is not None:
            report_ids = [args.report_id]
        else:
            q = (
                select(Report.id)
                .where(Report.incident_id == args.incident_id)
                .where(Report.status.in_(("draft", "checked")))
                .order_by(Report.id)
            )
            if args.prompt_version:
                q = q.where(Report.prompt_version == args.prompt_version)
            report_ids = list(s.scalars(q))
            print(f"episode {args.incident_id}: checking reports {report_ids}")
        for rid in report_ids:
            print(check_report(s, rid, llm=llm))
            for st in s.scalars(
                select(ReportStatement)
                .where(ReportStatement.report_id == rid)
                .order_by(ReportStatement.position)
            ):
                print(f"{st.position}. [{st.check_status}] {st.text}\n     {st.check_reason}")
        from pipeline.export import auto_export

        auto_export(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
