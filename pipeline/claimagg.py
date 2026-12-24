"""Aggregate (whole-window) claims for the claim check.

A statement such as "13 tracked vehicles were moving down and to the right" or "Of the 20 tracked
vehicles with a stable class, 19 were cars" makes a claim about the whole episode, not only about
the events it cites. This module computes the true episode-wide figure from the episode's own
events and track class summaries (the same data the writer was given) and compares it with the
stated number. Pure: no database access; claimcheck builds `members` and `tcs` from the database.

How a count claim is read
  * Default: an unqualified count is an AGGREGATE over the whole episode.
  * Subset phrasing ("at least", "including", "among them", "some of", ...) makes the sentence a
    SUBSET claim: supported if the cited tracks satisfy it, never compared with the episode total.
  * Ambiguous phrasing is `uncertain`, with the reason: counts qualified by a time range or a
    point in time (evaluated both ways), a class count while some tracks have an unreliable class,
    approximate quantities ("about 12"), several rules or directions in one clause, and counts
    whose condition this module cannot evaluate.
Everything is regex-based, so wording it does not recognise is left to the cited-event checks.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from pipeline.claimcheck import (
    _NUM,
    CLASS_WORDS,
    RE_OF,
    RE_WALL,
    ROUNDING_SLACK_S,
    SUPPORTED,
    UNCERTAIN,
    UNSUPPORTED,
    Finding,
    _claimed_direction,
    _fmt_ids,
    _named_track_ids,
    _num,
    _parse_unit_times,
    split_clauses,
)
from pipeline.tracks import CLASS_UNCERTAIN, STABLE, track_direction

_CLASS_ALT = "|".join(sorted(CLASS_WORDS, key=len, reverse=True))
RE_UNIVERSE = re.compile(
    rf"\bof the {_NUM} (?:tracked )?(?:vehicles?|tracks?)\b"
    r"(?P<q>\s+(?:with|that (?:have|had|were|are)) (?:a )?(?:stable|reliable) class(?:es)?)?"
)
RE_COUNT_GEN = re.compile(
    rf"(?<![\w.]){_NUM}\s+(?:(?:distinct|different|unique|separate)\s+)?(?:tracked\s+)?"
    r"(vehicles?|tracks?)\b"
)
RE_CLASSPAIR = re.compile(rf"(?<![\w.]){_NUM}\s+((?:[a-z-]+\s+){{0,6}}?)({_CLASS_ALT})\b")
RE_SUBSET = re.compile(
    r"\b(at least|at minimum|including|among them|among these|among those|some of|several of|"
    r"a few of|such as|for example|of those|of which|of them|of these)\b"
)
RE_INEXACT_BEFORE = re.compile(
    r"\b(more than|fewer than|less than|over|under|about|around|approximately|roughly|nearly|"
    r"almost|up to|no more than|no fewer than)\s+$"
)
RE_WINDOW_CUE = re.compile(
    r"\b(?:in|across|within|throughout|during)\s+(?:this|the|that|it|the whole|the entire|"
    r"the full)?\s*(?:window|episode|clip|segment|period)\b|\bappears? in it\b|\bin total\b"
    r"|\boverall\b|\bdistinct\b"
)
RE_STABLE_CUE = re.compile(r"\b(stable class(?:es)?|class-stable|consistently|reliably)\b")
RE_UNRELIABLE = re.compile(
    r"\b(?:no|without|lacking|lacked)\s+(?:a\s+|any\s+)?(?:reliable|stable|determinable|consistent|"
    r"clear)?\s*class(?:es)?\b|\bunreliable class(?:es)?\b|\bnot (?:consistently|reliably) "
    r"classified\b|\bclass(?:es)? (?:was|were) (?:not|un) ?(?:reliable|stable)\b"
)
RE_HAS_STABLE = re.compile(r"\b(?:had|have|has)\s+(?:a\s+)?stable class(?:es)?\b")
RE_STABLE_Q = re.compile(r"\bwith (?:a )?stable class(?:es)?\b|\bclass-stable\b")
RE_PRESENCE = re.compile(
    r"\b(appear\w*|seen|tracked|present|detected|observed|visible|identified|recorded|"
    r"entered the (?:frame|scene|window)|in the (?:frame|window|episode|clip))\b"
)
# a clause that starts with a bare number and a verb continues the previous subject: "..., and 12
# were moving right in the frame", "4 barely moved", "2 had no determinable direction"
RE_BARE_COUNT = re.compile(
    rf"^\s*(?:and\s+)?{_NUM}\s+(?=(?:were|was|are|is|had|have|has|did|also|barely|hardly|moved|"
    r"moving|entered|crossed|appeared|stayed|remained|showed|headed|travell?ed|went|stopped|"
    r"seen|observed|not)\b)"
)
RE_RULE_VERB = re.compile(r"\b(entered|enter|crossed|cross|crossing|triggered|passed|passing)\b")
RE_ID_BEFORE = re.compile(r"\b(vehicle|track|id|no\.?|#)\s*$")


@dataclass
class EpisodeFacts:
    tracks: set
    stable: set
    nonstable: set
    dominant: dict
    direction: dict
    events: list  # member events that belong to a track


def episode_facts(members: dict, tcs: dict) -> EpisodeFacts:
    by: dict[int, list] = defaultdict(list)
    for e in members.values():
        if e.track_id is not None:
            by[e.track_id].append(e)
    stable = {t for t in by if t in tcs and tcs[t].state == STABLE}
    return EpisodeFacts(
        tracks=set(by),
        stable=stable,
        nonstable=set(by) - stable,
        dominant={t: (tcs[t].dominant if t in tcs else by[t][0].cls) for t in by},
        direction={t: track_direction(v)[0] for t, v in by.items()},
        events=[e for v in by.values() for e in v],
    )


def episode_aggregates(f: EpisodeFacts, tcs: dict) -> dict:
    """The whole-episode figures the writer is told to quote (writer-v2). Computed from the same
    EpisodeFacts the claim check compares statements with, so the two cannot disagree."""
    uncertain = sum(1 for t in f.nonstable if t in tcs and tcs[t].state == CLASS_UNCERTAIN)
    rules: dict[tuple[str, str], list] = defaultdict(list)
    for e in f.events:
        if e.rule_name:
            rules[(e.rule_name, e.kind)].append(e)
    return {
        "distinct_tracks": len(f.tracks),
        "tracks_with_stable_class": len(f.stable),
        "stable_class_counts": dict(sorted(Counter(f.dominant[t] for t in f.stable).items())),
        "tracks_without_reliable_class": len(f.nonstable),
        "tracks_class_uncertain": uncertain,
        "tracks_insufficient_observations": len(f.nonstable) - uncertain,
        "direction_counts": dict(sorted(Counter(f.direction.values()).items())),
        "rule_events": [
            {
                "rule_name": rule,
                "kind": kind,
                "distinct_tracks": len({e.track_id for e in evs}),
                "events": len(evs),
            }
            for (rule, kind), evs in sorted(rules.items())
        ],
    }


def aggregate_catalog(f: EpisodeFacts, tcs: dict) -> dict[str, dict]:
    """writer-v3: every whole-episode aggregate with a citable key. {key: {"what", "value",
    "event_ids"}}; event_ids are the member events, i.e. every episode event of each member track
    (for a rule key: the rule's own events). The writer cites a key; the checker resolves it with
    THIS function, so the evidence a key stands for is computed once, in code."""
    by_track: dict[int, list[int]] = defaultdict(list)
    for e in f.events:
        by_track[e.track_id].append(e.id)

    def of_tracks(what: str, tracks: set) -> dict:
        ids = sorted(i for t in tracks for i in by_track[t])
        return {"what": what, "value": len(tracks), "event_ids": ids}

    cat = {
        "agg:distinct_tracks": of_tracks("distinct tracked vehicles in the episode", f.tracks),
        "agg:stable_class_tracks": of_tracks("tracks with a stable class", f.stable),
    }
    for cls in sorted({f.dominant[t] for t in f.stable}):
        cat[f"agg:stable_class:{cls}"] = of_tracks(
            f"tracks with a stable class that is {cls}",
            {t for t in f.stable if f.dominant[t] == cls},
        )
    uncertain = {t for t in f.nonstable if t in tcs and tcs[t].state == CLASS_UNCERTAIN}
    cat["agg:no_reliable_class"] = of_tracks("tracks without a reliable class", f.nonstable)
    cat["agg:class_uncertain"] = of_tracks("tracks whose class is uncertain", uncertain)
    cat["agg:insufficient_observations"] = of_tracks(
        "tracks with too few observations to judge a class", f.nonstable - uncertain
    )
    for d in sorted(set(f.direction.values())):
        cat[f"agg:direction:{d}"] = of_tracks(
            "tracks whose direction could not be determined"
            if d == "unknown"
            else f"tracks with image direction {d}",
            {t for t, v in f.direction.items() if v == d},
        )
    rules: dict[tuple[str, str], list] = defaultdict(list)
    for e in f.events:
        if e.rule_name:
            rules[(e.kind, e.rule_name)].append(e)
    for (kind, rule), evs in sorted(rules.items()):
        cat[f"agg:rule:{kind}:{rule}"] = {
            "what": f"distinct tracks with a {kind} on rule {rule} (the events listed are those "
            f"{kind} events)",
            "value": len({e.track_id for e in evs}),
            "event_ids": sorted(e.id for e in evs),
        }
    return cat


def rule_key_event_ids(catalog: dict, keys) -> set:
    """Events of the rule keys among `keys`: the only aggregate evidence a time claim may use."""
    return {i for k in keys if k.startswith("agg:rule:") for i in catalog[k]["event_ids"]}


@dataclass(frozen=True)
class Filt:
    cls: str | None = None
    stable_only: bool = False
    direction: str | None = None
    rule: str | None = None
    rule_kind: str | None = None
    point: tuple | None = None  # (video second, tolerance)
    window: tuple | None = None  # (low, high, tolerance)
    unreliable: bool = False  # tracks without a reliable class (class_uncertain + insufficient)


def figure(f: EpisodeFacts, flt: Filt, restrict: set | None = None) -> tuple[int, int]:
    """(low, high): how many tracks satisfy the filter. They differ only for a class filter while
    tracks with an unreliable class could also have that class."""
    cand = set(f.tracks)
    evs = f.events
    if flt.rule:
        evs = [e for e in evs if e.rule_name == flt.rule and e.kind == flt.rule_kind]
    if flt.window:
        lo, hi, tol = flt.window
        evs = [e for e in evs if lo - tol <= e.video_time_seconds <= hi + tol]
    if flt.point:
        t, tol = flt.point
        evs = [e for e in evs if abs(e.video_time_seconds - t) <= tol]
    if flt.rule or flt.window or flt.point:
        cand = {e.track_id for e in evs}
    if flt.direction:
        cand = {t for t in cand if f.direction.get(t) == flt.direction}
    if flt.stable_only:
        cand &= f.stable
    if flt.unreliable:
        cand &= f.nonstable
    if restrict is not None:
        cand &= restrict
    if flt.cls:
        sure = {t for t in cand if t in f.stable and f.dominant[t] == flt.cls}
        unsure = 0 if flt.stable_only else len(cand & f.nonstable)
        return len(sure), len(sure) + unsure
    return len(cand), len(cand)


def members_of(f: EpisodeFacts, flt: Filt) -> set:
    """Tracks that satisfy (or, for a class filter, could satisfy) the filter."""
    cand = set(f.tracks)
    evs = f.events
    if flt.rule:
        evs = [e for e in evs if e.rule_name == flt.rule and e.kind == flt.rule_kind]
        cand = {e.track_id for e in evs}
    if flt.direction:
        cand = {t for t in cand if f.direction.get(t) == flt.direction}
    if flt.stable_only:
        cand &= f.stable
    if flt.unreliable:
        cand &= f.nonstable
    if flt.cls:
        cand = {t for t in cand if (t in f.stable and f.dominant[t] == flt.cls)} | (
            set() if flt.stable_only else cand & f.nonstable
        )
    return cand


def describe(flt: Filt) -> str:
    base = "tracks"
    if flt.cls:
        base = f"stable {flt.cls} tracks" if flt.stable_only else f"{flt.cls} tracks"
    elif flt.stable_only:
        base = "stable tracks"
    if flt.unreliable:
        base = "tracks without a reliable class"
    if flt.direction == "little_movement":
        base += " with little movement"
    elif flt.direction == "unknown":
        base += " with no determinable direction"
    elif flt.direction:
        base += f" moving {flt.direction}"
    if flt.rule:
        base += f" with a {flt.rule_kind} on {flt.rule}"
    if flt.point:
        base += f" observed at {flt.point[0]:g} s"
    if flt.window:
        base += f" with an event in {flt.window[0]:g}-{flt.window[1]:g} s"
    return base


def judge(n: int, lo: int, hi: int, flt: Filt) -> tuple[str, str]:
    d = describe(flt)
    if lo == hi:
        if n == lo:
            return SUPPORTED, f"episode has {lo} {d}, as stated"
        return UNSUPPORTED, f"episode has {lo} {d}, statement says {n}"
    if lo <= n <= hi:
        return UNCERTAIN, (
            f"episode has {lo} {d} with a reliable class and {hi - lo} more whose class is not "
            f"reliable; statement says {n}, which depends on those"
        )
    return UNSUPPORTED, f"episode has {lo}-{hi} {d}, statement says {n}"


def _combine(parts: list[tuple[str, str, str]]) -> tuple[str, str]:
    """parts: (label, status, reason) for the readings of one claim."""
    statuses = {s for _, s, _ in parts}
    if statuses == {SUPPORTED}:
        return SUPPORTED, parts[0][2] + " (and within the stated time range)"
    if statuses == {UNSUPPORTED}:
        return UNSUPPORTED, "; ".join(f"{lab}: {r}" for lab, _, r in parts)
    return UNCERTAIN, "ambiguous reading, the answers differ: " + "; ".join(
        f"{lab}: {r}" for lab, _, r in parts
    )


def _clause_times(clause: str):
    tokens, leftover, ranges = _parse_unit_times(RE_WALL.sub(" ", clause))
    points = [
        (v, 0.5 * 10 ** (-d) + ROUNDING_SLACK_S)
        for v, d, _lab, _ctx, dur, in_range in tokens
        if not in_range and not dur
    ]
    rs = [(lo, hi, 0.5 * 10 ** (-d) + ROUNDING_SLACK_S) for lo, hi, d in ranges]
    return points, rs, leftover


def check_aggregates(clean: str, rules_in_text: list[str], cited_tids: set, f: EpisodeFacts):
    """Returns (findings, handled, class_used). `handled` means a count claim was read here, so
    the cited-track count check must not also judge it."""
    out: list[Finding] = []
    class_used = False
    named_ids = set(_named_track_ids(clean))
    window_cue = bool(RE_WINDOW_CUE.search(clean))
    stable_sentence = bool(RE_STABLE_CUE.search(clean))
    # clauses: split on , ; and on "and <number>" so that "13 ... down-right and 12 ... right"
    # are read as two claims (never inside a time range). A bare marker clause ("among them,")
    # applies to the next clause.
    clauses = split_clauses(clean)
    parsed = [_clause_times(c) for c in clauses]
    subset_flags = []
    for i, c in enumerate(clauses):
        marker_only = (
            i > 0 and RE_SUBSET.search(clauses[i - 1]) and len(clauses[i - 1].split()) <= 3
        )
        subset_flags.append(bool(RE_SUBSET.search(c)) or bool(marker_only))
    prior_restricted = False  # an earlier clause counted a conditioned subgroup (see class pairs)
    universe_any = False  # an "of the M ..." universe was stated
    all_ranges = [r for _p, rs, _l in parsed for r in rs]
    classes_in_text = {CLASS_WORDS[w] for w in re.findall(r"\b\w+\b", clean) if w in CLASS_WORDS}

    def emit(status, reason):
        out.append(Finding("count", status, reason))

    groups: list[Filt] = []  # conditioned groups the statement counts (class, direction, rule)

    def note_group(flt):
        if flt.cls or flt.stable_only or flt.direction or flt.rule or flt.unreliable:
            groups.append(flt)

    def read_filters(clause_text, remainder):
        """Conditions on a count, from the rest of its clause. Returns (Filt, problem, has_cond)."""
        problem = None
        direction = None
        label, bad = _claimed_direction(clause_text)
        if bad:
            problem = f"direction wording: {bad}"
        elif label:
            direction = label
        rule = kind = None
        if re.search(r"\bRULE\b", clause_text):
            if len(rules_in_text) != 1:
                problem = "several rule names appear; cannot tell which one the count refers to"
            else:
                rule = rules_in_text[0]
                kinds = {e.kind for e in f.events if e.rule_name == rule}
                verb = RE_RULE_VERB.search(clause_text)
                if verb and verb.group(1).startswith("enter") and "zone_entry" in kinds:
                    kind = "zone_entry"
                elif verb and verb.group(1).startswith("cross") and "line_crossing" in kinds:
                    kind = "line_crossing"
                elif len(kinds) == 1:
                    kind = next(iter(kinds))
                else:
                    problem = f"cannot tell which kind of event of rule {rule} is meant"
        unreliable = bool(RE_UNRELIABLE.search(clause_text))
        stable_q = (
            bool(RE_STABLE_Q.search(clause_text) or RE_HAS_STABLE.search(clause_text))
            and not unreliable
        )
        return direction, rule, kind, stable_q, unreliable, problem

    def evaluate(
        n, clause_idx, clause_text, remainder, universe_stable=False, cls=None, pair=False
    ):
        nonlocal class_used, prior_restricted
        if pair and prior_restricted and not universe_any and not subset_flags[clause_idx]:
            emit(
                UNCERTAIN,
                f"count of {n} {cls} follows a count with its own condition in the same "
                "statement: it may be a part of that group (a subset) or an episode-wide figure",
            )
            return
        direction, rule, kind, stable_q, unreliable, problem = read_filters(clause_text, remainder)
        if problem:
            emit(UNCERTAIN, f"count of {n}: {problem}")
            return
        stable_only = stable_q or universe_stable
        if cls is None:
            clause_classes = {
                CLASS_WORDS[w] for w in re.findall(r"\b\w+\b", remainder) if w in CLASS_WORDS
            }
            if len(clause_classes) > 1:
                emit(UNCERTAIN, f"count of {n}: several classes named in one clause")
                return
            cls = next(iter(clause_classes), None)
        if cls and unreliable:
            emit(UNCERTAIN, f"count of {n}: names a class and 'no reliable class' together")
            return
        if cls:
            class_used = True
            stable_only = stable_only or stable_sentence
        flt = Filt(
            cls=cls,
            stable_only=stable_only,
            direction=direction,
            rule=rule,
            rule_kind=kind,
            unreliable=unreliable,
        )
        has_cond = bool(cls or stable_only or direction or rule or unreliable)
        if not pair and (has_cond or not (window_cue or RE_PRESENCE.search(remainder))):
            prior_restricted = True
        points, ranges_c, _ = parsed[clause_idx]

        if subset_flags[clause_idx]:
            lo, _hi = figure(f, flt, restrict=cited_tids)
            if n <= lo:
                emit(
                    SUPPORTED,
                    f"subset claim: the cited tracks include {lo} {describe(flt)} "
                    f"(states {n}); not compared with the episode total",
                )
            else:
                emit(
                    UNCERTAIN,
                    f"subset claim of {n} {describe(flt)}, but the cited tracks show only {lo}; "
                    "not compared with the episode total, so it is not shown",
                )
            return
        note_group(flt)
        if not has_cond and not window_cue and not RE_PRESENCE.search(remainder):
            emit(
                UNCERTAIN,
                f"count of {n}: its condition ('{remainder.strip()[:40]}') cannot be evaluated "
                f"against the whole episode (episode has {figure(f, flt)[0]} tracks, the cited "
                f"events cover {len(cited_tids)})",
            )
            return
        if window_cue:
            emit(*judge(n, *figure(f, flt), flt))
            return
        if points:
            if has_cond or len(points) > 1:
                emit(
                    UNCERTAIN,
                    f"count of {n} is tied to a point in time ({points[0][0]:g} s) together "
                    "with other conditions; not compared with the episode total",
                )
                return
            pflt = Filt(point=points[0])
            emit(*judge(n, *figure(f, pflt), pflt))
            return
        if all_ranges and (rule or not has_cond):
            lo_t, hi_t, tol = all_ranges[0]
            wflt = Filt(
                cls=cls,
                stable_only=stable_only,
                direction=direction,
                rule=rule,
                rule_kind=kind,
                window=(lo_t, hi_t, tol),
                unreliable=unreliable,
            )
            whole = judge(n, *figure(f, flt), flt)
            ranged = judge(n, *figure(f, wflt), wflt)
            emit(*_combine([("whole episode", *whole), (f"within {lo_t:g}-{hi_t:g} s", *ranged)]))
            return
        emit(*judge(n, *figure(f, flt), flt))

    universe_stable = False
    for ci, clause in enumerate(clauses):
        text = parsed[ci][2]  # time tokens blanked out
        emitted_before = len(out)
        # --- "N of the M ..." forward form -----------------------------------------------------
        # M is the universe (all tracks, or the stable ones when the clause says so). What N counts
        # is read from the rest of the clause: a class ("... classified as cars"), "a stable class",
        # or "no reliable class". Wording with none of these falls back to the one class the
        # sentence names; otherwise the statement stays uncertain.
        for m in list(RE_OF.finditer(text)):
            n, mm, noun = _num(m.group(1)), _num(m.group(2)), m.group(3)
            universe_any = True
            text = text[: m.start()] + " " * (m.end() - m.start()) + text[m.end() :]
            stable_u = bool(RE_STABLE_Q.search(clause)) and not RE_UNRELIABLE.search(clause)
            ufl = Filt(stable_only=stable_u)
            emit(*judge(mm, *figure(f, ufl), ufl))
            cls = CLASS_WORDS.get(noun)
            if cls is None and RE_UNRELIABLE.search(text):
                nfl = Filt(unreliable=True)
                note_group(nfl)
                emit(*judge(n, *figure(f, nfl), nfl))
                continue
            if cls is None:
                in_clause = {
                    CLASS_WORDS[w] for w in re.findall(r"\b\w+\b", text) if w in CLASS_WORDS
                }
                if len(in_clause) == 1:
                    cls = next(iter(in_clause))
                elif not in_clause and RE_STABLE_CUE.search(text) and not stable_u:
                    nfl = Filt(stable_only=True)
                    note_group(nfl)
                    emit(*judge(n, *figure(f, nfl), nfl))
                    continue
                elif not in_clause and len(classes_in_text) == 1:
                    cls = next(iter(classes_in_text))
            if cls is None:
                emit(UNCERTAIN, f"'{n} of the {mm}': cannot tell which single class N refers to")
                continue
            class_used = True
            cfl = Filt(cls=cls, stable_only=stable_u or stable_sentence)
            note_group(cfl)
            emit(*judge(n, *figure(f, cfl), cfl))
        # --- "of the M tracked vehicles [with a stable class]" universe ------------------------
        for m in list(RE_UNIVERSE.finditer(text)):
            mm = _num(m.group(1))
            universe_any = True
            stable_u = bool(m.group("q"))
            universe_stable = universe_stable or stable_u
            ufl = Filt(stable_only=stable_u)
            lo, _ = figure(f, ufl)
            if mm == lo:
                emit(*judge(mm, lo, lo, ufl))
            else:
                alt = len(f.stable) if not stable_u else len(f.tracks)
                if mm == alt:
                    other = "stable-class" if not stable_u else "all"
                    emit(
                        UNCERTAIN,
                        f"states {mm} tracked vehicles; the episode has {lo} {describe(ufl)}, "
                        f"but {alt} {other} tracks (the qualifier may be missing or extra)",
                    )
                else:
                    emit(*judge(mm, lo, lo, ufl))
            text = text[: m.start()] + " " * (m.end() - m.start()) + text[m.end() :]
        # --- generic counts: "N [distinct] tracked vehicles ..." -------------------------------
        for m in list(RE_COUNT_GEN.finditer(text)):
            if RE_ID_BEFORE.search(text[: m.start()]):
                continue
            n = _num(m.group(1))
            before = text[max(0, m.start() - 16) : m.start()]
            remainder = text[: m.start()] + " " + text[m.end() :]
            q = RE_INEXACT_BEFORE.search(before)
            text = text[: m.start()] + " " * (m.end() - m.start()) + text[m.end() :]
            if q:
                emit(
                    UNCERTAIN,
                    f"states an approximate or bounded quantity ('{q.group(1)} {n}'); "
                    "not compared for equality with the episode figure",
                )
                continue
            evaluate(n, ci, clause, remainder, universe_stable)
        # --- class pairs: "19 were consistently classified as cars", "1 as a truck" ------------
        for m in list(RE_CLASSPAIR.finditer(text)):
            if RE_ID_BEFORE.search(text[: m.start()]):
                continue
            n = _num(m.group(1))
            cls = CLASS_WORDS[m.group(3)]
            before = text[max(0, m.start() - 16) : m.start()]
            q = RE_INEXACT_BEFORE.search(before)
            remainder = text[: m.start()] + " " + text[m.end() :]
            if q:
                emit(
                    UNCERTAIN,
                    f"states an approximate or bounded quantity ('{q.group(1)} {n}'); "
                    "not compared for equality with the episode figure",
                )
                continue
            evaluate(n, ci, clause, remainder, universe_stable, cls=cls, pair=True)
        # --- a bare "N were ..." clause that continues the previous subject ---------------------
        if len(out) == emitted_before:
            m = RE_BARE_COUNT.match(text)
            if m and _num(m.group(1)) not in named_ids:  # "vehicles 259 and 316 entered ..."
                n = _num(m.group(1))
                evaluate(n, ci, clause, text[m.end() :], universe_stable)
    # Evidence: a count of a conditioned group (a class, a direction, a rule) should cite at least
    # one track of that group; citing only tracks outside every counted group is not evidence for it
    if groups and cited_tids:
        union = set().union(*(members_of(f, g) for g in groups))
        if union and not (union & cited_tids):
            what = "; ".join(dict.fromkeys(describe(g) for g in groups))
            out.append(
                Finding(
                    "count",
                    UNCERTAIN,
                    f"none of the cited tracks ({_fmt_ids(sorted(cited_tids))}) is in the group "
                    f"the statement counts ({what}), so the citation is not evidence for it",
                )
            )
    return out, bool(out), class_used
