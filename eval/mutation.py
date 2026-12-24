# ruff: noqa: E501
"""Mutation suite for the claim check: SYNTHETIC errors, not model errors.

Base statements: (a) the 43 stored statements of the six real drafts of 2026-12-24
(tests/fixtures/episode4_runs.json; all true statements about the episode) and (b) true keyed
statements generated from the aggregate catalog (writer-v3 style: one figure, one key), because
the stored drafts cite no keys. Each mutation makes a true statement false, or makes its evidence
wrong, in one way; the checker then runs on every mutant. A mutant is CAUGHT when its status is
not `supported`; the table also splits `unsupported` (the checker found the fault) from `uncertain`
(the checker declined to verify it). A `supported` mutant is a SURVIVOR: the checker accepted a
statement that is wrong.

Mutants are false by construction only as far as the generator's rules go (a replacement track is
chosen to differ from the original in direction, class and rule membership, a shifted range
narrows, ...); a survivor still has to be read by hand to see whether it is a checker gap or an
equivalent (still true) mutant. This suite measures nothing about how often a real model errs.

    python -m eval.mutation [--fixture PATH] [--out eval/mutation_results.md]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from pipeline import claimagg
from pipeline.claimcheck import SUPPORTED, check_statement
from pipeline.tracks import TrackClass

DEFAULT_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "episode4_runs.json"
SHIFT_S = 1.37  # moves a stated second away from every nearby event time
LARGE = 25
UNKNOWN_RULE = "day_zone_left_lane"  # not an episode rule, not a config rule
OTHER_CAMERA_RULE = "night_zone_right_carriageway"  # a real rule of the other camera
CLASS_SWAP = {"cars": "trucks", "car": "truck", "trucks": "cars", "truck": "car"}
DIRECTION_SWAP = [
    ("down and to the right in the frame", "up and to the left in the frame"),
    ("to the right in the frame", "to the left in the frame"),
    ("right in the frame", "left in the frame"),
    ("barely moved", "moved up in the frame"),
]


@dataclass
class Mutant:
    type: str
    base: str  # "report 3 #4" or "keyed agg:..."
    source: str  # "stored" | "keyed"
    text: str
    event_ids: list
    keys: list
    note: str = ""
    status: str = ""
    reason: str = ""


@dataclass
class Context:
    members: dict
    tcs: dict
    facts: claimagg.EpisodeFacts
    catalog: dict
    zone_tracks: set = field(default_factory=set)

    @property
    def tracks(self):
        return sorted(self.facts.tracks)


def load(fixture: Path = DEFAULT_FIXTURE):
    data = json.loads(Path(fixture).read_text())
    members = {
        e["id"]: SimpleNamespace(**{**e, "wall_time": datetime.fromisoformat(e["wall_time"])})
        for e in data["events"]
    }
    tcs = {
        int(t): TrackClass(
            int(t),
            c["dominant"],
            c["share"],
            c["observations"],
            c["changes"],
            c["counts"],
            c["state"],
        )
        for t, c in data["track_classes"].items()
    }
    facts = claimagg.episode_facts(members, tcs)
    catalog = claimagg.aggregate_catalog(facts, tcs)
    ctx = Context(members, tcs, facts, catalog)
    ctx.zone_tracks = {e.track_id for e in members.values() if e.kind == "zone_entry"}
    return ctx, data["statements"]


# ---- true keyed statements from the catalog --------------------------------------------------

_DIRECTION_PHRASE = {
    "down_right_frame": "moving down and to the right in the frame",
    "right_frame": "moving right in the frame",
}


def keyed_bases(ctx: Context) -> list[dict]:
    out = []

    def add(key, text):
        out.append({"key": key, "text": text, "event_ids": [], "keys": [key]})

    for key, e in ctx.catalog.items():
        v = e["value"]
        if key == "agg:distinct_tracks":
            add(key, f"{v} tracked vehicles were recorded in this episode.")
        elif key == "agg:stable_class_tracks":
            add(key, f"{v} tracked vehicles had a stable class.")
        elif key.startswith("agg:stable_class:"):
            cls = key.split(":")[2]
            if v == 1:
                add(key, f"1 tracked vehicle was consistently classified as a {cls}.")
            else:
                add(key, f"{v} tracked vehicles were consistently classified as {cls}s.")
        elif key == "agg:no_reliable_class":
            add(key, f"{v} tracked vehicles had no reliable class.")
        elif key.startswith("agg:direction:"):
            d = key.split(":")[2]
            if d in _DIRECTION_PHRASE:
                add(key, f"{v} tracked vehicles were {_DIRECTION_PHRASE[d]}.")
            elif d == "little_movement":
                add(key, f"{v} tracked vehicles barely moved.")
            elif d == "unknown":
                add(key, f"{v} tracked vehicles had no determinable direction.")
        elif key.startswith("agg:rule:zone_entry:"):
            add(key, f"{v} tracked vehicles entered zone {key.split(':')[3]}.")
    return out


# ---- generators ----------------------------------------------------------------------------------

RE_COUNT_TOKEN = re.compile(r"(?<![\w.])(\d+)(?!\.\d)(?![\w])(?!\s*(?:s|sec|secs|seconds?)\b)")
RE_ID_PREFIX = re.compile(r"\b(?:vehicles?|tracks?|ids?|seconds?|as)\s+$")
RE_DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?![\w.])")
RE_TRACK_ID = re.compile(r"\b((?:vehicles?|tracks?|tracked as)\s+)(\d+)\b(?!\.\d)")


def _count_spans(text):
    for m in RE_COUNT_TOKEN.finditer(text):
        if RE_ID_PREFIX.search(text[: m.start()]):
            continue
        yield m


def _sub(text, span, new):
    return text[: span[0]] + new + text[span[1] :]


def m_count(base, ctx):
    for m in _count_spans(base["text"]):
        n = int(m.group(1))
        for kind, new in (("plus one", n + 1), ("minus one", n - 1), ("large", n + LARGE)):
            if new < 0:
                continue
            yield "wrong count (" + kind + ")", _sub(base["text"], m.span(1), str(new)), {}, ""


def _decimal_pairs(text):
    """(index list of decimals, set of indices that are the two ends of a range)."""
    ms = list(RE_DECIMAL.finditer(text))
    ends = {}
    for i in range(len(ms) - 1):
        between = text[ms[i].end() : ms[i + 1].start()]
        if re.fullmatch(
            r"(?:\s*s(?:econds?)?)?\s+(?:and|to)\s+(?:video seconds?\s+)?(?:\d+\s*s\s*)?", between
        ) or re.fullmatch(r"(?:\s*s(?:econds?)?)?\s+(?:and|to)\s+", between):
            ends[i], ends[i + 1] = "start", "end"
    return ms, ends


def m_second(base, ctx):
    text = base["text"]
    ms, ends = _decimal_pairs(text)
    for i, m in enumerate(ms):
        v = float(m.group())
        d = len(m.group().split(".")[1])
        sign = {"start": [+1], "end": [-1]}.get(ends.get(i), [+1, -1])
        for sg in sign:
            new = f"{v + sg * SHIFT_S:.{d}f}"
            yield "wrong second (shifted)", _sub(text, m.span(), new), {}, f"{m.group()} -> {new}"
        # another cited event's time, when it differs from the stated one
        cited = sorted({round(ctx.members[i2].video_time_seconds, 2) for i2 in base["event_ids"]})
        other = [t for t in cited if abs(t - v) > 0.2 and ends.get(i) is None]
        if other:
            new = f"{other[0] if abs(other[0] - v) >= abs(other[-1] - v) else other[-1]:.{d}f}"
            yield (
                "wrong second (another cited event's)",
                _sub(text, m.span(), new),
                {},
                (f"{m.group()} -> {new}"),
            )


def _props(ctx, t):
    f = ctx.facts
    return (f.direction[t], t in f.stable and f.dominant[t], t in ctx.zone_tracks)


def _different_track(ctx, orig, cited, want_cited):
    """A track differing from `orig` in direction, class and rule membership, cited or not."""
    o = _props(ctx, orig) if orig in ctx.facts.tracks else None
    for t in ctx.tracks:
        if t == orig or ((t in cited) != want_cited):
            continue
        p = _props(ctx, t)
        if o is None or (p[0] != o[0] and p[1] != o[1] and p[2] != o[2]):
            return t
    return None


def m_track(base, ctx):
    text = base["text"]
    cited_tracks = {ctx.members[i].track_id for i in base["event_ids"]}
    for m in RE_TRACK_ID.finditer(text):
        orig = int(m.group(2))
        yield "wrong track id (nonexistent)", _sub(text, m.span(2), "9999"), {}, f"{orig} -> 9999"
        for want, label in ((False, "not cited"), (True, "other cited track")):
            r = _different_track(ctx, orig, cited_tracks, want)
            if r is not None:
                yield (
                    f"wrong track id ({label})",
                    _sub(text, m.span(2), str(r)),
                    {},
                    (f"{orig} -> {r}"),
                )


def m_class(base, ctx):
    for m in re.finditer(r"\b(cars?|trucks?)\b", base["text"]):
        yield (
            "wrong class",
            _sub(base["text"], m.span(), CLASS_SWAP[m.group()]),
            {},
            (f"{m.group()} -> {CLASS_SWAP[m.group()]}"),
        )


def m_direction(base, ctx):
    text = base["text"]
    for old, new in DIRECTION_SWAP:
        for m in re.finditer(re.escape(old), text):
            # skip a swap whose span lies inside one already swapped by a longer phrase
            if old == "right in the frame" and text[max(0, m.start() - 7) : m.start()] == "to the ":
                continue
            if (
                old == "to the right in the frame"
                and "down and to the right" in text[max(0, m.start() - 14) : m.end()]
            ):
                continue
            yield "wrong direction", _sub(text, m.span(), new), {}, f"{old} -> {new}"


def m_rule(base, ctx):
    text = base["text"]
    for m in re.finditer(r"\b(day_zone_right_lane)\b", text):
        for new, label in ((UNKNOWN_RULE, "invented"), (OTHER_CAMERA_RULE, "other camera's")):
            yield "wrong rule (" + label + " name)", _sub(text, m.span(), new), {}, f"-> {new}"
    for m in re.finditer(r"\bentered zone day_zone_right_lane", text):
        yield (
            "wrong rule (kind: crossed a line)",
            _sub(text, m.span(), "crossed line day_zone_right_lane"),
            {},
            "entered zone -> crossed line",
        )


def m_keys(base, ctx):
    if not base["keys"]:
        return
    own = base["keys"][0]
    for k in ctx.catalog:
        if k != own and not k.startswith(("agg:class_uncertain", "agg:insufficient")):
            yield "swapped aggregate key", base["text"], {"keys": [k]}, f"{own} -> {k}"
    for bad in ("agg:direction:sideways", "agg:made_up", "agg:stable_class:bus"):
        yield "unknown aggregate key", base["text"], {"keys": [bad]}, f"{own} -> {bad}"


def claimed_group(text, ctx):
    """Tracks the statement's counts are about (empty set: nothing conditioned, or not read)."""
    f = ctx.facts
    t = text.lower()
    if re.search(r"\b(?:vehicles?|tracks?|tracked as)\s+\d+", t):
        return set()  # a named track: the evidence is that track, not a group
    g: set = set()
    if re.search(r"stable class|consistently classified|classified as", t):
        g |= f.stable
    if "no reliable class" in t:
        g |= f.nonstable
    if "down and to the right" in t:
        g |= {x for x in f.tracks if f.direction[x] == "down_right_frame"}
    if re.search(r"(?<!down and )(?:moving|moved) (?:to the )?right", t):
        g |= {x for x in f.tracks if f.direction[x] == "right_frame"}
    if "barely moved" in t:
        g |= {x for x in f.tracks if f.direction[x] == "little_movement"}
    if "no determinable direction" in t:
        g |= {x for x in f.tracks if f.direction[x] == "unknown"}
    if "entered zone" in t:
        g |= ctx.zone_tracks
    return g if g and g != set(f.tracks) else set()


def m_wrong_group_events(base, ctx):
    """The same words, citing events only of tracks OUTSIDE the group the statement counts."""
    g = claimed_group(base["text"], ctx)
    if not g:
        return
    outside = [t for t in ctx.tracks if t not in g][:5]
    if not outside:
        return
    ids = sorted(e.id for e in ctx.members.values() if e.track_id in outside)
    yield (
        "wrong group (cites events outside the counted group)",
        base["text"],
        {
            "event_ids": ids,
            "keys": [],
        },
        f"citation replaced by the events of tracks {outside}, none in the counted group",
    )


def m_second_small(base, ctx):
    """A stated second moved by 0.3 s: beyond the checker's tolerance, so a real fault."""
    text = base["text"]
    ms, ends = _decimal_pairs(text)
    for i, m in enumerate(ms):
        v = float(m.group())
        d = len(m.group().split(".")[1])
        sg = {"start": +1, "end": -1}.get(ends.get(i), +1)
        new = f"{v + sg * 0.3:.{d}f}"
        yield "wrong second (0.3 s off)", _sub(text, m.span(), new), {}, f"{m.group()} -> {new}"


def m_wording(base, ctx):
    """An unsupported word appended: speed, an accident, a direction toward the camera."""
    t = base["text"].rstrip(".")
    for tail in (" at high speed", " after a collision", " while moving toward the camera"):
        yield "unsupported wording appended", t + tail + ".", {}, tail.strip()


def m_named_uncited(base, ctx):
    """Another statement's track named in addition (a track the statement does not cite)."""
    cited = {ctx.members[i].track_id for i in base["event_ids"]}
    other = next((t for t in ctx.tracks if t not in cited), None)
    if other is not None and base["event_ids"]:
        t = base["text"].rstrip(".")
        yield (
            "extra named track (not cited)",
            f"{t}, among them tracked vehicle {other}.",
            {},
            str(other),
        )


GENERATORS = [
    m_count,
    m_second,
    m_track,
    m_class,
    m_direction,
    m_rule,
    m_keys,
    m_wrong_group_events,
]
HOLDOUT = [m_second_small, m_wording, m_named_uncited]  # added after the fixes: first-run


def generate(ctx, stored, keyed, holdout=True):
    bases = [
        {
            "label": f"report {s['report_id']} #{s['position']}",
            "source": "stored",
            "text": s["text"],
            "event_ids": s["event_ids"],
            "keys": s.get("aggregate_keys", []),
        }
        for s in stored
    ] + [
        {
            "label": f"keyed {b['key']}",
            "source": "keyed",
            "text": b["text"],
            "event_ids": b["event_ids"],
            "keys": b["keys"],
        }
        for b in keyed
    ]
    mutants = []
    for b in bases:
        for gen in GENERATORS + (HOLDOUT if holdout else []):
            for mtype, text, over, note in gen(b, ctx):
                mutants.append(
                    Mutant(
                        mtype,
                        b["label"],
                        b["source"],
                        text,
                        over.get("event_ids", b["event_ids"]),
                        over.get("keys", b["keys"]),
                        note,
                    )
                )
    return bases, mutants


def run(ctx, mutants):
    for m in mutants:
        m.status, m.reason = check_statement(m.text, m.event_ids, ctx.members, ctx.tcs, m.keys)
    return mutants


def baselines(ctx, bases):
    """Every base statement is true; the checker should say `supported` before mutation."""
    return [
        (b, *check_statement(b["text"], b["event_ids"], ctx.members, ctx.tcs, b["keys"]))
        for b in bases
    ]


def summarize(mutants):
    by = defaultdict(Counter)
    for m in mutants:
        by[_family(m.type)][m.status] += 1
    return by


def _family(t):
    return t


def render(ctx, bases, base_results, mutants) -> str:
    by = defaultdict(Counter)
    for m in mutants:
        by[m.type][m.status] += 1
    lines = [
        "# Mutation suite results (synthetic errors, not model errors)",
        "",
        f"Base statements: {sum(b['source'] == 'stored' for b in bases)} stored (true) + "
        f"{sum(b['source'] == 'keyed' for b in bases)} generated keyed (true). Mutants: {len(mutants)}.",
        "caught = status not `supported`; `unsupported` = the checker found the fault, `uncertain` = "
        "it declined to verify.",
        "",
        "| mutation type | mutants | unsupported | uncertain | survived (supported) | caught % |",
        "|---|---|---|---|---|---|",
    ]
    tot = Counter()
    for t in sorted(by):
        c = by[t]
        n = sum(c.values())
        tot.update(c)
        lines.append(
            f"| {t} | {n} | {c['unsupported']} | {c['uncertain']} | {c['supported']} | "
            f"{100 * (n - c['supported']) / n:.1f} |"
        )
    n = sum(tot.values())
    lines.append(
        f"| **all** | {n} | {tot['unsupported']} | {tot['uncertain']} | {tot['supported']} | "
        f"{100 * (n - tot['supported']) / n:.1f} |"
    )
    bad_base = [(b, s, r) for b, s, r in base_results if s != SUPPORTED]
    lines += [
        "",
        f"Base statements the checker does not read as `supported` before mutation: {len(bad_base)}",
    ]
    for b, s, r in bad_base:
        lines.append(f"- {b['label']}: {s}: {b['text']} ({r[:160]})")
    surv = [m for m in mutants if m.status == SUPPORTED]
    lines += ["", f"## Survivors ({len(surv)})"]
    for m in surv:
        lines.append(f"- [{m.type}] {m.base}: {m.text}  ({m.note}; keys {m.keys})")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.mutation")
    ap.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    ap.add_argument("--out", default=str(Path(__file__).with_name("mutation_results.md")))
    args = ap.parse_args(argv)
    ctx, stored = load(Path(args.fixture))
    bases, mutants = generate(ctx, stored, keyed_bases(ctx))
    base_results = baselines(ctx, bases)
    run(ctx, mutants)
    text = render(ctx, bases, base_results, mutants)
    Path(args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
