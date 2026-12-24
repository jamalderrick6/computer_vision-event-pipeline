"""writer-v2: the input carries an "aggregates" block computed in code, and the prompt tells the
model to quote it instead of counting. writer-v1 stays selectable and unchanged."""

import hashlib
import json
from collections import Counter

import pytest
from sqlalchemy import distinct, func, select

from pipeline import config
from pipeline.claimagg import Filt, episode_facts, figure
from pipeline.claimcheck import SUPPORTED, UNSUPPORTED, check_report
from pipeline.llm import FakeLLM
from pipeline.models import Event, IncidentEvent, Report, ReportStatement
from pipeline.tracks import summarize_track_classes, track_direction
from pipeline.writer import (
    PROMPTS,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_V2,
    build_writer_input,
    draft_report,
    resolve_prompt,
)
from tests.test_writer import episode as episode  # noqa: F401  (fixture)

# Fixture episode (tests/test_writer.py): track 1 stable car moving down plus one line_crossing on
# rule "gate"; track 2 class_uncertain (car, truck, car) moving right; track 3 insufficient
# observations (2), barely moving. Worked out by hand from those events:
EXPECTED_AGGREGATES = {
    "distinct_tracks": 3,
    "tracks_with_stable_class": 1,
    "stable_class_counts": {"car": 1},
    "tracks_without_reliable_class": 2,
    "tracks_class_uncertain": 1,
    "tracks_insufficient_observations": 1,
    "direction_counts": {"down_frame": 1, "little_movement": 1, "right_frame": 1},
    "rule_events": [
        {"rule_name": "gate", "kind": "line_crossing", "distinct_tracks": 1, "events": 1}
    ],
}


def test_aggregates_block_is_computed_in_code_and_matches_the_hand_count(session, episode):
    inc, _ = episode
    inp = build_writer_input(session, inc.id, "writer-v2")
    assert list(inp) == ["episode", "aggregates", "tracks", "events"]
    assert inp["aggregates"] == EXPECTED_AGGREGATES


def test_aggregates_match_the_database(session, episode):
    """Recompute every figure straight from the tables, without the aggregates code."""
    inc, _ = episode
    agg = build_writer_input(session, inc.id, "writer-v2")["aggregates"]
    member = (IncidentEvent.event_id == Event.id) & (IncidentEvent.incident_id == inc.id)
    members = session.scalars(select(Event).join(IncidentEvent, member)).all()
    tracks = {e.track_id for e in members if e.track_id is not None}
    assert (
        agg["distinct_tracks"]
        == len(tracks)
        == session.scalar(
            select(func.count(distinct(Event.track_id)))
            .join(IncidentEvent, member)
            .where(Event.track_id.is_not(None))
        )
    )
    # class states from the raw track_seen observations of those tracks
    seen = session.scalars(
        select(Event).where(Event.kind == "track_seen", Event.track_id.in_(tracks))
    ).all()
    tcs = summarize_track_classes(seen)
    stable = [t for t in tracks if t in tcs and tcs[t].state == "stable"]
    assert agg["tracks_with_stable_class"] == len(stable)
    assert agg["stable_class_counts"] == dict(Counter(tcs[t].dominant for t in stable))
    states = Counter(tcs[t].state if t in tcs else "insufficient_observations" for t in tracks)
    assert agg["tracks_class_uncertain"] == states["class_uncertain"]
    assert agg["tracks_insufficient_observations"] == states["insufficient_observations"]
    assert agg["tracks_without_reliable_class"] == len(tracks) - len(stable)
    # direction per track from that track's own member events
    dirs = Counter(
        track_direction([e for e in members if e.track_id == t])[0] for t in sorted(tracks)
    )
    assert agg["direction_counts"] == dict(sorted(dirs.items()))
    # rule events grouped in SQL
    rows = session.execute(
        select(Event.rule_name, Event.kind, func.count(distinct(Event.track_id)), func.count())
        .join(IncidentEvent, member)
        .where(Event.rule_name.is_not(None))
        .group_by(Event.rule_name, Event.kind)
        .order_by(Event.rule_name, Event.kind)
    ).all()
    assert agg["rule_events"] == [
        {"rule_name": r, "kind": k, "distinct_tracks": t, "events": n} for r, k, t, n in rows
    ]


def test_writer_and_claim_check_use_the_same_figures(session, episode):
    """What the writer is told to quote is exactly what the claim check compares against."""
    inc, _ = episode
    agg = build_writer_input(session, inc.id, "writer-v2")["aggregates"]
    members = {
        e.id: e
        for e in session.scalars(
            select(Event)
            .join(IncidentEvent, IncidentEvent.event_id == Event.id)
            .where(IncidentEvent.incident_id == inc.id)
        )
    }
    from pipeline.tracks import track_class_summaries

    tcs = track_class_summaries(session, "c", "data/videos/x.mp4", {1, 2, 3})
    f = episode_facts(members, tcs)
    assert figure(f, Filt())[0] == agg["distinct_tracks"]
    assert figure(f, Filt(stable_only=True))[0] == agg["tracks_with_stable_class"]
    for label, n in agg["direction_counts"].items():
        assert figure(f, Filt(direction=label))[0] == n
    for cls, n in agg["stable_class_counts"].items():
        assert figure(f, Filt(cls=cls, stable_only=True))[0] == n
    for r in agg["rule_events"]:
        flt = Filt(rule=r["rule_name"], rule_kind=r["kind"])
        assert figure(f, flt)[0] == r["distinct_tracks"]


def test_v1_input_is_unchanged_and_v2_only_adds_the_aggregates_block(session, episode):
    inc, _ = episode
    v1 = build_writer_input(session, inc.id, "writer-v1")
    v2 = build_writer_input(session, inc.id, "writer-v2")
    assert list(v1) == ["episode", "tracks", "events"]
    assert {k: v for k, v in v2.items() if k != "aggregates"} == v1


def test_prompts_v1_untouched_v2_says_quote_never_count(session, episode):
    assert "count distinct track_id values" in SYSTEM_PROMPT and "aggregates" not in SYSTEM_PROMPT
    for phrase in (
        "NEVER count anything yourself",
        'copied exactly from the "aggregates" block',
        "of the cited vehicles",
        "including",
        "do not state a number",
        "stable_class_counts",
        "aggregates.direction_counts",
        "aggregates.rule_events",
    ):
        assert phrase in SYSTEM_PROMPT_V2, phrase
    assert "count distinct track_id values" not in SYSTEM_PROMPT_V2
    # everything outside the counting rules is shared with v1
    for keep in ("OUTPUT", "incident, accident or violation", "class_uncertain", "video_s"):
        assert keep in SYSTEM_PROMPT and keep in SYSTEM_PROMPT_V2
    assert set(PROMPTS) == {"writer-v1", "writer-v2", "writer-v3"}


def _statements(session, inc, texts):
    ids = [e["id"] for e in build_writer_input(session, inc.id, "writer-v2")["events"]]
    return json.dumps([{"text": t, "event_ids": ids[:1]} for t in texts])


def test_draft_v2_sends_the_v2_prompt_and_stores_hashes(session, episode):
    inc, _ = episode
    llm = FakeLLM([_ok(session, inc)])
    rep = draft_report(session, llm, inc.id, prompt_version="writer-v2")
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT_V2 and '"aggregates":{"distinct_tracks":3' in user
    assert rep.prompt_version == "writer-v2"
    raw = rep.raw_output
    assert raw["input"]["aggregates"] == EXPECTED_AGGREGATES
    assert raw["input_sha256"] == hashlib.sha256((system + "\n---\n" + user).encode()).hexdigest()
    data_json = json.dumps(raw["input"], separators=(",", ":"))
    assert raw["data_sha256"] == hashlib.sha256(data_json.encode()).hexdigest()
    assert raw["system_prompt_sha256"] == hashlib.sha256(system.encode()).hexdigest()


def _ok(session, inc):
    return _statements(session, inc, ["3 tracked vehicles appeared in this window."])


def test_v1_stays_selectable_and_hashes_tell_versions_apart(session, episode):
    inc, _ = episode
    l1, l2, l3 = (
        FakeLLM([_ok(session, inc)]),
        FakeLLM([_ok(session, inc)]),
        FakeLLM([_ok(session, inc)]),
    )
    v1 = draft_report(session, l1, inc.id, prompt_version="writer-v1")
    v2a = draft_report(session, l2, inc.id, prompt_version="writer-v2")
    v2b = draft_report(session, l3, inc.id, prompt_version="writer-v2")
    assert v1.prompt_version == "writer-v1"
    assert l1.calls[0][0] == SYSTEM_PROMPT and '"aggregates"' not in l1.calls[0][1]
    assert "aggregates" not in v1.raw_output["input"]
    # replays of the same version on the same data are comparable ...
    for k in ("input_sha256", "data_sha256", "system_prompt_sha256"):
        assert v2a.raw_output[k] == v2b.raw_output[k]
    # ... and a different version can never be mistaken for them
    for k in ("input_sha256", "data_sha256", "system_prompt_sha256"):
        assert v1.raw_output[k] != v2a.raw_output[k]


def test_default_version_comes_from_config_and_unknown_versions_are_refused(
    session, episode, monkeypatch
):
    inc, _ = episode
    assert config.REPORT_PROMPT_VERSION == "writer-v2"
    assert "aggregates" in build_writer_input(session, inc.id)
    monkeypatch.setattr(config, "REPORT_PROMPT_VERSION", "writer-v1")
    assert resolve_prompt(None)[0] == "writer-v1"
    assert "aggregates" not in build_writer_input(session, inc.id)
    with pytest.raises(ValueError, match="unknown prompt version"):
        build_writer_input(session, inc.id, "writer-v9")
    with pytest.raises(ValueError, match="unknown prompt version"):
        draft_report(session, FakeLLM([]), inc.id, prompt_version="writer-v9")


def test_quoted_aggregates_pass_the_claim_check_and_a_miscount_does_not(session, episode):
    inc, _ = episode
    reply = _statements(
        session,
        inc,
        [
            "3 tracked vehicles appeared in this window.",  # distinct_tracks
            "1 of the 3 tracked vehicles was consistently classified as a car.",  # stable car
            "4 tracked vehicles appeared in this window.",  # a miscount
            "Among them, 1 was a car.",  # subset phrasing about the cited events
        ],
    )
    rep = draft_report(session, FakeLLM([reply]), inc.id, prompt_version="writer-v2")
    check_report(session, rep.id)
    sts = session.scalars(
        select(ReportStatement)
        .where(ReportStatement.report_id == rep.id)
        .order_by(ReportStatement.position)
    ).all()
    assert [s.check_status for s in sts] == [SUPPORTED, SUPPORTED, UNSUPPORTED, SUPPORTED]
    assert "episode has 3 tracks, statement says 4" in sts[2].check_reason
    assert session.get(Report, rep.id).raw_output["claim_check"]["episode_tracks"] == 3
