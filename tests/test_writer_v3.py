# ruff: noqa: E501
"""writer-v3: one claim per statement, times as "21.04 s", and whole-episode figures cited by
aggregate key. writer-v1 and writer-v2 stay selectable and unchanged."""

import hashlib
import json

import pytest
from sqlalchemy import select

from pipeline import config
from pipeline.claimagg import aggregate_catalog, episode_facts
from pipeline.claimcheck import SUPPORTED, UNSUPPORTED, check_report, cited_track_coverage
from pipeline.export import report_record
from pipeline.llm import FakeLLM
from pipeline.models import Event, IncidentEvent, Report, ReportStatement
from pipeline.tracks import track_class_summaries
from pipeline.writer import (
    KEYED_AGGREGATES,
    PROMPTS,
    SYSTEM_PROMPT_V2,
    SYSTEM_PROMPT_V3,
    DraftRejected,
    build_writer_input,
    draft_report,
    format_report,
    parse_statements,
)
from tests.test_writer import episode as episode  # noqa: F401  (fixture)

# Fixture episode (tests/test_writer.py): track 1 stable car moving down plus one line_crossing on
# rule "gate"; track 2 class_uncertain moving right; track 3 insufficient observations, barely moving.


def _v3_input(session, inc):
    return build_writer_input(session, inc.id, "writer-v3")


def test_v3_is_registered_and_v2_is_untouched():
    assert set(PROMPTS) == {"writer-v1", "writer-v2", "writer-v3"} and KEYED_AGGREGATES == {
        "writer-v3"
    }
    assert (
        PROMPTS["writer-v2"][0] is SYSTEM_PROMPT_V2 and PROMPTS["writer-v3"][0] is SYSTEM_PROMPT_V3
    )
    assert (
        hashlib.sha256(SYSTEM_PROMPT_V2.encode()).hexdigest()
        != hashlib.sha256(SYSTEM_PROMPT_V3.encode()).hexdigest()
    )
    assert config.REPORT_PROMPT_VERSION == "writer-v2"  # v3 is opt-in until it has been run
    for needle in (
        '"aggregate_keys"',
        "One claim per statement",
        'two decimals followed by " s"',
        '"21.04 s"',
        "agg:direction:<label>",
        "agg:stable_class:<class>",
        "agg:rule:<kind>:<rule_name>",
    ):
        assert needle in SYSTEM_PROMPT_V3, needle
    for gone in ("aggregates.direction_counts", "aggregates.rule_events", "stable_class_counts"):
        assert gone not in SYSTEM_PROMPT_V3, gone


def test_v3_input_carries_a_keyed_block_and_the_same_tracks_and_events_as_v2(session, episode):
    inc, _ = episode
    v2 = build_writer_input(session, inc.id, "writer-v2")
    v3 = _v3_input(session, inc)
    assert list(v3) == ["episode", "aggregates", "tracks", "events"]
    assert v3["tracks"] == v2["tracks"] and v3["events"] == v2["events"]
    agg = v3["aggregates"]
    assert agg["agg:distinct_tracks"]["value"] == v2["aggregates"]["distinct_tracks"] == 3
    assert agg["agg:stable_class:car"]["value"] == 1
    assert agg["agg:no_reliable_class"]["value"] == 2
    assert agg["agg:direction:down_frame"]["value"] == 1
    assert agg["agg:rule:line_crossing:gate"]["value"] == 1
    assert all(set(v) == {"what", "value", "event_ids"} for v in agg.values())
    # member events: every event of the member tracks (a rule key: the rule's own events)
    by_track = {t["track_id"]: set(t["event_ids"]) for t in v3["tracks"]}
    assert set(agg["agg:stable_class:car"]["event_ids"]) == by_track[1]
    assert set(agg["agg:direction:right_frame"]["event_ids"]) == by_track[2]
    assert set(agg["agg:distinct_tracks"]["event_ids"]) == by_track[1] | by_track[2] | by_track[3]
    rule_ids = [e["id"] for e in v3["events"] if e.get("rule_name") == "gate"]
    assert agg["agg:rule:line_crossing:gate"]["event_ids"] == rule_ids


def test_catalog_is_recomputed_identically_by_the_checker_side(session, episode):
    inc, _ = episode
    evs = session.scalars(
        select(Event)
        .join(IncidentEvent, IncidentEvent.event_id == Event.id)
        .where(IncidentEvent.incident_id == inc.id)
    ).all()
    tids = {e.track_id for e in evs if e.track_id is not None}
    tcs = track_class_summaries(session, inc.camera_id, evs[0].clip_ref["path"], tids)
    facts = episode_facts({e.id: e for e in evs}, tcs)
    assert aggregate_catalog(facts, tcs) == _v3_input(session, inc)["aggregates"]


def test_parse_keeps_the_v1_v2_contract_and_extends_it_for_v3():
    ids, keys = {1, 2, 3}, {"agg:distinct_tracks", "agg:direction:down_frame"}
    v2 = json.dumps([{"text": "a", "event_ids": [1]}])
    assert parse_statements(v2, ids)[0] == {"text": "a", "event_ids": [1]}
    with pytest.raises(DraftRejected, match="exactly"):  # v2 contract refuses the extra key
        parse_statements(json.dumps([{"text": "a", "event_ids": [1], "aggregate_keys": []}]), ids)
    with pytest.raises(DraftRejected, match="exactly 'aggregate_keys' and 'event_ids' and 'text'"):
        parse_statements(v2, ids, keys)
    ok = json.dumps(
        [
            {
                "text": " a ",
                "event_ids": [],
                "aggregate_keys": ["agg:distinct_tracks", "agg:distinct_tracks"],
            }
        ]
    )
    assert parse_statements(ok, ids, keys) == [
        {"text": "a", "event_ids": [], "aggregate_keys": ["agg:distinct_tracks"]}
    ]
    both = json.dumps([{"text": "a", "event_ids": [1, 1], "aggregate_keys": []}])
    assert parse_statements(both, ids, keys)[0]["event_ids"] == [1]
    for bad, why in [
        ([{"text": "a", "event_ids": [], "aggregate_keys": []}], "no event_ids"),
        ([{"text": "a", "event_ids": [9], "aggregate_keys": []}], "not in the episode"),
        ([{"text": "a", "event_ids": [1], "aggregate_keys": ["agg:nope"]}], "do not exist"),
        ([{"text": "a", "event_ids": [1], "aggregate_keys": [3]}], "array of strings"),
        (
            [{"text": "a", "event_ids": [1], "aggregate_keys": "agg:distinct_tracks"}],
            "array of strings",
        ),
    ]:
        with pytest.raises(DraftRejected, match=why):
            parse_statements(json.dumps(bad), ids, keys)


def _draft_v3(session, inc, statements):
    return draft_report(
        session, FakeLLM([json.dumps(statements)]), inc.id, prompt_version="writer-v3"
    )


def test_v3_draft_stores_keys_is_checked_through_them_and_exports(session, episode):
    inc, _ = episode
    inp = _v3_input(session, inc)
    down = inp["aggregates"]["agg:direction:down_frame"]
    first_event = inp["events"][0]["id"]
    rep = _draft_v3(
        session,
        inc,
        [
            {
                "text": "1 tracked vehicle was moving down the frame.",
                "event_ids": [],
                "aggregate_keys": ["agg:direction:down_frame"],
            },
            {
                "text": "3 tracked vehicles were recorded in this episode.",
                "event_ids": [first_event],
                "aggregate_keys": ["agg:distinct_tracks"],
            },
            {
                "text": "2 tracked vehicles were moving down the frame.",
                "event_ids": [],
                "aggregate_keys": ["agg:direction:down_frame"],
            },
        ],
    )
    assert rep.prompt_version == "writer-v3" and rep.status == "draft"
    sts = (
        session.query(ReportStatement)
        .filter_by(report_id=rep.id)
        .order_by(ReportStatement.position)
        .all()
    )
    assert [s.aggregate_keys for s in sts] == [
        ["agg:direction:down_frame"],
        ["agg:distinct_tracks"],
        ["agg:direction:down_frame"],
    ]
    assert sts[0].event_ids == [] and down["event_ids"]
    assert "keys=['agg:direction:down_frame']" in format_report(rep, sts)
    summary = check_report(session, rep.id)
    assert (summary["supported"], summary["unsupported"]) == (2, 1)
    got = [(s.check_status, s.check_reason) for s in sts]
    assert got[0][0] == SUPPORTED and got[1][0] == SUPPORTED and got[2][0] == UNSUPPORTED
    assert "statement says 2" in got[2][1]
    # explicit coverage counts only cited events; the keys reach every track
    cov = cited_track_coverage(session, rep.id)
    assert cov["cited_tracks"] == 1 and cov["cited_track_coverage_incl_aggregate_keys"] == 1.0
    rec = report_record(session, session.get(Report, rep.id))
    assert [s["aggregate_keys"] for s in rec["statements"]][0] == ["agg:direction:down_frame"]
    assert rec["claim_check"]["cited_track_coverage_incl_aggregate_keys"] == 1.0
    assert rec["report"]["prompt_version"] == "writer-v3"


def test_v3_rejects_unknown_keys_then_accepts_a_corrected_reply(session, episode):
    inc, _ = episode
    bad = json.dumps([{"text": "a", "event_ids": [], "aggregate_keys": ["agg:made_up"]}])
    good = json.dumps(
        [
            {
                "text": "3 tracked vehicles were recorded.",
                "event_ids": [],
                "aggregate_keys": ["agg:distinct_tracks"],
            }
        ]
    )
    llm = FakeLLM([bad, good])
    rep = draft_report(session, llm, inc.id, prompt_version="writer-v3")
    assert rep.status == "draft" and rep.raw_output["usage"]["attempts"] == 2
    assert "do not exist" in rep.raw_output["attempts"][0]["rejected_because"]
    assert "rejected" in llm.calls[1][1]


def test_v2_statements_have_no_keys_and_keep_their_hashes_apart_from_v3(session, episode):
    inc, _ = episode
    ids = [e["id"] for e in build_writer_input(session, inc.id, "writer-v2")["events"]][:1]
    r2 = draft_report(
        session,
        FakeLLM([json.dumps([{"text": "a", "event_ids": ids}])]),
        inc.id,
        prompt_version="writer-v2",
    )
    st = session.query(ReportStatement).filter_by(report_id=r2.id).one()
    assert st.aggregate_keys == []
    r3 = _draft_v3(session, inc, [{"text": "a", "event_ids": ids, "aggregate_keys": []}])
    for k in ("input_sha256", "data_sha256", "system_prompt_sha256"):
        assert r2.raw_output[k] != r3.raw_output[k], k


def test_migration_0003_adds_the_column():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "alembic" / "versions" / "0003_statement_aggregate_keys.py"
    spec = importlib.util.spec_from_file_location("m0003", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (mod.revision, mod.down_revision) == ("0003", "0002")
