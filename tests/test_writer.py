import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from pipeline.llm import AnthropicLLM, FakeLLM, LLMConfigError, LLMResponse
from pipeline.models import Camera, Event, Incident, IncidentEvent, Report, ReportStatement
from pipeline.tracks import track_direction
from pipeline.writer import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_V2,
    DraftRejected,
    build_writer_input,
    draft_report,
    parse_statements,
)

W0 = datetime(2026, 12, 19, 9, 0, 0, tzinfo=UTC)
V = "data/videos/x.mp4"


def ev(session, kind, t, tid, cls, bbox, rule=None, path=V):
    e = Event(
        camera_id="c",
        kind=kind,
        rule_name=rule,
        video_time_seconds=t,
        wall_time=W0 + timedelta(seconds=t),
        track_id=tid,
        cls=cls,
        confidence=0.9,
        bbox=bbox,
        clip_ref={"path": path, "start_s": int(t), "end_s": int(t) + 1},
    )
    session.add(e)
    session.flush()
    return e


def box(cx, cy, h=20):
    return [cx - 10, cy - h / 2, cx + 10, cy + h / 2]


@pytest.fixture
def episode(session):
    """Episode 7-13 s: track 1 stable car moving down, track 2 class_uncertain moving right,
    track 3 insufficient_observations. Plus events outside the window / on another camera path."""
    session.add(Camera(id="c"))
    ids = {}
    ids["t1"] = [
        ev(session, "first_seen", 8, 1, "car", box(100, 100)),
        ev(session, "track_seen", 8, 1, "car", box(100, 100)),
        ev(session, "track_seen", 9, 1, "car", box(100, 140)),
        ev(session, "line_crossing", 9.4, 1, "car", box(100, 160), rule="gate"),
        ev(session, "track_seen", 10, 1, "car", box(100, 200)),
        ev(session, "last_seen", 10.2, 1, "car", box(100, 210)),
    ]
    ids["t2"] = [
        ev(session, "track_seen", 8, 2, "car", box(50, 50)),
        ev(session, "track_seen", 9, 2, "truck", box(100, 52)),
        ev(session, "track_seen", 10, 2, "car", box(150, 50)),
    ]
    ids["t3"] = [
        ev(session, "track_seen", 11, 3, "truck", box(10, 10)),
        ev(session, "track_seen", 12, 3, "car", box(10, 12)),
    ]
    ev(session, "track_seen", 30, 9, "car", box(0, 0))  # outside the window
    inc = Incident(
        camera_id="c",
        trigger_name="gate",
        trigger_type="line_crossing",
        window_start_s=7,
        window_end_s=13,
        wall_start=W0 + timedelta(seconds=7),
        wall_end=W0 + timedelta(seconds=13),
    )
    session.add(inc)
    session.flush()
    for group in ids.values():
        for e in group:
            session.add(IncidentEvent(incident_id=inc.id, event_id=e.id))
    session.flush()
    return inc, ids


def test_writer_input_has_class_state_direction_and_no_geometry(session, episode):
    inc, ids = episode
    inp = build_writer_input(session, inc.id)
    tr = {t["track_id"]: t for t in inp["tracks"]}
    assert set(tr) == {1, 2, 3}
    assert tr[1]["class_state"] == "stable" and tr[1]["dominant_class"] == "car"
    assert tr[2]["class_state"] == "class_uncertain" and tr[2]["class_counts"] == {
        "car": 2,
        "truck": 1,
    }
    assert tr[3]["class_state"] == "insufficient_observations"
    assert tr[1]["direction"] == "down_frame" and tr[2]["direction"] == "right_frame"
    assert tr[1]["direction_event_ids"] == [ids["t1"][0].id, ids["t1"][-1].id]
    assert tr[1]["track_started_in_episode"] and tr[1]["track_ended_in_episode"]
    assert tr[2]["span_s"] == [8, 10]
    assert {e["id"] for e in inp["events"]} == {e.id for g in ids.values() for e in g}
    gate = next(e for e in inp["events"] if e["kind"] == "line_crossing")
    assert gate["rule_name"] == "gate" and gate["wall_utc"] == "2026-12-19T09:00:09.400Z"
    assert inp["episode"]["triggered_by"] == ["gate"]
    assert "bbox" not in json.dumps(inp)  # the writer is never given pixel geometry


def test_track_direction_labels():
    def e(i, t, cx, cy):
        return type("E", (), {"id": i, "video_time_seconds": t, "bbox": box(cx, cy)})()

    assert track_direction([e(1, 0, 0, 0), e(2, 1, 0, 50)])[0] == "down_frame"
    assert track_direction([e(1, 0, 0, 50), e(2, 1, 0, 0)])[0] == "up_frame"
    assert track_direction([e(1, 0, 0, 0), e(2, 1, 50, 5)])[0] == "right_frame"
    assert track_direction([e(1, 0, 50, 0), e(2, 1, 0, 5)])[0] == "left_frame"
    # diagonals: both components at least sin(22.5 deg) of the movement
    assert track_direction([e(1, 0, 0, 0), e(2, 1, 40, 40)])[0] == "down_right_frame"
    assert track_direction([e(1, 0, 0, 0), e(2, 1, -40, 40)])[0] == "down_left_frame"
    assert track_direction([e(1, 0, 0, 0), e(2, 1, 40, -40)])[0] == "up_right_frame"
    assert track_direction([e(1, 0, 0, 0), e(2, 1, -40, -40)])[0] == "up_left_frame"
    # sector edge is 22.5 degrees from the axis
    assert track_direction([e(1, 0, 0, 0), e(2, 1, 50, 22)])[0] == "down_right_frame"  # 23.7 deg
    assert track_direction([e(1, 0, 0, 0), e(2, 1, 50, 20)])[0] == "right_frame"  # 21.8 deg
    assert track_direction([e(1, 0, 0, 0), e(2, 1, 2, 3)])[0] == "little_movement"
    assert track_direction([e(1, 0, 0, 0)]) == ("unknown", [])
    assert track_direction([e(1, 0, 0, 0), e(2, 0, 9, 9)]) == ("unknown", [])


VALID = {1, 2, 3}
GOOD = json.dumps([{"text": "Two tracked vehicles.", "event_ids": [1, 2]}])


def test_parse_accepts_valid_and_dedupes_ids():
    out = parse_statements(json.dumps([{"text": " a ", "event_ids": [1, 1, 2]}]), VALID)
    assert out == [{"text": "a", "event_ids": [1, 2]}]


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "```json\n" + GOOD + "\n```",
        "Here you go: " + GOOD,
        "{}",
        "[]",
        json.dumps({"statements": []}),
        json.dumps([{"text": "x"}]),
        json.dumps([{"event_ids": [1]}]),
        json.dumps([{"text": "x", "event_ids": [1], "extra": 1}]),
        json.dumps([{"text": "", "event_ids": [1]}]),
        json.dumps([{"text": 5, "event_ids": [1]}]),
        json.dumps([{"text": "x", "event_ids": []}]),
        json.dumps([{"text": "x", "event_ids": "1"}]),
        json.dumps([{"text": "x", "event_ids": ["1"]}]),
        json.dumps([{"text": "x", "event_ids": [True]}]),
        json.dumps([{"text": "x", "event_ids": [1.5]}]),
        json.dumps([{"text": "x", "event_ids": [1, 99]}]),
        json.dumps(["just a string"]),
    ],
)
def test_parse_rejects_contract_violations(bad):
    with pytest.raises(DraftRejected):
        parse_statements(bad, VALID)


def _good_for(session, inc):
    ids = [e["id"] for e in build_writer_input(session, inc.id)["events"]]
    return json.dumps([{"text": "A vehicle moved down the frame.", "event_ids": ids[:2]}])


def test_draft_success_persists_statements_and_attempt_log(session, episode):
    inc, _ = episode
    llm = FakeLLM([_good_for(session, inc)])
    rep = draft_report(session, llm, inc.id)
    assert (
        rep.status == "draft" and rep.prompt_version == "writer-v2" and rep.model == "fake-llm"
    )  # default
    (st,) = session.scalars(select(ReportStatement).where(ReportStatement.report_id == rep.id))
    assert st.position == 1 and st.check_status is None and len(st.event_ids) == 2
    (att,) = rep.raw_output["attempts"]
    assert att["ok"] and att["raw_text"] and rep.raw_output["usage"]["attempts"] == 1
    assert rep.raw_output["input"]["tracks"]  # exact writer input stored for the audit trail
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT_V2 and "class_uncertain" in user and "bbox" not in user


def test_retry_appends_reason_then_succeeds(session, episode):
    inc, _ = episode
    llm = FakeLLM(["this is not json", _good_for(session, inc)])
    rep = draft_report(session, llm, inc.id)
    assert rep.status == "draft" and len(llm.calls) == 2
    assert "previous reply was rejected" in llm.calls[1][1] and "not valid JSON" in llm.calls[1][1]
    a1, a2 = rep.raw_output["attempts"]
    assert not a1["ok"] and "not valid JSON" in a1["rejected_because"] and a2["ok"]


def test_unknown_event_id_is_rejected_and_retried(session, episode):
    inc, _ = episode
    bad = json.dumps([{"text": "x", "event_ids": [999999]}])
    rep = draft_report(session, FakeLLM([bad, _good_for(session, inc)]), inc.id)
    assert (
        rep.status == "draft"
        and "not in the episode" in rep.raw_output["attempts"][0]["rejected_because"]
    )


def test_all_attempts_rejected_gives_failed_report_without_statements(session, episode):
    inc, _ = episode
    llm = FakeLLM(["nope", "[]", json.dumps([{"text": "x", "event_ids": []}])])
    rep = draft_report(session, llm, inc.id)  # default: 1 + 2 retries
    assert rep.status == "failed" and len(llm.calls) == 3
    assert [a["ok"] for a in rep.raw_output["attempts"]] == [False, False, False]
    assert session.scalars(select(ReportStatement)).all() == []


def test_max_retries_zero_means_one_attempt(session, episode):
    inc, _ = episode
    llm = FakeLLM(["nope"])
    assert draft_report(session, llm, inc.id, max_retries=0).status == "failed"
    assert len(llm.calls) == 1


class _Stub:
    model = "stub"

    def __init__(self, stop_reason):
        self.stop_reason, self.n = stop_reason, 0

    def complete(self, system, user):
        self.n += 1
        return LLMResponse(GOOD, "stub", 10, 5, self.stop_reason, 0.1, "req_1")


@pytest.mark.parametrize("reason", ["max_tokens", "refusal"])
def test_truncated_or_refused_output_is_rejected_even_if_it_parses(session, episode, reason):
    inc, _ = episode
    stub = _Stub(reason)
    rep = draft_report(session, stub, inc.id)
    assert rep.status == "failed" and stub.n == 3
    assert reason in rep.raw_output["attempts"][0]["rejected_because"]
    assert rep.raw_output["usage"]["input_tokens"] == 30  # usage still totalled from the log


def test_llm_exception_aborts_without_retry_and_is_logged(session, episode):
    inc, _ = episode

    def boom(system, user):
        raise ConnectionError("network down")

    llm = FakeLLM([boom, GOOD])
    rep = draft_report(session, llm, inc.id)
    assert rep.status == "failed" and len(llm.calls) == 1
    assert "ConnectionError" in rep.raw_output["attempts"][0]["error"]


def test_anthropic_llm_needs_key_from_environment(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMConfigError):
        AnthropicLLM()


def test_prompt_states_the_class_and_wording_rules():
    for phrase in (
        '"a vehicle"',
        "class_uncertain",
        "insufficient_observations",
        "tracked vehicles",
        "down_frame",
        "exactly two keys",
        "no markdown fences",
    ):
        assert phrase.lower() in SYSTEM_PROMPT.lower().replace("\\\n", ""), phrase
    assert "incident, accident or violation" in SYSTEM_PROMPT  # told NOT to use the word


def test_failed_status_allowed_by_schema(session, episode):
    inc, _ = episode
    session.add(Report(incident_id=inc.id, status="failed"))
    session.flush()
