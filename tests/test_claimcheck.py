import json

import pytest
from sqlalchemy import select

from pipeline.claimcheck import (
    SUPPORTED,
    UNCERTAIN,
    UNSUPPORTED,
    check_report,
    check_statement,
)
from pipeline.llm import FakeLLM
from pipeline.models import Event, IncidentEvent, Report, ReportStatement
from pipeline.tracks import track_class_summaries
from tests.test_writer import V, ev
from tests.test_writer import episode as episode  # noqa: F401  (fixture)


@pytest.fixture
def ctx(session, episode):  # noqa: F811
    inc, ids = episode
    members = {
        e.id: e
        for e in session.scalars(
            select(Event)
            .join(IncidentEvent, IncidentEvent.event_id == Event.id)
            .where(IncidentEvent.incident_id == inc.id)
        )
    }
    tcs = track_class_summaries(session, "c", V, {1, 2, 3})
    t1, t2, t3 = ([e.id for e in ids[k]] for k in ("t1", "t2", "t3"))

    def chk(text, event_ids):
        return check_statement(text, event_ids, members, tcs)

    # t1: [first_seen 8.0, track_seen 8.0, track_seen 9.0, line_crossing 9.4 'gate',
    #      track_seen 10.0, last_seen 10.2]; stable car moving down.
    # t2: track_seen 8/9/10, class_uncertain (car, truck, car), moving right.
    # t3: 2 observations (insufficient_observations).
    return chk, t1, t2, t3, session, inc


def status(res):
    return res[0]


def test_correct_statement_is_supported_with_reasons(ctx):
    chk, t1, *_ = ctx
    s, why = chk("A vehicle moved down the frame between 8.0 s and 10.2 s.", [t1[0], t1[-1]])
    assert s == SUPPORTED and "down_frame matches" in why and "8 s matches" in why


@pytest.mark.parametrize(
    ("text", "which", "expected"),
    [
        ("Three tracked vehicles moved down the frame.", "t1", UNSUPPORTED),  # 3 > 1 track cited
        ("3 tracked vehicles were seen.", "t1", UNSUPPORTED),
        ("One tracked vehicle was seen.", "t1+t2", UNCERTAIN),  # cites 2 tracks, says 1
        ("Two tracked vehicles were seen.", "t1+t2", SUPPORTED),
    ],
)
def test_counts(ctx, text, which, expected):
    chk, t1, t2, *_ = ctx
    ids = {"t1": t1, "t1+t2": t1[:2] + t2[:2]}[which]
    assert status(chk(text, ids)) == expected


def test_class_checks_stable_vs_mismatch_vs_non_stable(ctx):
    chk, t1, t2, t3, *_ = ctx
    cross = t1[3]
    assert status(chk("A car crossed line gate.", [cross])) == SUPPORTED
    s, why = chk("A truck crossed line gate.", [cross])
    assert s == UNSUPPORTED and "stable car" in why
    # class_uncertain track: any class word is uncertain, reason shown to the operator
    s, why = chk("A car moved right in the frame.", [t2[0], t2[-1]])
    assert s == UNCERTAIN and "class_uncertain" in why and "'a vehicle'" in why
    # insufficient_observations track
    s, why = chk("A truck was tracked at 11.0 s.", [t3[0]])
    assert s == UNCERTAIN and "insufficient_observations" in why
    # "a vehicle" about the same non-stable track is fine
    assert status(chk("A vehicle moved right in the frame.", [t2[0], t2[-1]])) == SUPPORTED


def test_n_of_m_class_mix_counts_stable_tracks_only(ctx):
    chk, t1, t2, *_ = ctx
    ids = t1[:2] + t2[:2]
    s, why = chk("1 of the 2 tracked vehicles was consistently classified as a car.", ids)
    assert s == SUPPORTED, why  # t1 stable car; t2 is class_uncertain so not counted
    s, why = chk("2 of the 2 tracked vehicles were consistently classified as cars.", ids)
    assert s == UNSUPPORTED and "only 1" in why
    # M larger than the tracks cited overstates the evidence; M smaller means the citation is broad
    assert status(chk("1 of the 3 tracked vehicles were cars.", ids)) == UNSUPPORTED
    assert status(chk("1 of the 1 tracked vehicles was a car.", ids)) == UNCERTAIN


def test_direction(ctx):
    chk, t1, t2, *_ = ctx
    s, why = chk("A vehicle moved up the frame.", [t1[0], t1[-1]])
    assert s == UNSUPPORTED and "down_frame" in why
    s, why = chk("A vehicle moved down the frame.", [t1[0]])  # one observation: cannot tell
    assert s == UNCERTAIN and "two observations" in why
    assert status(chk("A vehicle moved to the right in the frame.", [t2[0], t2[-1]])) == SUPPORTED
    s, _ = chk("A vehicle moved down and to the right in the frame.", [t1[0], t1[-1]])
    assert s == UNSUPPORTED  # diagonal claimed, track is straight down
    s, why = chk("A vehicle moved down the frame and then up the frame.", [t1[0], t1[-1]])
    assert s == UNCERTAIN and "several directions" in why


def test_times_video_wall_and_duration(ctx):
    chk, t1, *_ = ctx
    s, why = chk("A vehicle moved down the frame at 12.0 s.", [t1[0], t1[-1]])
    assert s == UNSUPPORTED and "12 s" in why
    assert status(chk("The vehicle was tracked for 2.2 seconds.", [t1[0], t1[-1]])) == SUPPORTED
    s, why = chk("The vehicle was tracked for 5 seconds.", [t1[0], t1[-1]])
    assert s == UNSUPPORTED and "span 2.20" in why
    assert status(chk("A vehicle crossed line gate at 09:00:09.4 UTC.", [t1[3]])) == SUPPORTED
    s, why = chk("A vehicle crossed line gate at 09:00:15 UTC.", [t1[3]])
    assert s == UNSUPPORTED and "UTC time" in why
    assert (
        status(chk("A vehicle crossed line gate at 09:00:09Z.", [t1[3]])) == SUPPORTED
    )  # truncated
    assert (
        status(chk("A vehicle crossed line gate at 9 s.", [t1[3]])) == SUPPORTED
    )  # rounded to 0 dp
    s, _ = chk("In the first 3 seconds a vehicle crossed line gate.", [t1[3]])
    assert s == UNCERTAIN  # relative time the events do not define


def test_rule_mentions_must_be_cited(ctx):
    chk, t1, *_ = ctx
    s, why = chk("A vehicle crossed line gate.", [t1[1]])  # a track_seen, not the crossing
    assert s == UNSUPPORTED and "gate" in why
    assert status(chk("A vehicle crossed line gate.", [t1[3]])) == SUPPORTED


def test_rule_names_are_not_mistaken_for_classes(ctx):
    chk, t1, _, _, session, inc = ctx
    crossing = ev(
        session, "line_crossing", 9.5, 1, "car", [90, 150, 110, 170], rule="heavy_trucks_line"
    )
    session.add(IncidentEvent(incident_id=inc.id, event_id=crossing.id))
    session.flush()
    members = {
        e.id: e
        for e in session.scalars(
            select(Event)
            .join(IncidentEvent, IncidentEvent.event_id == Event.id)
            .where(IncidentEvent.incident_id == inc.id)
        )
    }
    tcs = track_class_summaries(session, "c", V, {1, 2, 3})
    s, why = check_statement(
        "A vehicle crossed line heavy_trucks_line.", [crossing.id], members, tcs
    )
    assert s == SUPPORTED, why  # 'trucks' inside the rule name is not a class claim


@pytest.mark.parametrize(
    "text",
    [
        "A vehicle was speeding.",
        "A vehicle moved toward the camera.",
        "An incident occurred.",
        "A vehicle travelled at 50 km/h.",
    ],
)
def test_unsupportable_wording_is_unsupported(ctx, text):
    chk, t1, *_ = ctx
    assert status(chk(text, t1[:2])) == UNSUPPORTED


def test_nothing_checkable_is_uncertain_not_supported(ctx):
    chk, t1, *_ = ctx
    s, why = chk("Traffic was moderate.", t1[:2])
    assert s == UNCERTAIN and "nothing was verified" in why


def test_unknown_event_id_is_unsupported(ctx):
    chk, *_ = ctx
    s, why = chk("A vehicle was seen.", [999999])
    assert s == UNSUPPORTED and "not in this episode" in why


def _report(session, inc, statements, status="draft"):
    rep = Report(
        incident_id=inc.id, status=status, raw_output={"input": {"events": [], "tracks": []}}
    )
    session.add(rep)
    session.flush()
    for i, (text, ids) in enumerate(statements, 1):
        session.add(ReportStatement(report_id=rep.id, position=i, text=text, event_ids=ids))
    session.flush()
    return rep


def test_check_report_stores_status_and_reason(ctx):
    _, t1, t2, _, session, inc = ctx
    rep = _report(
        session,
        inc,
        [
            ("A vehicle moved down the frame.", [t1[0], t1[-1]]),
            ("A truck crossed line gate.", [t1[3]]),
            ("Traffic was moderate.", t1[:2]),
        ],
    )
    summary = check_report(session, rep.id)
    assert summary == {
        "report_id": rep.id,
        "statements": 3,
        "supported": 1,
        "unsupported": 1,
        "uncertain": 1,
    }
    assert rep.status == "checked"
    sts = session.scalars(select(ReportStatement).order_by(ReportStatement.position)).all()
    assert [s.check_status for s in sts] == [SUPPORTED, UNSUPPORTED, UNCERTAIN]
    assert all(s.check_reason for s in sts)
    check_report(session, rep.id)  # re-running a checked report is allowed


@pytest.mark.parametrize("status", ["approved", "rejected", "failed"])
def test_only_draft_or_checked_reports_can_be_checked(ctx, status):
    _, _, _, _, session, inc = ctx
    rep = _report(session, inc, [], status=status)
    with pytest.raises(ValueError):
        check_report(session, rep.id)


def test_llm_check_can_only_downgrade_and_is_labelled(ctx):
    _, t1, _, _, session, inc = ctx
    good = ("A vehicle moved down the frame.", [t1[0], t1[-1]])
    bad = ("A truck crossed line gate.", [t1[3]])  # deterministic: unsupported
    rep = _report(session, inc, [good, bad])
    llm = FakeLLM([json.dumps({"verdict": "unsupported", "reason": "I disagree."})])
    check_report(session, rep.id, llm=llm)
    a, b = session.scalars(select(ReportStatement).order_by(ReportStatement.position)).all()
    assert a.check_status == UNSUPPORTED and a.check_reason.startswith(
        "[LLM check, non-deterministic]"
    )
    assert b.check_status == UNSUPPORTED and "stable car" in b.check_reason
    assert len(llm.calls) == 1  # only the deterministic 'supported' statement was sent
    assert len(rep.raw_output["llm_check"]["calls"]) == 1

    rep2 = _report(session, inc, [good, bad])
    llm2 = FakeLLM([json.dumps({"verdict": "supported", "reason": "fine"})])
    check_report(session, rep2.id, llm=llm2)
    rows = session.scalars(
        select(ReportStatement)
        .where(ReportStatement.report_id == rep2.id)
        .order_by(ReportStatement.position)
    ).all()
    assert [r.check_status for r in rows] == [SUPPORTED, UNSUPPORTED]  # LLM cannot upgrade


def test_unparseable_llm_check_leaves_deterministic_status(ctx):
    _, t1, _, _, session, inc = ctx
    rep = _report(session, inc, [("A vehicle moved down the frame.", [t1[0], t1[-1]])])
    check_report(session, rep.id, llm=FakeLLM(["not json"]))
    (st,) = session.scalars(
        select(ReportStatement).where(ReportStatement.report_id == rep.id)
    ).all()
    assert st.check_status == SUPPORTED and "unparseable" in st.check_reason
