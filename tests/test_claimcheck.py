import json

import pytest
from sqlalchemy import select

from pipeline.claimcheck import (
    SUPPORTED,
    UNCERTAIN,
    UNSUPPORTED,
    check_report,
    check_statement,
    cited_track_coverage,
    replay_report,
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
        # an unqualified count is an episode-wide claim: the fixture episode has exactly 3 tracks
        ("Three tracked vehicles moved down the frame.", "t1", UNSUPPORTED),  # 1 moves down
        ("3 tracked vehicles were seen.", "t1", SUPPORTED),  # true for the episode; citation is t1
        ("One tracked vehicle was seen.", "t1+t2", UNSUPPORTED),  # episode has 3, not 1
        ("Two tracked vehicles were seen.", "t1+t2", UNSUPPORTED),  # 2 cited, but the episode has 3
        # subset phrasing is judged on the cited tracks only, never against the episode total
        ("At least two tracked vehicles were seen.", "t1+t2", SUPPORTED),
        ("At least three tracked vehicles were seen.", "t1+t2", UNCERTAIN),  # cited tracks show 2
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


def test_n_of_m_class_mix_is_checked_against_the_episode(ctx):
    chk, t1, t2, t3, *_ = ctx
    ids = t1[:2] + t2[:2] + t3[:1]  # all three tracks of the episode
    s, why = chk("1 of the 3 tracked vehicles was consistently classified as a car.", ids)
    assert s == SUPPORTED, why  # t1 is the only stable car; t2 class_uncertain, t3 insufficient
    s, why = chk("2 of the 3 tracked vehicles were consistently classified as cars.", ids)
    assert s == UNSUPPORTED and "episode has 1 stable car tracks, statement says 2" in why
    # M is the episode total, not the number of tracks the statement happens to cite
    s, why = chk("1 of the 2 tracked vehicles was consistently classified as a car.", ids)
    assert s == UNSUPPORTED and "episode has 3 tracks, statement says 2" in why
    # without "consistently", the 2 tracks with an unreliable class might also be cars: 1 to 3
    s, why = chk("2 of the 3 tracked vehicles were cars.", ids)
    assert s == UNCERTAIN and "class is not reliable" in why
    assert status(chk("4 of the 3 tracked vehicles were cars.", ids)) == UNSUPPORTED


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
        # statements cite t1's events only (events of 1 of the episode's 3 tracks)
        "cited_tracks": 1,
        "episode_tracks": 3,
        "cited_track_coverage": 0.3333,
        "cited_track_coverage_incl_aggregate_keys": 0.3333,
    }
    assert rep.raw_output["claim_check"]["cited_track_coverage"] == 0.3333  # stored with the report
    assert rep.raw_output["input"] == {"events": [], "tracks": []}  # existing keys are kept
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


# --- fixes after the first real runs (reports 1 and 2, episode 11) -------------------------------
from datetime import UTC, datetime, timedelta  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from pipeline.tracks import STABLE, TrackClass  # noqa: E402

_T0 = datetime(2026, 12, 19, 9, 0, 0, tzinfo=UTC)


def _pure(events):
    """events: [(event id, track id, video time, rule)] -> chk(text, ids) with all tracks stable
    cars. Pure, no database."""
    members = {
        i: SimpleNamespace(
            id=i,
            track_id=t,
            video_time_seconds=v,
            wall_time=_T0 + timedelta(seconds=v),
            rule_name=r,
            cls="car",
            kind="zone_entry",
            bbox=[0, 0, 10, 10],
        )
        for i, t, v, r in events
    }
    tcs = {t: TrackClass(t, "car", 1.0, 5, 0, {"car": 5}, STABLE) for t in {e[1] for e in events}}
    return lambda text, ids: check_statement(text, ids, members, tcs)


# The real zone_entry events cited by report 2, statement 3 (ids, tracks and times from the DB).
_ZONE = [
    (2689, 259, 21.36, "day_zone_right_lane"),
    (2692, 278, 21.92, "day_zone_right_lane"),
    (2718, 276, 22.72, "day_zone_right_lane"),
    (2744, 316, 24.0, "day_zone_right_lane"),
    (2787, 334, 25.84, "day_zone_right_lane"),
    (2809, 385, 26.4, "day_zone_right_lane"),
    (2830, 322, 27.12, "day_zone_right_lane"),
]
_ZONE_IDS = [e[0] for e in _ZONE]
_REPORT2_S3 = (
    "7 tracked vehicles entered zone day_zone_right_lane between 21.36 s and 27.12 s, "
    "a span of 5.76 s."
)


def test_duration_phrase_is_checked_against_cited_event_times_not_as_a_timestamp():
    chk = _pure(_ZONE)
    s, why = chk(_REPORT2_S3, _ZONE_IDS)  # 27.12 - 21.36 = 5.76
    assert s == SUPPORTED, why
    assert "duration 5.76 s matches the cited events' span 5.76 s" in why
    assert "21.36 s matches a cited event" in why and "27.12 s matches a cited event" in why


@pytest.mark.parametrize(
    "phrase",
    [
        "a span of 5.76 s",
        "The entries lasted 5.76 s",
        "over a period of 5.76 s",
        "for 5.76 s",
        "The first and last entries were 5.76 seconds apart",
    ],
)
def test_duration_phrases_all_verify_as_a_difference(phrase):
    chk = _pure(_ZONE)
    s, why = chk(f"{phrase}.", [2689, 2830])
    assert s == SUPPORTED and "duration 5.76 s" in why, why
    s, why = chk(phrase.replace("5.76", "6.5") + ".", [2689, 2830])
    assert s == UNSUPPORTED and "duration of 6.5 s" in why and "span 5.76 s" in why, why


def test_duration_tolerance_is_0_06_s():
    chk = _pure(_ZONE)
    assert status(chk("a span of 5.82 s.", [2689, 2830])) == SUPPORTED  # 0.06 off
    assert status(chk("a span of 5.83 s.", [2689, 2830])) == UNSUPPORTED  # 0.07 off


def test_duration_with_one_cited_time_is_uncertain():
    chk = _pure(_ZONE)
    s, why = chk("The entry lasted 3.0 s.", [2689])
    assert s == UNCERTAIN and "fewer than two distinct cited event times" in why


@pytest.mark.parametrize(
    ("text", "ids", "expected"),
    [
        (
            "Tracked vehicle 259 entered zone day_zone_right_lane at video_s 21.36.",
            [2689],
            SUPPORTED,
        ),
        (
            "Tracked vehicle 316 entered zone day_zone_right_lane at video_s 24.0.",
            [2744],
            SUPPORTED,
        ),
        # a wrong video_s is now caught instead of being ignored
        (
            "Tracked vehicle 259 entered zone day_zone_right_lane at video_s 22.0.",
            [2689],
            UNSUPPORTED,
        ),
        ("Tracked vehicle 259 entered zone day_zone_right_lane at 21.36 s.", [2689], SUPPORTED),
        ("Tracked vehicle 259 entered zone day_zone_right_lane at 22.0 s.", [2689], UNSUPPORTED),
    ],
)
def test_video_s_and_plain_seconds_are_parsed_the_same_way(text, ids, expected):
    s, why = _pure(_ZONE)(text, ids)
    assert s == expected, why


def test_video_s_range_checks_both_ends():
    chk = _pure(_ZONE)
    s, why = chk("Seen from video_s 21.36 to 27.12.", [2689, 2830])
    assert s == SUPPORTED, why
    assert "video_s 21.36 matches" in why and "27.12 s matches" in why
    s, why = chk("Seen from video_s 21.36 to 28.0.", [2689, 2830])  # second end is wrong
    assert s == UNSUPPORTED and "28 s" in why, why
    assert status(chk("Seen from 21.36 to 27.12 s.", [2689, 2830])) == SUPPORTED


@pytest.mark.parametrize(
    "text",
    [
        "Tracked vehicle 259 entered zone day_zone_right_lane at video_s twenty-one.",
        "Tracked vehicle 259 entered zone day_zone_right_lane at 21360 ms.",
        "Tracked vehicle 259 entered zone day_zone_right_lane at 0:21.",
        "Tracked vehicle 259 entered zone day_zone_right_lane at frame 534.",
        "Tracked vehicle 259 entered zone day_zone_right_lane at about 21.36.",
        "Tracked vehicle 259 entered zone day_zone_right_lane at 21.36 and again at 22.4.",
    ],
)
def test_unparsed_time_like_text_makes_the_statement_uncertain_not_supported(text):
    s, why = _pure(_ZONE)(text, [2689])
    # the rule and track are fine, so only the unparsed token can move it off "supported"
    assert s == UNCERTAIN, why
    assert "cannot parse" in why


def test_numbers_that_are_not_times_do_not_trigger_the_unparsed_rule():
    chk = _pure(_ZONE)
    s, why = chk("7 tracked vehicles entered zone day_zone_right_lane.", _ZONE_IDS)
    assert s == SUPPORTED, why
    s, why = chk("Between 1 and 2 tracked vehicles entered zone day_zone_right_lane.", [2689])
    assert "cannot parse" not in why


def test_distinct_count_is_compared_with_the_episode_not_the_citation():
    # report 1, statement 1 pattern: "32 distinct tracked vehicles" cited with two event ids. The
    # fixture episode has 7 tracks, so the claim is unsupported, with the true figure in the reason.
    chk = _pure(_ZONE)
    text = (
        "The episode window covers video_s 21.36 to 27.12 across the cited events, "
        "and 32 distinct tracked vehicles appear in it."
    )
    s, why = chk(text, [2689, 2830])
    assert s == UNSUPPORTED, why
    assert "episode has 7 tracks, statement says 32" in why
    assert "verified: time" in why  # the time claims were still checked and verified


def test_distinct_count_matching_the_episode_is_supported_even_with_few_citations():
    chk = _pure(_ZONE)
    s, why = chk("7 distinct tracked vehicles appear.", [2689, 2830])
    assert s == SUPPORTED, why
    assert status(chk("6 distinct tracked vehicles appear.", _ZONE_IDS)) == UNSUPPORTED


def test_cited_track_coverage_is_distinct_cited_tracks_over_episode_tracks(ctx):
    _, t1, t2, t3, session, inc = ctx
    rep = _report(session, inc, [("a", t1[:2]), ("b", t2[:1]), ("c", t1[:1])])
    assert cited_track_coverage(session, rep.id) == {
        "cited_tracks": 2,
        "episode_tracks": 3,
        "cited_track_coverage": 0.6667,
        "cited_track_coverage_incl_aggregate_keys": 0.6667,
    }
    rep2 = _report(session, inc, [("a", t1[:1] + t2[:1] + t3[:1])])
    assert cited_track_coverage(session, rep2.id)["cited_track_coverage"] == 1.0


def test_replay_is_read_only_and_reports_old_vs_new(ctx):
    _, t1, _, _, session, inc = ctx
    rep = _report(session, inc, [("3 tracked vehicles were seen.", t1[:1])])
    st = session.scalars(select(ReportStatement).where(ReportStatement.report_id == rep.id)).one()
    st.check_status, st.check_reason = UNSUPPORTED, "old reason"
    session.flush()
    rows = replay_report(session, rep.id)
    assert [(r["stored"], r["new"]) for r in rows] == [(UNSUPPORTED, SUPPORTED)]
    session.refresh(st)
    assert (st.check_status, st.check_reason) == (UNSUPPORTED, "old reason")  # nothing written
    assert session.get(Report, rep.id).status == "draft"
