"""Whole-window (aggregate) claims, tested on REAL data: tests/fixtures/episode11.json is a
snapshot of episode 11 (165 events, per-track class summaries) and of the 15 statements that
Sonnet 5.5 (report 1) and Opus 5.5 (report 2) drafted for it. Ground truth, measured from the
database before these tests were written:

    31 tracks; 21 stable (20 car, 1 truck), 1 class_uncertain, 9 insufficient_observations
    directions: 13 down_right_frame, 12 right_frame, 4 little_movement, 2 unknown
    zone_entry on day_zone_right_lane: 7 events by 7 tracks (21.36 ... 27.12 s)
    13 tracks have an event at video_s 21.04
"""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline.claimagg import episode_facts
from pipeline.claimcheck import SUPPORTED, UNCERTAIN, UNSUPPORTED, check_statement
from pipeline.tracks import TrackClass

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "episode11.json").read_text())
MEMBERS = {
    e["id"]: SimpleNamespace(**{**e, "wall_time": datetime.fromisoformat(e["wall_time"])})
    for e in FIXTURE["events"]
}
TCS = {
    int(t): TrackClass(
        int(t), c["dominant"], c["share"], c["observations"], c["changes"], c["counts"], c["state"]
    )
    for t, c in FIXTURE["track_classes"].items()
}
STATEMENTS = {(s["report_id"], s["position"]): s for s in FIXTURE["statements"]}
FACTS = episode_facts(MEMBERS, TCS)


def chk(text, ids):
    return check_statement(text, ids, MEMBERS, TCS)


def cited(report_id, position):
    return STATEMENTS[(report_id, position)]["event_ids"]


def tracks_where(pred):
    return sorted(t for t in FACTS.tracks if pred(t))


def events_of(tracks):
    return [e.id for e in MEMBERS.values() if e.track_id in set(tracks)]


def test_fixture_matches_the_measured_ground_truth():
    assert len(FACTS.tracks) == 31 and len(FACTS.stable) == 21
    assert Counter(FACTS.dominant[t] for t in FACTS.stable) == {"car": 20, "truck": 1}
    assert Counter(TCS[t].state for t in FACTS.tracks) == {
        "stable": 21,
        "class_uncertain": 1,
        "insufficient_observations": 9,
    }
    assert Counter(FACTS.direction.values()) == {
        "down_right_frame": 13,
        "right_frame": 12,
        "little_movement": 4,
        "unknown": 2,
    }
    zone = [e for e in MEMBERS.values() if e.kind == "zone_entry"]
    assert len(zone) == 7 and len({e.track_id for e in zone}) == 7
    assert {e.rule_name for e in zone} == {"day_zone_right_lane"}
    assert (
        len({e.track_id for e in MEMBERS.values() if abs(e.video_time_seconds - 21.04) < 0.005})
        == 13
    )


# (report, statement) -> (status now, a fragment the reason must contain)
REAL = {
    # report 1 (Sonnet 5.5)
    (1, 1): (UNSUPPORTED, "episode has 31 tracks, statement says 32"),
    (1, 2): (SUPPORTED, "episode has 13 tracks observed at 21.04 s, as stated"),
    (1, 3): (SUPPORTED, "down_right_frame matches the cited events"),
    (1, 4): (SUPPORTED, "right_frame matches the cited events"),
    (1, 5): (SUPPORTED, "down_right_frame matches the cited events"),
    (1, 6): (SUPPORTED, "video_s 21.36 matches a cited event"),
    (1, 7): (SUPPORTED, "video_s 24 matches a cited event"),
    (1, 8): (SUPPORTED, "video_s 27.12 matches a cited event"),
    # report 2 (Opus 5.5)
    (2, 1): (SUPPORTED, "episode has 31 tracks, as stated"),
    (2, 2): (UNSUPPORTED, "episode has 21 stable tracks, statement says 20"),
    (2, 3): (SUPPORTED, "episode has 7 tracks with a zone_entry on day_zone_right_lane, as stated"),
    (2, 4): (SUPPORTED, "episode has 13 tracks moving down_right_frame, as stated"),
    (2, 5): (SUPPORTED, "episode has 12 tracks moving right_frame, as stated"),
    (2, 6): (SUPPORTED, "episode has 4 tracks with little movement, as stated"),
    (2, 7): (SUPPORTED, "named class matches the stable dominant class"),
}


@pytest.mark.parametrize("key", sorted(REAL))
def test_real_statements_from_reports_1_and_2(key):
    expected, fragment = REAL[key]
    s = STATEMENTS[key]
    status, why = chk(s["text"], s["event_ids"])
    assert status == expected, why
    assert fragment in why, why


def test_report_2_statement_2_reports_both_wrong_numbers_and_the_right_one():
    s = STATEMENTS[(2, 2)]
    _, why = chk(s["text"], s["event_ids"])
    assert "episode has 21 stable tracks, statement says 20" in why  # the motivating bug
    assert "episode has 20 stable car tracks, statement says 19" in why
    assert "1 as a truck" in s["text"] and "stable truck tracks" not in why  # 1 truck is correct


def test_correcting_the_numbers_makes_report_2_statement_2_supported():
    s = STATEMENTS[(2, 2)]
    fixed = s["text"].replace("Of the 20", "Of the 21").replace("19 were", "20 were")
    status, why = chk(fixed, s["event_ids"])
    assert status == SUPPORTED, why
    assert "episode has 21 stable tracks, as stated" in why
    assert "episode has 20 stable car tracks, as stated" in why
    assert "episode has 1 stable truck tracks, as stated" in why


@pytest.mark.parametrize(
    ("position", "old", "new", "truth"),
    [
        (1, "31 tracked", "30 tracked", "episode has 31 tracks, statement says 30"),
        (4, "13 tracked", "12 tracked", "episode has 13 tracks moving down_right_frame"),
        (5, "12 tracked", "13 tracked", "episode has 12 tracks moving right_frame"),
        (6, "4 tracked", "5 tracked", "episode has 4 tracks with little movement"),
        (3, "7 tracked", "6 tracked", "episode has 7 tracks with a zone_entry"),
    ],
)
def test_wrong_aggregate_numbers_in_real_statements_are_unsupported(position, old, new, truth):
    s = STATEMENTS[(2, position)]
    assert old in s["text"]
    status, why = chk(s["text"].replace(old, new), s["event_ids"])
    assert status == UNSUPPORTED and truth in why, why


def test_a_true_aggregate_is_supported_whatever_the_citation_covers():
    # 12 tracks move right in the episode; cite the events of only 2 of them
    right = tracks_where(lambda t: FACTS.direction[t] == "right_frame")
    status, why = chk("12 tracked vehicles were moving right in the frame.", events_of(right[:2]))
    assert status == SUPPORTED, why


# --- subset phrasing: judged on the cited tracks, never against the episode total ---------------
@pytest.mark.parametrize(
    ("text", "n_cited", "expected", "fragment"),
    [
        # 5 right-moving tracks cited; the episode has 12, which must NOT matter
        ("At least 5 tracked vehicles were moving right in the frame.", 5, SUPPORTED, "subset"),
        ("At least 3 tracked vehicles were moving right in the frame.", 5, SUPPORTED, "subset"),
        ("Including 4 tracked vehicles that moved right in the frame.", 5, SUPPORTED, "subset"),
        ("Among them, 5 tracked vehicles were moving right in the frame.", 5, SUPPORTED, "subset"),
        # the cited tracks show only 5, so a claim of 6 is not shown (uncertain, not unsupported)
        (
            "At least 6 tracked vehicles were moving right in the frame.",
            5,
            UNCERTAIN,
            "show only 5",
        ),
    ],
)
def test_subset_phrasing_is_judged_on_cited_tracks(text, n_cited, expected, fragment):
    right = tracks_where(lambda t: FACTS.direction[t] == "right_frame")[:n_cited]
    status, why = chk(text, events_of(right))
    assert status == expected, why
    assert fragment in why and "episode total" in why
    assert "statement says" not in why  # no comparison with the 12 in the episode


def test_subset_wrong_direction_on_a_cited_track_is_still_unsupported():
    mixed = (
        tracks_where(lambda t: FACTS.direction[t] == "down_right_frame")[:1]
        + tracks_where(lambda t: FACTS.direction[t] == "right_frame")[:2]
    )
    status, why = chk(
        "At least 3 tracked vehicles were moving right in the frame.", events_of(mixed)
    )
    assert status == UNSUPPORTED and "down_right_frame" in why  # per-track direction check


def test_subset_class_counts_use_stable_cited_tracks():
    cars = tracks_where(lambda t: t in FACTS.stable and FACTS.dominant[t] == "car")
    status, why = chk("Among them, 3 were cars.", events_of(cars[:3]))
    assert status == SUPPORTED, why
    status, why = chk("Among them, 3 were cars.", events_of(cars[:2]))
    assert status == UNCERTAIN and "show only 2" in why


def test_subset_wording_without_a_number_checks_the_cited_tracks_only():
    right = tracks_where(lambda t: FACTS.direction[t] == "right_frame")[:2]
    assert (
        status_of(chk("Some of the vehicles moved right in the frame.", events_of(right)))
        == SUPPORTED
    )
    down = tracks_where(lambda t: FACTS.direction[t] == "down_right_frame")[:1]
    status, _ = chk("Some of the vehicles moved right in the frame.", events_of(down))
    assert status == UNSUPPORTED


def status_of(res):
    return res[0]


# --- ambiguous phrasing: uncertain, with the reason ----------------------------------------------
def test_class_count_is_uncertain_while_tracks_with_an_unreliable_class_exist():
    # 20 stable cars; 10 more tracks have an unreliable class and could also be cars: 20..30
    ids = events_of(sorted(FACTS.tracks))
    status, why = chk("25 of the 31 tracked vehicles were cars.", ids)
    assert status == UNCERTAIN and "class is not reliable" in why
    status, why = chk("25 of the 31 tracked vehicles were consistently classified as cars.", ids)
    assert status == UNSUPPORTED and "episode has 20 stable car tracks, statement says 25" in why
    status, why = chk("15 of the 31 tracked vehicles were cars.", ids)
    assert status == UNSUPPORTED and "episode has 20-30" in why  # below even the certain ones


def test_universe_that_matches_only_the_stable_count_is_ambiguous():
    status, why = chk("Of the 21 tracked vehicles, 20 were consistently classified as cars.", [])
    assert status == UNCERTAIN, why
    assert "21" in why and "31" in why and "qualifier" in why


def test_time_range_that_changes_the_count_gives_an_ambiguous_reading():
    # zone entries: 7 in the episode, 5 up to 25.84 s. The range could restrict or just describe.
    ids = [
        e.id
        for e in MEMBERS.values()
        if e.kind == "zone_entry" and e.video_time_seconds in (21.36, 25.84)
    ]
    base = "{n} tracked vehicles entered zone day_zone_right_lane between 21.36 s and 25.84 s."
    s7, why7 = chk(base.format(n=7), ids)
    assert s7 == UNCERTAIN and "ambiguous reading" in why7
    assert "whole episode: episode has 7 tracks" in why7 and "within 21.36-25.84 s" in why7
    s5, why5 = chk(base.format(n=5), ids)
    assert s5 == UNCERTAIN and "ambiguous reading" in why5
    assert status_of(chk(base.format(n=6), ids)) == UNSUPPORTED  # matches neither reading


def test_whole_window_wording_ignores_the_time_range():
    status, why = chk(
        "31 tracked vehicles appeared in this window, between 21.04 s and 27.36 s of video.",
        [2675, 2832],  # events at 21.04 s and 27.36 s only: 2 of the 31 tracks
    )
    assert status == SUPPORTED, why


def test_approximate_quantities_are_not_compared_for_equality():
    right = tracks_where(lambda t: FACTS.direction[t] == "right_frame")
    status, why = chk("About 12 tracked vehicles were moving right in the frame.", events_of(right))
    assert status == UNCERTAIN and "approximate or bounded" in why
    status, why = chk(
        "More than 10 tracked vehicles were moving right in the frame.", events_of(right)
    )
    assert status == UNCERTAIN and "approximate or bounded" in why


def test_a_count_with_a_condition_the_checker_cannot_evaluate_is_uncertain():
    status, why = chk("5 tracked vehicles braked sharply.", events_of(sorted(FACTS.tracks)[:5]))
    assert status == UNCERTAIN and "cannot be evaluated against the whole episode" in why


def test_count_tied_to_a_point_in_time_plus_another_condition_is_uncertain():
    right = tracks_where(lambda t: FACTS.direction[t] == "right_frame")
    status, why = chk(
        "12 tracked vehicles were moving right in the frame at video_s 21.04.", events_of(right)
    )
    assert status == UNCERTAIN and "point in time" in why


def test_track_ids_and_times_are_not_read_as_counts():
    s = STATEMENTS[(1, 3)]  # "Tracked vehicle 259 ... was seen from video_s 21.04 to 22.88."
    status, why = chk(s["text"] + " Vehicle 259 was a car.", s["event_ids"])
    assert "statement says 259" not in why
    status, why = chk("In 27 seconds of video, cars were tracked.", [2675])
    assert "statement says 27" not in why


# --- regressions found while trying odd phrasings on the real episode -----------------------------
def _zone_tracks():
    return sorted({e.track_id for e in MEMBERS.values() if e.kind == "zone_entry"})


def test_partitive_phrases_are_subset_claims_of_the_clause_before():
    zone = _zone_tracks()
    cars = [t for t in zone if t in FACTS.stable and FACTS.dominant[t] == "car"]
    assert cars, "fixture changed: the zone-entry tracks include no stable car"
    ids = events_of(zone)
    ok = f"7 tracked vehicles entered zone day_zone_right_lane; {len(cars)} of them were cars."
    status, why = chk(ok, ids)
    assert status == SUPPORTED, why
    # the 7 is still an aggregate (and true); the part is a subset claim, so the 20 stable cars of
    # the whole episode are NOT compared with it
    assert "episode has 7 tracks with a zone_entry" in why and "episode total" in why
    too_many = (
        f"7 tracked vehicles entered zone day_zone_right_lane; {len(cars) + 1} of them were cars."
    )
    status, why = chk(too_many, ids)
    assert status == UNCERTAIN and f"show only {len(cars)}" in why


def test_class_count_after_a_conditioned_count_is_ambiguous_not_compared_with_the_episode():
    zone = _zone_tracks()
    status, why = chk(
        "7 tracked vehicles entered zone day_zone_right_lane and 3 were cars.", events_of(zone)
    )
    assert status == UNCERTAIN, why
    assert "may be a part of that group" in why
    assert "episode has 20" not in why  # not misread as an episode-wide car count


def test_two_counts_joined_by_and_are_read_as_two_claims_and_time_ranges_survive():
    ids = events_of(sorted(FACTS.tracks))
    text = (
        "13 tracked vehicles were moving down and to the right in the frame and "
        "12 tracked vehicles were moving right in the frame."
    )
    status, why = chk(text, ids)
    # both counts are true for the episode and verified separately (one "count" finding each);
    # the statement cites every track, including tracks that show neither claimed direction, and
    # the cited-track check cannot tell which clause they were cited for: uncertain, no count
    # is misjudged
    assert status == UNCERTAIN, why
    assert "in separate clauses" in why and "(verified: count, count)" in why
    assert "statement says" not in why
    # a range "between 21.36 s and 27.12 s" must not be cut at its "and"
    s = STATEMENTS[(2, 3)]
    status, why = chk(s["text"], s["event_ids"])
    assert status == SUPPORTED and "(and within the stated time range)" in why
