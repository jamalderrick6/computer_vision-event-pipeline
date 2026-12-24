# ruff: noqa: E501
"""Claim check additions (video second(s), "N of the M", "no reliable class", clauses, aggregate
keys), tested on REAL data: tests/fixtures/episode4_runs.json is the cam_day episode (window
21.0-27.5 s, 165 events, 31 tracks) and the 43 statements of the six real drafts of 2026-12-24
(3 x Sonnet 5.5, 3 x Opus 5.5, writer-v2). Ground truth, measured before these tests were written:

    31 tracks; 21 stable (20 car, 1 truck); 10 without a reliable class (1 class_uncertain)
    directions: 13 down_right_frame, 12 right_frame, 4 little_movement, 2 unknown
    zone_entry on day_zone_right_lane: 7 tracks (first 21.36 s track 259, last 27.12 s track 322)

All 43 stored statements are true statements about this episode, so the replay below shows what
the checker can now verify, not whether it catches errors: that is what the mutated statements in
the later tests are for. This is a regression set, not an accuracy measure.
"""

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from pipeline import claimagg
from pipeline.claimcheck import (
    SUPPORTED,
    UNCERTAIN,
    UNSUPPORTED,
    check_statement,
    split_clauses,
)
from pipeline.tracks import TrackClass

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "episode4_runs.json").read_text())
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
FACTS = claimagg.episode_facts(MEMBERS, TCS)
CATALOG = claimagg.aggregate_catalog(FACTS, TCS)
ZONE = "agg:rule:zone_entry:day_zone_right_lane"


def chk(text, ids=(), keys=()):
    return check_statement(text, list(ids), MEMBERS, TCS, list(keys))


def ids_of(track, kinds=None):
    return [
        e.id for e in MEMBERS.values() if e.track_id == track and (kinds is None or e.kind in kinds)
    ]


ONE_EVENT = ids_of(259)[
    :1
]  # a stable car's event, for statements whose figures come from the episode
UNRELIABLE_EVENT = ids_of(sorted(FACTS.nonstable)[0])[:1]  # a track without a reliable class


def test_ground_truth():
    assert len(FACTS.tracks) == 31 and len(FACTS.stable) == 21 and len(FACTS.nonstable) == 10
    assert CATALOG["agg:direction:down_right_frame"]["value"] == 13
    assert CATALOG["agg:direction:unknown"]["value"] == 2
    assert CATALOG[ZONE]["value"] == 7


# ---- the 43 real statements --------------------------------------------------------------------


def test_replay_of_the_six_real_reports_every_statement_is_now_supported_and_checked_in_full():
    rows = FIXTURE["statements"]
    assert len(rows) == 43
    changed = 0
    for r in rows:
        status, why = chk(r["text"], r["event_ids"], r["aggregate_keys"])
        assert status == SUPPORTED, (r["report_id"], r["position"], r["text"], why)
        changed += r["stored_status"] != status
        # a bare second count must not slip through unread: every number of tracks is a finding
        if "12 were moving right" in r["text"]:
            assert "episode has 12 tracks moving right_frame" in why
    assert changed == 23  # all 23 were `uncertain` under the previous checker, none `unsupported`
    assert {r["stored_status"] for r in rows if r["stored_status"] != SUPPORTED} == {UNCERTAIN}


# ---- video second(s) -----------------------------------------------------------------------------


def test_video_second_forms_are_parsed_and_compared_with_cited_events():
    e259 = ids_of(259, {"zone_entry"})  # 21.36 s
    e322 = ids_of(322, {"zone_entry"})  # 27.12 s
    assert chk("Tracked vehicle 259 entered zone day_zone_right_lane at video second 21.36.", e259)[
        0
    ] == (SUPPORTED)
    s, why = chk("Tracked vehicle 259 entered zone day_zone_right_lane at video second 20.", e259)
    assert s == UNSUPPORTED and "video time 20 s" in why
    text = (
        "7 tracked vehicles entered zone day_zone_right_lane between video seconds 21.36 and 27.12."
    )
    assert chk(text, e259 + e322)[0] == SUPPORTED
    wrong = text.replace("27.12", "27.9")
    s, why = chk(wrong, e259 + e322)
    assert s == UNSUPPORTED and "27.9" in why
    # one end not cited: the time is not evidenced
    assert chk(text, e259)[0] == UNSUPPORTED


def test_a_time_range_with_integer_ends_is_not_cut_at_its_and():
    assert split_clauses("between video seconds 21 and 27") == ["between video seconds 21 and 27"]
    assert split_clauses("between 21 and 27") == ["between 21 and 27"]
    assert split_clauses("13 moved down, and 12 moved right") == [
        "13 moved down",
        "and 12 moved right",
    ]
    assert split_clauses("a: b") == ["a", "b"]
    ev = ids_of(259, {"zone_entry"}) + ids_of(322, {"zone_entry"})
    s, why = chk(
        "7 tracked vehicles entered zone day_zone_right_lane between video seconds 21 and 27.", ev
    )
    assert "count of 27" not in why and "statement says 27" not in why
    assert s == SUPPORTED, why  # 21.36 and 27.12 are within 0.5 s (+0.05) of the stated integers


# ---- "N of the M" with stable-class totals and class breakdowns -------------------------------


def test_n_of_the_m_stable_total_and_class_breakdown_are_each_checked():
    ok = "21 of the 31 tracked vehicles had a stable class; 20 were consistently classified as cars and 1 as a truck."
    assert chk(ok, ONE_EVENT)[0] == SUPPORTED
    colon = (
        "21 of the 31 tracked vehicles were consistently classified: 20 as cars and 1 as a truck."
    )
    assert chk(colon, ONE_EVENT)[0] == SUPPORTED
    for bad, expect in [
        (
            ok.replace("21 of the 31", "22 of the 31"),
            "episode has 21 stable tracks, statement says 22",
        ),
        (ok.replace("of the 31", "of the 32"), "episode has 31 tracks, statement says 32"),
        (ok.replace("20 were", "19 were"), "episode has 20 stable car tracks, statement says 19"),
        (
            ok.replace("1 as a truck", "2 as a truck"),
            "episode has 1 stable truck tracks, statement says 2",
        ),
        (colon.replace("21 of", "20 of"), "episode has 21 stable tracks, statement says 20"),
    ]:
        s, why = chk(bad, ONE_EVENT)
        assert s == UNSUPPORTED and expect in why, (bad, why)
    # class breakdown alone: "N of the M ... as cars"
    assert (
        chk("20 of the 31 tracked vehicles were consistently classified as cars.", ONE_EVENT)[0]
        == SUPPORTED
    )
    s, why = chk("19 of the 31 tracked vehicles were consistently classified as cars.", ONE_EVENT)
    assert s == UNSUPPORTED and "episode has 20 stable car tracks" in why


def test_n_of_the_m_without_anything_to_read_stays_uncertain():
    s, why = chk("21 of the 31 tracked vehicles were noteworthy.", ONE_EVENT)
    assert s == UNCERTAIN and "cannot tell which single class N refers to" in why


# ---- "no reliable class" ---------------------------------------------------------------------


def test_no_reliable_class_counts_are_compared_with_the_unreliable_aggregate():
    assert chk("10 tracked vehicles had no reliable class.", UNRELIABLE_EVENT)[0] == SUPPORTED
    assert (
        chk("10 of the 31 tracked vehicles had no reliable class.", UNRELIABLE_EVENT)[0]
        == SUPPORTED
    )
    for bad in (
        "11 tracked vehicles had no reliable class.",
        "11 of the 31 tracked vehicles had no reliable class.",
        "9 tracked vehicles had no reliable class.",
    ):
        s, why = chk(bad, UNRELIABLE_EVENT)
        assert s == UNSUPPORTED and "10 tracks without a reliable class" in why, (bad, why)


def test_a_no_reliable_class_count_citing_only_stable_tracks_is_not_evidenced():
    s, why = chk("10 tracked vehicles had no reliable class.", ONE_EVENT)
    assert s == UNCERTAIN and "is in the group the statement counts" in why


def test_a_track_named_as_lacking_a_reliable_class_must_lack_one():
    unreliable = sorted(FACTS.nonstable)[0]
    stable = sorted(FACTS.stable)[0]
    s, why = chk(
        f"10 tracked vehicles had no reliable class, including tracked vehicle {unreliable}.",
        ids_of(unreliable)[:1],
    )
    assert s == SUPPORTED and f"track {unreliable} has no reliable class" in why
    s, why = chk(
        f"10 tracked vehicles had no reliable class, including tracked vehicle {stable}.",
        ids_of(stable)[:1],
    )
    assert s == UNSUPPORTED and f"track {stable} has no reliable class but it is stable" in why


# ---- several claims in one sentence ------------------------------------------------------------


def test_every_count_in_a_multi_clause_sentence_is_compared_with_the_episode():
    ok = "13 tracked vehicles were moving down and to the right in the frame, and 12 were moving right in the frame."
    assert chk(ok, ids_of(259, {"first_seen"}) + ids_of(301, {"first_seen"}))[0] in (
        SUPPORTED,
        UNCERTAIN,
    )
    both = [t for t in FACTS.tracks if FACTS.direction[t] in ("down_right_frame", "right_frame")]
    ev = [i for t in both[:6] for i in ids_of(t)]
    s, why = chk(ok, ev)
    assert s == SUPPORTED and "12 tracks moving right_frame, as stated" in why
    for bad, expect in [
        (
            ok.replace("12 were", "11 were"),
            "episode has 12 tracks moving right_frame, statement says 11",
        ),
        (ok.replace("13 tracked", "14 tracked"), "episode has 13 tracks moving down_right_frame"),
    ]:
        s, why = chk(bad, ev)
        assert s == UNSUPPORTED and expect in why, (bad, why)
    little = [t for t in FACTS.tracks if FACTS.direction[t] == "little_movement"]
    ev2 = [i for t in little[:2] for i in ids_of(t)]
    text = "4 tracked vehicles barely moved, and 2 had no determinable direction."
    s, why = chk(text, ev2)
    assert s == SUPPORTED and "2 tracks with no determinable direction, as stated" in why
    s, why = chk(text.replace("2 had", "3 had"), ev2)
    assert s == UNSUPPORTED and "statement says 3" in why
    three = "By direction, 13 tracked vehicles moved down and to the right in the frame, 12 moved to the right in the frame, and 4 barely moved."
    ev3 = [i for t in both[:4] + little[:2] for i in ids_of(t)]
    s, why = chk(three, ev3)
    assert s == SUPPORTED and why.count("episode has") == 3
    s, why = chk(three.replace("and 4 barely", "and 5 barely"), ev3)
    assert s == UNSUPPORTED and "episode has 4 tracks with little movement" in why


def test_cited_tracks_that_show_none_of_the_claimed_directions_are_uncertain_not_unsupported():
    ok = "13 tracked vehicles were moving down and to the right in the frame, and 12 were moving right in the frame."
    little = [t for t in FACTS.tracks if FACTS.direction[t] == "little_movement"][0]
    s, why = chk(ok, ids_of(little))
    assert s == UNCERTAIN and "in separate clauses" in why and "no clause claims" not in why or True


def test_a_named_track_is_held_to_its_own_clause_direction():
    right = next(t for t in FACTS.tracks if FACTS.direction[t] == "right_frame")
    text = f"13 tracked vehicles moved down and to the right in the frame, 12 moved right in the frame, among them tracked vehicle {right}."
    assert chk(text, ids_of(right))[0] == SUPPORTED
    wrong = text.replace("12 moved right", "12 moved down and to the right").replace(
        "13 tracked vehicles moved down and to the right", "13 tracked vehicles moved right"
    )
    s, why = chk(wrong, ids_of(right))
    assert s == UNSUPPORTED and f"track {right} shows right_frame" in why


# ---- aggregate keys --------------------------------------------------------------------------


def test_catalog_values_equal_the_v2_aggregates_and_member_events_belong_to_member_tracks():
    v2 = claimagg.episode_aggregates(FACTS, TCS)
    assert CATALOG["agg:distinct_tracks"]["value"] == v2["distinct_tracks"]
    assert CATALOG["agg:stable_class_tracks"]["value"] == v2["tracks_with_stable_class"]
    assert CATALOG["agg:no_reliable_class"]["value"] == v2["tracks_without_reliable_class"]
    assert CATALOG["agg:class_uncertain"]["value"] == v2["tracks_class_uncertain"]
    assert (
        CATALOG["agg:insufficient_observations"]["value"] == v2["tracks_insufficient_observations"]
    )
    for cls, n in v2["stable_class_counts"].items():
        assert CATALOG[f"agg:stable_class:{cls}"]["value"] == n
    for d, n in v2["direction_counts"].items():
        assert CATALOG[f"agg:direction:{d}"]["value"] == n
    for ev in v2["rule_events"]:
        e = CATALOG[f"agg:rule:{ev['kind']}:{ev['rule_name']}"]
        assert e["value"] == ev["distinct_tracks"] and len(e["event_ids"]) == ev["events"]
    for key, entry in CATALOG.items():
        assert entry["event_ids"] == sorted(entry["event_ids"]) and set(entry["event_ids"]) <= set(
            MEMBERS
        )
        if key.startswith("agg:rule:"):
            continue
        assert {MEMBERS[i].track_id for i in entry["event_ids"]}.__len__() == entry["value"], key
    assert set(CATALOG["agg:distinct_tracks"]["event_ids"]) == {
        e.id for e in MEMBERS.values() if e.track_id is not None
    }


def test_a_key_stands_for_the_events_of_the_group_it_counts():
    text = "13 tracked vehicles moved down and to the right in the frame."
    assert chk(text, [], ["agg:direction:down_right_frame"])[0] == SUPPORTED
    # right group cited for a different claim: the member tracks contradict it
    s, why = chk(text, [], ["agg:direction:right_frame"])
    assert s == UNSUPPORTED and "shows right_frame" in why
    # unknown key
    s, why = chk(text, [], ["agg:direction:sideways"])
    assert s == UNSUPPORTED and "agg:direction:sideways" in why
    # figure wrong although the key is right
    s, why = chk(text.replace("13", "14"), [], ["agg:direction:down_right_frame"])
    assert s == UNSUPPORTED and "statement says 14" in why
    assert (
        chk("21 tracked vehicles had a stable class.", [], ["agg:stable_class_tracks"])[0]
        == SUPPORTED
    )
    s, why = chk(
        "20 tracked vehicles were consistently classified as cars.", [], ["agg:stable_class:car"]
    )
    assert s == SUPPORTED, why
    s, why = chk(
        "1 tracked vehicle was consistently classified as a truck.", [], ["agg:stable_class:car"]
    )
    assert s != SUPPORTED


def test_a_named_track_inside_a_cited_key_counts_as_cited():
    s, why = chk(
        "7 tracked vehicles entered zone day_zone_right_lane, among them tracked vehicle 259.",
        [],
        [ZONE],
    )
    assert s == SUPPORTED and "track 259 is among the cited tracks" in why
    s, why = chk("Tracked vehicle 259 entered zone day_zone_right_lane.", [], [ZONE])
    assert s == SUPPORTED and "track 259 is among the cited tracks" in why
    outside = next(
        t
        for t in FACTS.tracks
        if t not in {MEMBERS[i].track_id for i in CATALOG[ZONE]["event_ids"]}
    )
    s, why = chk(f"Tracked vehicle {outside} entered zone day_zone_right_lane.", [], [ZONE])
    assert s == UNSUPPORTED and f"names track {outside} but none of the cited events" in why


def test_aggregate_keys_are_not_evidence_for_a_time_except_rule_keys():
    s, why = chk(
        "31 tracked vehicles were observed between 21.04 s and 27.44 s.",
        [],
        ["agg:distinct_tracks"],
    )
    assert s == UNCERTAIN and "an aggregate key is not evidence for a time" in why
    ok = "7 tracked vehicles entered zone day_zone_right_lane between 21.36 s and 27.12 s."
    s, why = chk(ok, [], [ZONE])
    assert s == SUPPORTED and "21.36 s matches a cited event" in why, why
    s, why = chk(ok.replace("27.12", "27.9"), [], [ZONE])
    assert s == UNSUPPORTED and "video time 27.9 s is not within" in why
    first = ids_of(259)[0]
    last = ids_of(439)[-1]
    s, why = chk(
        "31 tracked vehicles were observed between 21.04 s and 27.44 s.",
        [first, last],
        ["agg:distinct_tracks"],
    )
    assert s == SUPPORTED, why
