"""A statement that names a track id ("Tracked vehicle 259 ...") is about that track: the id must
be among the cited tracks, and direction, class, time and rule claims are checked against the
named track's own cited events, not pooled with other cited tracks. Real data: episode 11."""

import pytest

from pipeline.claimcheck import SUPPORTED, UNSUPPORTED, _named_track_ids
from tests.test_claimagg import FACTS, MEMBERS, STATEMENTS, chk

ZONE = "day_zone_right_lane"


def track_events(t):
    return sorted((e for e in MEMBERS.values() if e.track_id == t), key=lambda e: e.id)


def ids_of(t, kinds=None):
    return [e.id for e in track_events(t) if kinds is None or e.kind in kinds]


def first_last(t):
    evs = sorted(track_events(t), key=lambda e: (e.video_time_seconds, e.id))
    return [evs[0].id, evs[-1].id]


def test_named_track_ids_are_read_from_the_wording():
    assert _named_track_ids("tracked vehicle 259 moved") == [259]
    assert _named_track_ids("vehicles 259, 316 and 322 moved") == [259, 316, 322]
    assert _named_track_ids("track #7 entered zone") == [7]
    assert _named_track_ids("vehicle 259 at video_s 21.04") == [259]
    assert _named_track_ids("31 tracked vehicles appeared between 21.04 s and 27.36 s") == []
    assert _named_track_ids("a vehicle moved 3.5 s after track 12.5") == []  # 12.5 is not an id


@pytest.mark.parametrize("position", range(3, 9))
def test_real_report_1_statements_naming_a_track_are_still_supported(position):
    s = STATEMENTS[(1, position)]
    status, why = chk(s["text"], s["event_ids"])
    assert status == SUPPORTED, why
    assert "is among the cited tracks" in why


def test_unknown_track_id_citing_another_vehicles_events_is_unsupported():
    s = STATEMENTS[(1, 3)]  # "Tracked vehicle 259 ...", cites two events of track 259
    wrong = s["text"].replace("259", "999")
    status, why = chk(wrong, s["event_ids"])
    assert status == UNSUPPORTED
    assert "names track 999, which has no events in this episode" in why


def test_real_track_that_is_not_among_the_cited_tracks_is_unsupported():
    s = STATEMENTS[(1, 3)]
    other = s["text"].replace("259", "316")  # 316 exists in the episode, but is not cited here
    status, why = chk(other, s["event_ids"])
    assert status == UNSUPPORTED
    assert "names track 316 but none of the cited events belong to it (cited tracks: 259)" in why


def test_time_is_checked_against_the_named_tracks_own_events_not_pooled():
    # 259 entered the zone at 21.36 s, 316 at 24.0 s. Both are cited; the statement names 316.
    cited = ids_of(259, {"zone_entry"}) + ids_of(316, {"zone_entry"})
    pooled = f"Vehicles entered zone {ZONE} at video_s 21.36."
    status, why = chk(pooled, cited)
    assert status == SUPPORTED, why  # nobody is named: any cited event may match
    named = f"Tracked vehicle 316 entered zone {ZONE} at video_s 21.36."
    status, why = chk(named, cited)
    assert status == UNSUPPORTED, why  # 316's own cited event is at 24.0 s
    assert "video time 21.36 s is not within" in why and "cited times 24.00-24.00" in why
    assert chk(f"Tracked vehicle 316 entered zone {ZONE} at video_s 24.0.", cited)[0] == SUPPORTED


def test_rule_must_be_on_a_cited_event_of_the_named_track():
    # cites 259's zone entry and only a track_seen event of 316
    cited = ids_of(259, {"zone_entry"}) + ids_of(316, {"track_seen"})[:1]
    status, why = chk(f"Tracked vehicle 316 entered zone {ZONE}.", cited)
    assert status == UNSUPPORTED
    assert f"mentions rule {ZONE} but no cited event of the named track belongs to it" in why
    assert chk(f"Tracked vehicle 259 entered zone {ZONE}.", cited)[0] == SUPPORTED


def test_direction_is_checked_per_named_track_not_pooled_with_other_cited_tracks():
    down_right = next(t for t in sorted(FACTS.tracks) if FACTS.direction[t] == "down_right_frame")
    right = next(t for t in sorted(FACTS.tracks) if FACTS.direction[t] == "right_frame")
    cited = first_last(down_right) + first_last(right)
    text = f"Tracked vehicle {down_right} moved down and to the right in the frame."
    # naming the down-right track: the right-moving track that is also cited is irrelevant
    status, why = chk(text, cited)
    assert status == SUPPORTED, why
    # without a name, every cited track must fit, so the pooled check flags the right-mover
    status, why = chk("A vehicle moved down and to the right in the frame.", cited)
    assert status == UNSUPPORTED and f"track {right} shows right_frame" in why
    # and the named track's own direction is what is judged
    status, why = chk(f"Tracked vehicle {right} moved down and to the right in the frame.", cited)
    assert status == UNSUPPORTED and f"track {right} shows right_frame" in why


def test_class_is_checked_per_named_track_not_pooled_with_other_cited_tracks():
    truck = next(t for t in FACTS.stable if FACTS.dominant[t] == "truck")
    car = next(t for t in sorted(FACTS.stable) if FACTS.dominant[t] == "car")
    cited = ids_of(truck)[:2] + ids_of(car)[:2]
    status, why = chk(f"Tracked vehicle {truck} was a truck.", cited)
    assert status == SUPPORTED, why
    status, why = chk("A truck was tracked.", cited)  # unnamed: the cited car contradicts it
    assert status == UNSUPPORTED and f"track {car} is stable car" in why
    status, why = chk(f"Tracked vehicle {car} was a truck.", cited)
    assert status == UNSUPPORTED and f"track {car} is stable car" in why


def test_several_named_tracks_must_all_be_cited_and_each_is_checked():
    both = ids_of(259, {"zone_entry"}) + ids_of(316, {"zone_entry"})
    assert chk(f"Tracked vehicles 259 and 316 entered zone {ZONE}.", both)[0] == SUPPORTED
    status, why = chk(f"Tracked vehicles 259 and 316 entered zone {ZONE}.", both[:1])
    assert status == UNSUPPORTED and "names track 316 but none of the cited events" in why
    right = [t for t in sorted(FACTS.tracks) if FACTS.direction[t] == "right_frame"][:1]
    down_right = [t for t in sorted(FACTS.tracks) if FACTS.direction[t] == "down_right_frame"][:1]
    named = right + down_right
    cited = first_last(named[0]) + first_last(named[1])
    text = f"Tracked vehicles {named[0]} and {named[1]} moved right in the frame."
    status, why = chk(text, cited)
    assert status == UNSUPPORTED and f"track {named[1]} shows down_right_frame" in why
