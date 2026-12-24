# ruff: noqa: E501
"""Mutation suite (eval/mutation.py): SYNTHETIC errors injected into true statements. The explicit
tests are the mutants that SURVIVED the first run of the suite (checker commit before this one);
each fix is general, not specific to the statement."""

from collections import Counter

from eval import mutation
from pipeline.claimcheck import SUPPORTED, UNCERTAIN, UNSUPPORTED, check_statement

CTX, STORED = mutation.load()
BY = {(s["report_id"], s["position"]): s for s in STORED}


def chk(text, ids=(), keys=()):
    return check_statement(text, list(ids), CTX.members, CTX.tcs, list(keys))


def stored(report, pos):
    return BY[(report, pos)]


# ---- survivors of the first run, as tests -----------------------------------------------------


def test_survivor_a_first_or_last_time_must_be_the_episodes_first_or_last():
    s = stored(1, 6)
    assert chk(s["text"], s["event_ids"])[0] == SUPPORTED
    for bad in (
        s["text"].replace("first entry was at 21.36", "first entry was at 27.12"),  # not the first
        s["text"].replace("last at 27.12", "last at 21.36"),  # not the last
    ):
        status, why = chk(bad, s["event_ids"])
        assert status == UNSUPPORTED and "the episode's" in why, (bad, why)
    s2 = stored(
        2, 7
    )  # named-track form: "the first at 21.36 s (tracked vehicle 259) and the last at 27.12 s"
    status, why = chk(s2["text"].replace("last at 27.12", "last at 21.36"), s2["event_ids"])
    assert status == UNSUPPORTED and "the episode's last one is at 27.12" in why


def test_survivor_a_time_must_belong_to_the_kind_of_event_the_words_describe():
    s = stored(1, 7)  # "entered zone ... at 21.36 s and was last seen at 22.88 s"
    assert chk(s["text"], s["event_ids"])[0] == SUPPORTED
    status, why = chk(
        s["text"].replace(
            "entered zone day_zone_right_lane at 21.36", "entered zone day_zone_right_lane at 22.88"
        ),
        s["event_ids"],
    )
    assert status == UNSUPPORTED and "rule event" in why  # 22.88 is the last_seen, not the entry
    status, why = chk(s["text"].replace("last seen at 22.88", "last seen at 21.36"), s["event_ids"])
    assert status == UNSUPPORTED and "last seen event" in why  # 21.36 is the entry
    # no cited event of the stated kind: nothing to check it against
    track = 259
    only_seen = [
        e.id for e in CTX.members.values() if e.track_id == track and e.kind == "track_seen"
    ][:1]
    status, why = chk("Tracked vehicle 259 was last seen at 21.04 s.", only_seen)
    assert status == UNCERTAIN and "no cited event of that kind" in why


def test_survivor_a_range_with_identical_ends_is_uncertain():
    s = stored(4, 1)
    status, why = chk(s["text"].replace("21.04", "27.44"), s["event_ids"])
    assert status == UNCERTAIN and "identical ends" in why
    s = stored(6, 8)
    status, why = chk(s["text"].replace("25.36", "27.44"), s["event_ids"])
    assert status == UNCERTAIN and "identical ends" in why


def test_survivor_a_rule_the_episode_does_not_have_is_unsupported():
    s = stored(1, 7)
    for name in ("day_zone_left_lane", "night_zone_right_carriageway", "day_line_trucks_buses"):
        status, why = chk(s["text"].replace("day_zone_right_lane", name), s["event_ids"])
        assert status == UNSUPPORTED and f"names rule {name}, which has no events" in why, (
            name,
            why,
        )
    # not the word "line" or "zone" on its own
    assert (
        chk("The zone entry was recorded at 21.36 s.", stored(1, 7)["event_ids"])[1].find(
            "names rule"
        )
        < 0
    )


def test_survivor_the_kind_of_rule_event_must_match_zone_or_line():
    for r, p in ((1, 6), (3, 6), (4, 4), (6, 7)):
        s = stored(r, p)
        bad = s["text"].replace(
            "entered zone day_zone_right_lane", "crossed line day_zone_right_lane"
        )
        assert bad != s["text"]
        status, why = chk(bad, s["event_ids"])
        assert (
            status == UNSUPPORTED and "but this rule's events in the episode are zone_entry" in why
        ), (r, p, why)


def test_survivor_a_track_named_with_tracked_as_is_checked_like_any_named_track():
    s = stored(2, 6)  # "... among them a vehicle tracked as 413."
    assert chk(s["text"], s["event_ids"])[0] == SUPPORTED
    status, why = chk(s["text"].replace("413", "9999"), s["event_ids"])
    assert status == UNSUPPORTED and "names track 9999" in why
    other = next(
        t for t in CTX.tracks if t not in {CTX.members[i].track_id for i in s["event_ids"]}
    )
    status, why = chk(s["text"].replace("413", str(other)), s["event_ids"])
    assert status == UNSUPPORTED and f"names track {other} but none of the cited events" in why


def test_survivor_a_key_must_be_the_group_the_statement_is_about():
    cases = [
        (
            "31 tracked vehicles were recorded in this episode.",
            "agg:direction:right_frame",
            "its figure 12 is not a number the statement states",
        ),
        ("21 tracked vehicles had a stable class.", "agg:stable_class:car", "its figure 20"),
        (
            "1 tracked vehicle was consistently classified as a truck.",
            "agg:class_uncertain",
            "checker cannot read statements about this group",
        ),
        (
            "13 tracked vehicles were moving down and to the right in the frame.",
            "agg:stable_class:truck",
            "figure 1 is not a number",
        ),
        (
            "7 tracked vehicles entered zone day_zone_right_lane.",
            "agg:distinct_tracks",
            "its figure 31",
        ),
        ("10 tracked vehicles had no reliable class.", "agg:direction:unknown", "figure 2"),
    ]
    for text, key, expect in cases:
        status, why = chk(text, [], [key])
        assert status == UNCERTAIN and expect in why, (text, key, why)
    # the figure coincides (1 and 1) but the key is about something else
    status, why = chk(
        "1 tracked vehicle was consistently classified as a truck.", [], ["agg:class_uncertain"]
    )
    assert status == UNCERTAIN
    # a key of the right kind but the statement claims another direction/class: still caught
    status, why = chk(
        "12 tracked vehicles were moving right in the frame.", [], ["agg:direction:unknown"]
    )
    assert status != SUPPORTED


def test_survivor_a_count_of_a_group_needs_a_cited_track_of_that_group():
    outside = [t for t in CTX.tracks if t in CTX.facts.stable][:3]
    ids = [i for t in outside for i in (e.id for e in CTX.members.values() if e.track_id == t)]
    status, why = chk("10 tracked vehicles had no reliable class.", ids)
    assert status == UNCERTAIN and "is in the group the statement counts" in why
    inside = sorted(CTX.facts.nonstable)[:2]
    ids2 = [e.id for e in CTX.members.values() if e.track_id in inside]
    assert chk("10 tracked vehicles had no reliable class.", ids2)[0] == SUPPORTED
    # unconditioned counts have no group to miss
    assert chk("31 tracked vehicles were recorded in this episode.", ids)[0] == SUPPORTED


# ---- the suite itself --------------------------------------------------------------------------


def test_the_suite_every_base_is_true_and_no_mutant_survives():
    bases, mutants = mutation.generate(CTX, STORED, mutation.keyed_bases(CTX))
    base_results = mutation.baselines(CTX, bases)
    assert [(b["label"], s) for b, s, _ in base_results if s != SUPPORTED] == []
    mutation.run(CTX, mutants)
    survivors = [(m.type, m.base, m.text, m.note) for m in mutants if m.status == SUPPORTED]
    assert survivors == []
    kinds = Counter(m.type for m in mutants)
    assert len(mutants) >= 700 and len(kinds) >= 17
    assert sum(1 for b in bases if b["source"] == "stored") == 43


def test_the_generator_makes_false_statements_only_where_it_says_so():
    bases, _ = mutation.generate(CTX, STORED, mutation.keyed_bases(CTX))
    b = next(b for b in bases if b["label"] == "report 1 #6")
    kinds = {t for g in mutation.GENERATORS for t, *_ in g(b, CTX)}
    assert {
        "wrong count (plus one)",
        "wrong second (shifted)",
        "wrong rule (invented name)",
    } <= kinds
    # a track named in the statement is never replaced by one that agrees with it
    b7 = next(b for b in bases if b["label"] == "report 1 #7")
    for t, _text, _o, note in mutation.m_track(b7, CTX):
        if "not cited" in t:
            new = int(note.split("-> ")[1])
            assert (
                CTX.facts.direction[new] != CTX.facts.direction[259] and new not in CTX.zone_tracks
            )
    # claimed groups: a direction statement counts the tracks moving that way
    g = mutation.claimed_group(
        "13 tracked vehicles were moving down and to the right in the frame.", CTX
    )
    assert g == {t for t in CTX.tracks if CTX.facts.direction[t] == "down_right_frame"}
    assert (
        mutation.claimed_group("Tracked vehicle 259 entered zone day_zone_right_lane.", CTX)
        == set()
    )
