from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import select

from pipeline.incidents import Trigger, assemble, build_incidents, extract_clip, preview
from pipeline.models import Camera, Event, Incident, IncidentEvent, Report
from pipeline.rules import CameraRules, Rule, load_rules
from pipeline.tracks import summarize_track_classes

W0 = datetime(2026, 12, 19, 9, 0, 0, tzinfo=UTC)
V = "data/videos/x.mp4"


def trig(t, rule="gate", kind="line_crossing", video=V, eid=None):
    return Trigger(eid, video, t, W0 + timedelta(seconds=t), rule, kind)


def test_single_trigger_window_3s_each_side():
    (s,) = assemble([trig(10.0)], 3, 3, 12)
    assert (s.start_s, s.end_s) == (7.0, 13.0)
    assert s.wall_start == W0 + timedelta(seconds=7) and s.wall_end == W0 + timedelta(seconds=13)


def test_clamped_at_start_and_video_end():
    (s,) = assemble([trig(1.0)], 3, 3, 12, durations={V: 5.0})
    assert (s.start_s, s.end_s) == (0.0, 4.0)
    (s,) = assemble([trig(4.0)], 3, 3, 12, durations={V: 5.0})
    assert s.end_s == 5.0


def test_overlapping_windows_merge_and_far_ones_do_not():
    specs = assemble([trig(10), trig(14), trig(40)], 3, 3, 12)
    assert [(s.start_s, s.end_s) for s in specs] == [(7, 17), (37, 43)]
    assert specs[0].rule_names == ["gate", "gate"]


def test_touching_windows_merge():
    (s,) = assemble([trig(10), trig(16)], 3, 3, 12)  # 7-13 and 13-19 touch at 13
    assert (s.start_s, s.end_s) == (7, 19)


def test_max_incident_length_splits_busy_traffic():
    specs = assemble([trig(t) for t in range(10, 40, 2)], 3, 3, 12)  # a trigger every 2 s
    assert len(specs) > 1
    assert all(s.end_s - s.start_s <= 12 + 1e-9 for s in specs)
    assert specs[0].end_s > specs[1].start_s  # overlap keeps the 'before' context


def test_mixed_type_and_names():
    (s,) = assemble([trig(10), trig(11, "yard", "zone_entry")], 3, 3, 12)
    assert s.trigger_type == "mixed" and s.trigger_name == "gate,yard"


def test_different_videos_never_merge():
    assert len(assemble([trig(10), trig(10, video="y.mp4")], 3, 3, 12)) == 2


def test_no_triggers_no_incidents():
    assert assemble([], 3, 3, 12) == []


def test_class_group_expansion_and_validation(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text(
        """
class_groups: {heavy: [truck, bus]}
cameras:
  c:
    incident: {before_s: 3, after_s: 3}
    rules:
      - {name: a, type: line_crossing, points: [[0,0],[10,0]], classes: [vehicle]}
      - {name: b, type: zone_entry, polygon: [[0,0],[5,0],[5,5]], classes: [heavy, person]}
"""
    )
    cr = load_rules(str(p))["c"]
    assert cr.before_s == cr.after_s == 3 and cr.max_incident_s == 12
    assert cr.rules[0].classes == ("car", "truck", "bus", "motorcycle")
    assert cr.rules[1].classes == ("truck", "bus", "person")
    p.write_text(p.read_text().replace("{before_s: 3, after_s: 3}", "{max_incident_s: 2}"))
    with pytest.raises(ValueError):
        load_rules(str(p))


def _ev(session, kind, t, tid, cls, rule=None, path=V, cam="c"):
    e = Event(
        camera_id=cam,
        kind=kind,
        rule_name=rule,
        video_time_seconds=t,
        wall_time=W0 + timedelta(seconds=t),
        track_id=tid,
        cls=cls,
        confidence=0.9,
        bbox=[0, 0, 1, 1],
        clip_ref={"path": path, "start_s": int(t), "end_s": int(t) + 1},
    )
    session.add(e)
    session.flush()
    return e


RULES = CameraRules(rules=(Rule("gate", "line_crossing", ("car",), ((0, 0), (1, 0))),))


def test_build_incidents_membership_and_replace(session):
    session.add(Camera(id="c"))
    inside = _ev(session, "track_seen", 9, 1, "car")
    _ev(session, "line_crossing", 10, 1, "car", rule="gate")
    out_of_window = _ev(session, "track_seen", 30, 2, "car")
    other_video = _ev(session, "track_seen", 10, 3, "car", path="other.mp4")
    (inc,) = build_incidents(session, "c", RULES, make_clips=False)
    members = {m.event_id for m in session.scalars(select(IncidentEvent))}
    assert inside.id in members and len(members) == 2  # track_seen + the crossing itself
    assert out_of_window.id not in members and other_video.id not in members
    assert (inc.window_start_s, inc.window_end_s) == (7, 13) and inc.trigger_name == "gate"
    with pytest.raises(RuntimeError):
        build_incidents(session, "c", RULES, make_clips=False)
    build_incidents(session, "c", RULES, make_clips=False, replace=True)
    assert len(session.scalars(select(Incident)).all()) == 1
    session.add(Report(incident_id=session.scalars(select(Incident)).one().id))
    session.flush()
    with pytest.raises(RuntimeError):
        build_incidents(session, "c", RULES, make_clips=False, replace=True)


def test_preview_counts_per_rule(session):
    session.add(Camera(id="c"))
    for t in (10, 11, 40):
        _ev(session, "line_crossing", t, int(t), "car", rule="gate")
        _ev(session, "track_seen", t, int(t), "truck")  # one observation each -> insufficient
    rules = CameraRules(
        rules=(RULES.rules[0], Rule("z", "zone_entry", (), ((0, 0), (1, 0), (1, 1))))
    )
    res = preview(session, "c", rules)
    assert res["rules"]["gate"] == {
        "type": "line_crossing",
        "comparison_only": False,
        "trigger_events": 3,
        "tracks": 3,
        "incidents_alone": 2,
        "dominant_class_of_tracks": {"truck": 3},
        "class_states_of_tracks": {"insufficient_observations": 3},
    }
    assert res["rules"]["z"]["incidents_alone"] == 0 and res["combined_incidents"] == 2


def test_extract_clip_with_real_ffmpeg(tiny_video, tmp_path):
    out = tmp_path / "c.mp4"
    extract_clip(tiny_video, 0.5, 1.5, str(out))
    assert out.stat().st_size > 0


def test_dominant_class_and_uncertainty():
    def ev(t, cls, tid=1, kind="track_seen"):
        return NS(kind=kind, track_id=tid, cls=cls, video_time_seconds=t)

    evs = [ev(i, c) for i, c in enumerate(["car", "car", "truck", "car"])]
    evs += [ev(i, c, 2) for i, c in enumerate(["car", "truck", "car", "truck"])]  # flicker
    evs += [ev(0, "bus", 3, "first_seen")]  # ignored: only track_seen counts
    tc = summarize_track_classes(evs)
    assert tc[1].dominant == "car" and tc[1].share == 0.75 and tc[1].state == "stable"
    assert tc[2].dominant == "car" and tc[2].share == 0.5  # tie -> first seen
    assert tc[2].state == "class_uncertain" and tc[2].changes == 3 and 3 not in tc


def test_three_class_states():
    def seq(tid, classes):
        return [
            NS(kind="track_seen", track_id=tid, cls=c, video_time_seconds=i)
            for i, c in enumerate(classes)
        ]

    evs = seq(1, ["car", "car", "car"])  # 3 obs, share 1.0
    evs += seq(2, ["car", "truck", "car"])  # 3 obs, share 0.67 < 0.75
    evs += seq(3, ["car", "truck"])  # 2 obs: share 0.5 but too few to judge
    evs += seq(4, ["car"])  # 1 obs
    evs += seq(5, ["car", "car", "car", "truck"])  # share exactly 0.75 -> stable
    tc = summarize_track_classes(evs)
    assert {i: tc[i].state for i in tc} == {
        1: "stable",
        2: "class_uncertain",
        3: "insufficient_observations",
        4: "insufficient_observations",
        5: "stable",
    }


def test_comparison_only_rules_build_no_incidents(session):
    session.add(Camera(id="c"))
    _ev(session, "line_crossing", 10, 1, "car", rule="gate")
    _ev(session, "line_crossing", 40, 2, "car", rule="cmp")
    rules = CameraRules(
        rules=(
            Rule("gate", "line_crossing", (), ((0, 0), (1, 0))),
            Rule("cmp", "line_crossing", (), ((0, 0), (1, 0)), comparison_only=True),
        )
    )
    res = preview(session, "c", rules)
    assert res["rules"]["cmp"]["incidents_alone"] == 1 and res["rules"]["cmp"]["comparison_only"]
    assert res["combined_incidents"] == 1 and res["combined_incl_comparison"] == 2
    assert len(build_incidents(session, "c", rules, make_clips=False)) == 1
    # the comparison rule's event is stored but is not a member of any episode
    member_rules = {
        e.rule_name
        for e in session.scalars(
            select(Event).join(IncidentEvent, IncidentEvent.event_id == Event.id)
        )
    }
    assert member_rules == {"gate"}
