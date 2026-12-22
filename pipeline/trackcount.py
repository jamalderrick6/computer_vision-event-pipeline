"""Prints the distinct track count of one episode straight from the database, so a count stated in
a drafted report can be compared with the measured one.

    python -m pipeline.trackcount --incident-id 11 [--report-id 1 --report-id 2]

"True" here means: distinct non-null `track_id` over the events that belong to the episode
(`incident_events`), which is also exactly the set of tracks the writer is given. It is counted
three independent ways (SQL, Python, and the writer input) and the three must agree. It counts
tracker ids, not vehicles: ByteTrack can split one vehicle into two ids, or merge two, and that is
not measured here.
"""

from __future__ import annotations

import argparse
from collections import Counter

from sqlalchemy import distinct, func, select

from pipeline.models import Event, Incident, IncidentEvent, Report, ReportStatement
from pipeline.writer import build_writer_input


def episode_track_counts(session, incident_id: int) -> dict:
    inc = session.get(Incident, incident_id)
    if inc is None:
        raise ValueError(f"no episode with id {incident_id}")
    members = session.scalars(
        select(Event)
        .join(IncidentEvent, IncidentEvent.event_id == Event.id)
        .where(IncidentEvent.incident_id == incident_id)
    ).all()
    by_python = {e.track_id for e in members if e.track_id is not None}
    by_sql = session.scalar(
        select(func.count(distinct(Event.track_id)))
        .join(IncidentEvent, IncidentEvent.event_id == Event.id)
        .where(IncidentEvent.incident_id == incident_id, Event.track_id.is_not(None))
    )
    writer_input = build_writer_input(session, incident_id)
    seen = {e.track_id for e in members if e.kind == "track_seen" and e.track_id is not None}
    return {
        "episode_id": incident_id,
        "camera_id": inc.camera_id,
        "window_s": (inc.window_start_s, inc.window_end_s),
        "member_events": len(members),
        "events_by_kind": dict(Counter(e.kind for e in members)),
        "distinct_tracks_any_event": len(by_python),
        "distinct_tracks_sql": by_sql,
        "tracks_in_writer_input": len(writer_input["tracks"]),
        "distinct_tracks_with_track_seen": len(seen),
        "tracks_without_track_seen": sorted(by_python - seen),
        "class_states": dict(Counter(t["class_state"] for t in writer_input["tracks"])),
        "track_ids": sorted(by_python),
    }


def report_coverage(session, report_id: int, members_tracks: dict[int, int]) -> dict:
    """What one stored report cited: distinct tracks over the union of its cited event ids."""
    rep = session.get(Report, report_id)
    if rep is None:
        raise ValueError(f"no report with id {report_id}")
    sts = session.scalars(
        select(ReportStatement)
        .where(ReportStatement.report_id == report_id)
        .order_by(ReportStatement.position)
    ).all()
    cited = {i for s in sts for i in s.event_ids}
    tracks = {members_tracks[i] for i in cited if members_tracks.get(i) is not None}
    return {
        "report_id": report_id,
        "model": rep.model,
        "episode_id": rep.incident_id,
        "statements": len(sts),
        "cited_event_ids": len(cited),
        "distinct_tracks_cited_in_total": len(tracks),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.trackcount")
    ap.add_argument("--incident-id", type=int, required=True, help="the episode (table incidents)")
    ap.add_argument("--report-id", type=int, action="append", default=[])
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory

    with make_session_factory(make_engine())() as s:
        c = episode_track_counts(s, args.incident_id)
        print(
            f"episode {c['episode_id']}  camera={c['camera_id']}  "
            f"window={c['window_s'][0]:.2f}-{c['window_s'][1]:.2f} s  "
            f"member events={c['member_events']}"
        )
        print(f"events by kind: {c['events_by_kind']}")
        print(f"distinct tracks, any member event (Python): {c['distinct_tracks_any_event']}")
        print(f"distinct tracks, any member event (SQL):    {c['distinct_tracks_sql']}")
        print(f"tracks in the writer input:                 {c['tracks_in_writer_input']}")
        print(f"distinct tracks with a track_seen event:    {c['distinct_tracks_with_track_seen']}")
        if c["tracks_without_track_seen"]:
            print(f"  tracks with no track_seen event: {c['tracks_without_track_seen']}")
        print(f"class states: {c['class_states']}")
        agree = (
            c["distinct_tracks_any_event"]
            == c["distinct_tracks_sql"]
            == c["tracks_in_writer_input"]
        )
        print(f"the three counts agree: {agree}")
        print(f"track ids: {c['track_ids']}")
        if args.report_id:
            ev_track = dict(
                s.execute(
                    select(Event.id, Event.track_id)
                    .join(IncidentEvent, IncidentEvent.event_id == Event.id)
                    .where(IncidentEvent.incident_id == args.incident_id)
                ).all()
            )
            for rid in args.report_id:
                r = report_coverage(s, rid, ev_track)
                print(
                    f"report {r['report_id']} ({r['model']}, episode {r['episode_id']}): "
                    f"{r['statements']} statements cite {r['cited_event_ids']} events covering "
                    f"{r['distinct_tracks_cited_in_total']} distinct tracks in total"
                )
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())
