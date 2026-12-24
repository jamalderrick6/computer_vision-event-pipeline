# ruff: noqa: E501
"""Label sheet: a CSV for hand labelling plus a per-episode fact sheet, readable without a database."""

import csv
import json

from pipeline import claimcheck, config, db, export
from pipeline.claimcheck import check_report
from pipeline.llm import FakeLLM
from pipeline.models import Report
from pipeline.writer import build_writer_input, draft_report
from tests.test_writer import episode as episode  # noqa: F401  (fixture)


def _v3(session, inc, statements):
    return draft_report(
        session, FakeLLM([json.dumps(statements)]), inc.id, prompt_version="writer-v3"
    )


def _v2(session, inc, text="a"):
    ids = [e["id"] for e in build_writer_input(session, inc.id, "writer-v2")["events"]][:2]
    return draft_report(
        session,
        FakeLLM([json.dumps([{"text": text, "event_ids": ids}])]),
        inc.id,
        prompt_version="writer-v2",
    )


def test_label_rows_have_everything_needed_and_empty_label_columns(session, episode):
    inc, _ = episode
    ev = build_writer_input(session, inc.id, "writer-v3")["events"]
    rep = _v3(
        session,
        inc,
        [
            {
                "text": "3 tracked vehicles were recorded in this episode.",
                "event_ids": [],
                "aggregate_keys": ["agg:distinct_tracks"],
            },
            {
                "text": "1 tracked vehicle was moving down the frame.",
                "event_ids": [ev[0]["id"]],
                "aggregate_keys": ["agg:direction:down_frame"],
            },
        ],
    )
    check_report(session, rep.id)
    rows = export.label_rows(session, inc.id)
    assert [r["position"] for r in rows] == [1, 2]
    r = rows[1]
    assert (
        r["report_id"] == rep.id and r["model"] == "fake-llm" and r["prompt_version"] == "writer-v3"
    )
    assert r["episode_id"] == inc.id and r["camera_id"] == "c"
    assert r["statement_text"].startswith("1 tracked vehicle")
    assert (
        r["cited_event_ids"] == str(ev[0]["id"])
        and r["aggregate_keys"] == "agg:direction:down_frame"
    )
    assert r["cited_events"].startswith(f"{ev[0]['id']}:{ev[0]['kind']}@{ev[0]['video_s']:.2f}s")
    assert r["checker_status"] in ("supported", "unsupported", "uncertain") and r["checker_reason"]
    assert r["human_label"] == "" and r["notes"] == ""
    assert list(r) == export.LABEL_COLUMNS


def test_sheet_files_csv_round_trips_and_fact_sheet_lists_aggregates_and_tracks(
    session, episode, tmp_path
):
    inc, _ = episode
    _v3(
        session,
        inc,
        [
            {
                "text": 'a "quoted", comma; statement',
                "event_ids": [],
                "aggregate_keys": ["agg:distinct_tracks"],
            }
        ],
    )
    paths = export.write_label_sheet(session, tmp_path, [inc.id])
    assert [p.suffix for p in paths] == [".csv", ".md"]
    assert (
        paths[0].name.startswith("label_sheet_") and paths[1].name == f"episode_{inc.id}_facts.md"
    )
    with paths[0].open(newline="", encoding="utf-8") as fh:
        got = list(csv.DictReader(fh))
    assert (
        got[0]["statement_text"] == 'a "quoted", comma; statement' and got[0]["human_label"] == ""
    )
    md = paths[1].read_text()
    assert "contain no real incidents" in md and "`true`" in md and "`unclear`" in md
    assert "| `agg:distinct_tracks` | distinct tracked vehicles in the episode | 3 | 1 2 3 |" in md
    assert "| `agg:stable_class:car` |" in md and "| `agg:direction:down_frame` |" in md
    # track table: one row per track with class state, direction and rule events
    assert "| 1 | stable | car | down_frame |" in md and "line_crossing gate @" in md
    assert "| 2 | class_uncertain |" in md and "| 3 | insufficient_observations |" in md


def test_filters_by_episode_and_prompt_version_and_failed_reports_are_skipped(session, episode):
    inc, _ = episode
    _v2(session, inc)
    v3 = _v3(
        session, inc, [{"text": "b", "event_ids": [], "aggregate_keys": ["agg:distinct_tracks"]}]
    )
    bad = draft_report(session, FakeLLM(["no"]), inc.id, max_retries=0)
    assert bad.status == "failed"
    assert len(export.label_rows(session)) == 2
    assert [r["report_id"] for r in export.label_rows(session, prompt_version="writer-v3")] == [
        v3.id
    ]
    assert export.label_rows(session, [inc.id + 5]) == []
    assert [x["report_id"] for x in export.summary_rows(session, [inc.id], "writer-v3")] == [v3.id]
    assert len(export.summary_rows(session, inc.id)) == 3  # a single id still works


def test_cli_label_sheet_and_table_with_two_episode_ids(session, episode, monkeypatch, capsys):
    inc, _ = episode
    _v3(session, inc, [{"text": "c", "event_ids": [], "aggregate_keys": ["agg:distinct_tracks"]}])
    monkeypatch.setattr(db, "make_engine", lambda *a, **k: session.get_bind())
    assert (
        export.main(
            [
                "--label-sheet",
                "--incident-id",
                str(inc.id),
                "--incident-id",
                "99",
                "--prompt-version",
                "writer-v3",
            ]
        )
        == 0
    )
    assert "label_sheet_" in capsys.readouterr().out
    assert (
        export.main(
            [
                "--incident-id",
                str(inc.id),
                "--incident-id",
                "99",
                "--prompt-version",
                "writer-v3",
                "--table",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert f"episode {inc.id}" in out and "episode 99" in out and "writer-v3" in out


def test_claimcheck_run_can_be_limited_to_one_prompt_version(session, episode, monkeypatch, capsys):
    inc, _ = episode
    old = _v2(session, inc)
    new = _v3(
        session,
        inc,
        [
            {
                "text": "3 tracked vehicles were recorded in this episode.",
                "event_ids": [],
                "aggregate_keys": ["agg:distinct_tracks"],
            }
        ],
    )
    monkeypatch.setattr(db, "make_engine", lambda *a, **k: session.get_bind())
    assert (
        claimcheck.main(["run", "--incident-id", str(inc.id), "--prompt-version", "writer-v3"]) == 0
    )
    assert f"checking reports [{new.id}]" in capsys.readouterr().out
    session.expire_all()
    assert (
        session.get(Report, old.id).status == "draft"
        and session.get(Report, new.id).status == "checked"
    )
    assert not config.EXPORT_DIR.endswith("data/exports")  # tests export to a temp dir
