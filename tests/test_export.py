import json
from pathlib import Path

from pipeline import claimcheck, config, db, export, writer
from pipeline.claimcheck import check_report
from pipeline.models import Report
from pipeline.writer import build_writer_input, draft_report
from tests.test_pricing_and_usage import UsageLLM
from tests.test_writer import episode as episode  # noqa: F401  (fixture)


def _draft(session, inc, model="claude-sonnet-5-5", tin=12000, tout=800, latency=4.5, texts=None):
    ids = [e["id"] for e in build_writer_input(session, inc.id, "writer-v2")["events"]]
    texts = texts or [
        "3 tracked vehicles appeared in this window.",
        "5 tracked vehicles appeared in this window.",
    ]
    reply = json.dumps([{"text": t, "event_ids": ids[:2]} for t in texts])
    return draft_report(
        session, UsageLLM(model, reply, tin, tout, latency), inc.id, prompt_version="writer-v2"
    )


def test_export_has_everything_read_back_from_the_stored_report(session, episode, tmp_path):
    inc, _ = episode
    rep = _draft(session, inc)
    check_report(session, rep.id)
    out = tmp_path / "out"
    (path,) = export.export_reports(session, out)
    assert path.name.startswith(f"report_{rep.id:04d}_") and path.suffix == ".json"
    rec = json.loads(path.read_text())
    raw = session.get(Report, rep.id).raw_output
    assert rec["report"]["model"] == "claude-sonnet-5-5"
    assert rec["report"]["prompt_version"] == "writer-v2"
    assert rec["report"]["episode_id"] == inc.id and rec["report"]["camera_id"] == "c"
    assert rec["hashes"] == {
        "input_sha256": raw["input_sha256"],
        "data_sha256": raw["data_sha256"],
        "system_prompt_sha256": raw["system_prompt_sha256"],
    }
    u = rec["usage"]
    assert (u["input_tokens"], u["output_tokens"], u["latency_s"]) == (12000, 800, 4.5)
    assert u["cost_usd"] == 0.032  # 12000 x $2/M + 800 x $10/M, from the price table
    assert [a["input_tokens"] for a in rec["attempts"]] == [12000]
    assert all("raw_text" not in a for a in rec["attempts"])
    st = rec["statements"]
    assert [s["position"] for s in st] == [1, 2]
    assert [s["check_status"] for s in st] == ["supported", "unsupported"]  # 3 tracks, not 5
    assert "episode has 3 tracks, statement says 5" in st[1]["check_reason"]
    cc = rec["claim_check"]
    assert (cc["statements"], cc["supported"], cc["unsupported"], cc["uncertain"]) == (2, 1, 1, 0)
    # the first two events of the input are both track 1's (first_seen and track_seen at 8 s)
    assert cc["cited_tracks"] == 1 and cc["episode_tracks"] == 3
    assert cc["cited_track_coverage"] == 0.3333
    index = json.loads((out / "index.json").read_text())
    assert [r["report_id"] for r in index["reports"]] == [rep.id]
    assert index["reports"][0]["file"] == path.name


def test_unchecked_and_failed_reports_are_exported_too(session, episode, tmp_path):
    inc, _ = episode
    ok = _draft(session, inc)  # never checked
    bad = draft_report(
        session, UsageLLM("claude-sonnet-5-5", "no", 10, 5, 1.0), inc.id, max_retries=0
    )
    assert bad.status == "failed"
    paths = export.export_reports(session, tmp_path)
    recs = {json.loads(p.read_text())["report"]["id"]: json.loads(p.read_text()) for p in paths}
    assert recs[ok.id]["claim_check"]["unchecked"] == 2
    assert recs[ok.id]["statements"][0]["check_status"] is None
    assert recs[bad.id]["report"]["status"] == "failed"
    assert recs[bad.id]["statements"] == [] and recs[bad.id]["attempts"][0]["ok"] is False


def test_a_rebuilt_database_does_not_overwrite_an_earlier_export():
    # ids restart at 1 in a rebuilt database; the creation time in the name keeps files apart
    def rec(created):
        return {"report": {"id": 1, "created_at_utc": created}}

    a, b = (
        export._filename(rec("2026-12-24T10:00:00Z")),
        export._filename(rec("2026-12-25T09:30:00Z")),
    )
    assert a != b and a.startswith("report_0001_") and b.startswith("report_0001_")


def test_only_one_episode_can_be_selected(session, episode, tmp_path):
    inc, _ = episode
    r = _draft(session, inc)
    assert len(export.export_reports(session, tmp_path, incident_id=inc.id)) == 1
    assert export.export_reports(session, tmp_path, incident_id=inc.id + 99) == []
    assert [x["report_id"] for x in export.summary_rows(session, inc.id)] == [r.id]


def test_summary_table_shows_every_figure_and_dashes_for_missing(session, episode):
    inc, _ = episode
    a = _draft(session, inc, "claude-sonnet-5-5", 12000, 800, 4.5)
    _draft(session, inc, "claude-opus-5-5", 12000, 1900, 15.5)
    check_report(session, a.id)
    table = export.format_table(export.summary_rows(session, inc.id))
    lines = table.splitlines()
    assert lines[0].split()[:3] == ["report", "ep", "model"] and "coverage" in lines[0]
    ra, rb = lines[2].split(), lines[3].split()
    assert ra[2] == "claude-sonnet-5-5" and ra[3] == "writer-v2"
    assert ra[4:9] == ["2", "1", "1", "0", "0"]  # statements, supp, unsupp, uncert, unchk
    assert ra[10] == "12000/800" and ra[11] == "4.500" and ra[12] == "0.032000"
    assert rb[2] == "claude-opus-5-5" and rb[8] == "2"  # opus report not checked: 2 unchecked
    assert rb[10] == "12000/1900" and rb[12] == "0.086000"  # 12000 x $4/M + 1900 x $20/M


def test_draft_and_claimcheck_runs_export_automatically(session, episode, monkeypatch, capsys):
    inc, _ = episode
    ids = [e["id"] for e in build_writer_input(session, inc.id, "writer-v2")["events"]][:2]
    reply = json.dumps([{"text": "3 tracked vehicles appeared in this window.", "event_ids": ids}])
    monkeypatch.setattr(
        writer, "AnthropicLLM", lambda model=None: UsageLLM(model, reply, 9000, 400, 3.3)
    )
    monkeypatch.setattr(db, "make_engine", lambda *a, **k: session.get_bind())
    out_dir = Path(config.EXPORT_DIR)
    assert not out_dir.exists()
    assert (
        writer.main(["draft", "--incident-id", str(inc.id), "--prompt-version", "writer-v2"]) == 0
    )
    files = sorted(out_dir.glob("report_*.json"))
    assert (
        len(files) == 1
        and json.loads(files[0].read_text())["statements"][0]["check_status"] is None
    )
    assert "exported 1 report(s)" in capsys.readouterr().err
    # claimcheck for the whole episode checks every draft and re-exports with the statuses
    assert claimcheck.main(["run", "--incident-id", str(inc.id)]) == 0
    rec = json.loads(sorted(out_dir.glob("report_*.json"))[0].read_text())
    assert rec["statements"][0]["check_status"] == "supported"
    assert rec["report"]["status"] == "checked"
    assert "checking reports" in capsys.readouterr().out


def test_claimcheck_by_episode_skips_failed_reports(session, episode, monkeypatch, capsys):
    inc, _ = episode
    _draft(session, inc)
    bad = draft_report(
        session, UsageLLM("claude-sonnet-5-5", "no", 1, 1, 1.0), inc.id, max_retries=0
    )
    monkeypatch.setattr(db, "make_engine", lambda *a, **k: session.get_bind())
    assert claimcheck.main(["run", "--incident-id", str(inc.id)]) == 0
    assert session.get(Report, bad.id).status == "failed"
    assert f"checking reports [{bad.id - 1}]" in capsys.readouterr().out


def test_export_failure_only_warns(session, episode, monkeypatch, capsys, tmp_path):
    inc, _ = episode
    _draft(session, inc)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setattr(config, "EXPORT_DIR", str(blocker))
    export.auto_export(session)  # must not raise
    assert "warning: export failed" in capsys.readouterr().err


def test_exports_are_never_written_to_the_real_folder_by_the_tests():
    real = Path(__file__).resolve().parents[1] / "data" / "exports"
    assert Path(config.EXPORT_DIR) != real
