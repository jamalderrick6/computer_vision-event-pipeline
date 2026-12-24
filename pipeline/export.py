"""Export every report and its claim check to JSON (git-ignored folder data/exports/).

    python -m pipeline.export [--incident-id N] [--table] [--out DIR]

One file per report, `report_<id>_<created UTC>.json` (the timestamp keeps a rebuilt database,
whose ids restart at 1, from overwriting an export of an earlier one), plus `index.json` listing
the reports currently in the database. Every figure is read back from the stored report: tokens,
latency and cost are the API usage logged at draft time (latency is client wall time; cost is
tokens x the price table), and `cited_track_coverage` is recomputed read-only from the database.
`draft` and `claimcheck run` call `auto_export` when they finish; a failed export only warns.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from pipeline import config
from pipeline.claimcheck import cited_track_coverage
from pipeline.models import Incident, Report, ReportStatement

FORMAT_VERSION = 1


def _utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _coverage(session, report_id: int) -> dict:
    try:
        return cited_track_coverage(session, report_id)
    except (ValueError, StopIteration):  # episode without events
        return {
            "cited_tracks": None,
            "episode_tracks": None,
            "cited_track_coverage": None,
            "cited_track_coverage_incl_aggregate_keys": None,
        }


def report_record(session, rep: Report) -> dict:
    raw = rep.raw_output or {}
    inc = session.get(Incident, rep.incident_id)
    sts = session.scalars(
        select(ReportStatement)
        .where(ReportStatement.report_id == rep.id)
        .order_by(ReportStatement.position)
    ).all()
    counts = {
        "statements": len(sts),
        "supported": sum(s.check_status == "supported" for s in sts),
        "unsupported": sum(s.check_status == "unsupported" for s in sts),
        "uncertain": sum(s.check_status == "uncertain" for s in sts),
        "unchecked": sum(s.check_status is None for s in sts),
    }
    attempts = [
        {k: v for k, v in a.items() if k != "raw_text"}  # the accepted text is in `statements`
        for a in raw.get("attempts", [])
    ]
    return {
        "export_format": FORMAT_VERSION,
        "exported_at_utc": _utc(datetime.now(UTC)),
        "report": {
            "id": rep.id,
            "episode_id": rep.incident_id,
            "camera_id": inc.camera_id if inc else None,
            "status": rep.status,
            "model": rep.model,
            "prompt_version": rep.prompt_version,
            "created_at_utc": _utc(rep.created_at),
            "version": rep.version,
            "decided_by": rep.decided_by,
            "decided_at_utc": _utc(rep.decided_at),
        },
        "hashes": {
            "input_sha256": raw.get("input_sha256"),
            "data_sha256": raw.get("data_sha256"),
            "system_prompt_sha256": raw.get("system_prompt_sha256"),
        },
        "usage": raw.get("usage"),
        "attempts": attempts,
        "claim_check": {**counts, **_coverage(session, rep.id)},
        "llm_check": raw.get("llm_check"),
        "statements": [
            {
                "position": s.position,
                "text": s.text,
                "event_ids": s.event_ids,
                "aggregate_keys": s.aggregate_keys or [],
                "check_status": s.check_status,
                "check_reason": s.check_reason,
                "edited_by_operator": s.edited_by_operator,
            }
            for s in sts
        ],
    }


def _filename(rec: dict) -> str:
    created = rec["report"]["created_at_utc"] or "unknown"
    stamp = created.replace("-", "").replace(":", "")
    return f"report_{rec['report']['id']:04d}_{stamp}.json"


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def export_reports(session, out_dir: str | Path | None = None, incident_id: int | None = None):
    """Writes one JSON per report (all reports, or those of one episode) and index.json.
    Returns the list of paths written."""
    out = Path(out_dir or config.EXPORT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    q = select(Report).order_by(Report.id)
    if incident_id is not None:
        q = q.where(Report.incident_id == incident_id)
    paths, index = [], []
    for rep in session.scalars(q):
        rec = report_record(session, rep)
        path = out / _filename(rec)
        _write(path, rec)
        paths.append(path)
        index.append({"file": path.name, **_row(rec)})
    _write(out / "index.json", {"export_format": FORMAT_VERSION, "reports": index})
    return paths


def auto_export(session) -> None:
    """Called at the end of draft and claimcheck runs. Never raises."""
    try:
        paths = export_reports(session)
        print(f"exported {len(paths)} report(s) to {config.EXPORT_DIR}", file=sys.stderr)
    except Exception as exc:  # an export problem must not hide a draft or a check result
        print(f"warning: export failed: {type(exc).__name__}: {exc}", file=sys.stderr)


def _row(rec: dict) -> dict:
    u, cc, r = rec["usage"] or {}, rec["claim_check"], rec["report"]
    return {
        "report_id": r["id"],
        "episode_id": r["episode_id"],
        "camera_id": r["camera_id"],
        "status": r["status"],
        "model": r["model"],
        "prompt_version": r["prompt_version"],
        "statements": cc["statements"],
        "supported": cc["supported"],
        "unsupported": cc["unsupported"],
        "uncertain": cc["uncertain"],
        "unchecked": cc["unchecked"],
        "cited_track_coverage": cc["cited_track_coverage"],
        "input_tokens": u.get("input_tokens"),
        "output_tokens": u.get("output_tokens"),
        "latency_s": u.get("latency_s"),
        "cost_usd": u.get("cost_usd"),
    }


def summary_rows(session, incident_id: int | None = None) -> list[dict]:
    q = select(Report).order_by(Report.id)
    if incident_id is not None:
        q = q.where(Report.incident_id == incident_id)
    return [_row(report_record(session, rep)) for rep in session.scalars(q)]


def _fmt(v, spec=""):
    return "-" if v is None else format(v, spec)


def format_table(rows: list[dict]) -> str:
    head = ["report", "ep", "model", "prompt", "stmts", "supp", "unsupp", "uncert", "unchk"]
    head += ["coverage", "tokens in/out", "latency s", "cost $", "status"]
    body = []
    for r in rows:
        body.append(
            [
                str(r["report_id"]),
                str(r["episode_id"]),
                _fmt(r["model"]),
                _fmt(r["prompt_version"]),
                str(r["statements"]),
                str(r["supported"]),
                str(r["unsupported"]),
                str(r["uncertain"]),
                str(r["unchecked"]),
                _fmt(r["cited_track_coverage"], ".4f"),
                f"{_fmt(r['input_tokens'])}/{_fmt(r['output_tokens'])}",
                _fmt(r["latency_s"], ".3f"),
                _fmt(r["cost_usd"], ".6f"),
                r["status"],
            ]
        )
    widths = [
        max(len(h), *(len(b[i]) for b in body)) if body else len(h) for i, h in enumerate(head)
    ]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)).rstrip()  # noqa: E731
    out = [line(head), line(["-" * w for w in widths])] + [line(b) for b in body]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.export")
    ap.add_argument("--incident-id", type=int, help="only the reports of this episode")
    ap.add_argument("--out", default=None, help=f"default {config.EXPORT_DIR}")
    ap.add_argument("--table", action="store_true", help="print the per-report summary table")
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory

    with make_session_factory(make_engine())() as s:
        paths = export_reports(s, args.out, args.incident_id)
        print(f"wrote {len(paths)} report file(s) + index.json to {args.out or config.EXPORT_DIR}")
        if args.table:
            print(format_table(summary_rows(s, args.incident_id)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
