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


def export_reports(
    session, out_dir: str | Path | None = None, incident_id=None, prompt_version=None
):
    """Writes one JSON per report (all reports, or those of the given episode id(s) / prompt
    version) and index.json. Returns the list of paths written."""
    out = Path(out_dir or config.EXPORT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    paths, index = [], []
    for rep in _select_reports(session, incident_id, prompt_version):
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


def _select_reports(session, incident_ids=None, prompt_version=None):
    q = select(Report).order_by(Report.id)
    if incident_ids:
        ids = [incident_ids] if isinstance(incident_ids, int) else list(incident_ids)
        q = q.where(Report.incident_id.in_(ids))
    if prompt_version:
        q = q.where(Report.prompt_version == prompt_version)
    return list(session.scalars(q))


def summary_rows(session, incident_id=None, prompt_version=None) -> list[dict]:
    """incident_id: one id, a list of ids, or None for all."""
    return [
        _row(report_record(session, rep))
        for rep in _select_reports(session, incident_id, prompt_version)
    ]


LABEL_COLUMNS = [
    "report_id",
    "model",
    "prompt_version",
    "episode_id",
    "camera_id",
    "position",
    "statement_text",
    "cited_event_ids",
    "cited_events",
    "aggregate_keys",
    "checker_status",
    "checker_reason",
    "human_label",
    "notes",
]


def _event_brief(e) -> str:
    rule = f" {e.rule_name}" if e.rule_name else ""
    track = f" t{e.track_id}" if e.track_id is not None else ""
    return f"{e.id}:{e.kind}@{e.video_time_seconds:.2f}s{track}{rule}"


def label_rows(session, incident_ids=None, prompt_version=None) -> list[dict]:
    """One row per statement of every (non-failed) report, with the cited events spelled out so
    the sheet can be labelled without the database. human_label and notes are left empty."""
    from pipeline.claimcheck import _episode_inputs

    rows, cache = [], {}
    for rep in _select_reports(session, incident_ids, prompt_version):
        if rep.status == "failed":
            continue
        if rep.incident_id not in cache:
            inc = session.get(Incident, rep.incident_id)
            cache[rep.incident_id] = (inc, _episode_inputs(session, inc)[0])
        inc, members = cache[rep.incident_id]
        for st in session.scalars(
            select(ReportStatement)
            .where(ReportStatement.report_id == rep.id)
            .order_by(ReportStatement.position)
        ):
            cited = [members[i] for i in st.event_ids if i in members]
            rows.append(
                {
                    "report_id": rep.id,
                    "model": rep.model,
                    "prompt_version": rep.prompt_version,
                    "episode_id": rep.incident_id,
                    "camera_id": inc.camera_id,
                    "position": st.position,
                    "statement_text": st.text,
                    "cited_event_ids": " ".join(str(i) for i in st.event_ids),
                    "cited_events": "; ".join(_event_brief(e) for e in cited),
                    "aggregate_keys": " ".join(st.aggregate_keys or []),
                    "checker_status": st.check_status or "",
                    "checker_reason": st.check_reason or "",
                    "human_label": "",
                    "notes": "",
                }
            )
    return rows


def episode_fact_sheet(session, incident_id: int) -> str:
    """Markdown: the episode's aggregates (with member tracks) and its track list, computed from
    the same data the checker uses, so a labeller needs no database."""
    from pipeline import claimagg
    from pipeline.claimcheck import _episode_inputs

    inc = session.get(Incident, incident_id)
    members, tcs = _episode_inputs(session, inc)
    facts = claimagg.episode_facts(members, tcs)
    catalog = claimagg.aggregate_catalog(facts, tcs)
    by_track: dict[int, list] = {}
    for e in members.values():
        if e.track_id is not None:
            by_track.setdefault(e.track_id, []).append(e)
    lines = [
        f"# Episode {incident_id} fact sheet ({inc.camera_id})",
        "",
        f"Video window {inc.window_start_s:.2f}-{inc.window_end_s:.2f} s; {len(members)} events; "
        f"{len(facts.tracks)} tracks. Trigger: {inc.trigger_name}. The clips contain no real "
        "incidents: this is ordinary traffic that tripped a rule.",
        "",
        "## How to label (column `human_label` of the CSV)",
        "- `true`: every claim in the statement is correct for this episode, judged from the "
        "tables below (not from the cited events alone: a whole-episode figure is true if it is "
        "the episode's figure).",
        "- `false`: at least one claim is wrong.",
        "- `unclear`: you cannot tell from this sheet. Put the reason in `notes`.",
        "Do not look at `checker_status` before labelling if you want an independent label.",
        "",
        "## Aggregates (value = distinct tracks; member tracks listed)",
        "",
        "| key | what | value | member tracks |",
        "|---|---|---|---|",
    ]
    for key, e in catalog.items():
        tracks = sorted({members[i].track_id for i in e["event_ids"]})
        lines.append(f"| `{key}` | {e['what']} | {e['value']} | {' '.join(map(str, tracks))} |")
    lines += [
        "",
        "## Tracks",
        "",
        "| track | class state | dominant class | direction | first-last event (s) | rule events |",
        "|---|---|---|---|---|---|",
    ]
    for t in sorted(by_track):
        evs = sorted(by_track[t], key=lambda e: e.video_time_seconds)
        tc = tcs.get(t)
        rules = "; ".join(
            f"{e.kind} {e.rule_name} @{e.video_time_seconds:.2f}" for e in evs if e.rule_name
        )
        lines.append(
            f"| {t} | {tc.state if tc else '-'} | {tc.dominant if tc else '-'} | "
            f"{facts.direction[t]} | {evs[0].video_time_seconds:.2f}-"
            f"{evs[-1].video_time_seconds:.2f} | {rules} |"
        )
    return "\n".join(lines) + "\n"


def write_label_sheet(session, out_dir, incident_ids=None, prompt_version=None) -> list[Path]:
    """Writes label_sheet_<UTC time>.csv and one episode_<id>_facts.md per episode in the sheet."""
    import csv

    out = Path(out_dir or config.EXPORT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    rows = label_rows(session, incident_ids, prompt_version)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"label_sheet_{stamp}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    paths = [path]
    for ep in sorted({r["episode_id"] for r in rows}):
        fp = out / f"episode_{ep}_facts.md"
        fp.write_text(episode_fact_sheet(session, ep), encoding="utf-8")
        paths.append(fp)
    return paths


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
    ap.add_argument(
        "--incident-id",
        type=int,
        action="append",
        help="only the reports of this episode (repeat for several)",
    )
    ap.add_argument("--prompt-version", help="only reports drafted with this prompt version")
    ap.add_argument(
        "--label-sheet",
        action="store_true",
        help="write label_sheet_<time>.csv (+ an episode fact sheet each) for hand labelling",
    )
    ap.add_argument("--out", default=None, help=f"default {config.EXPORT_DIR}")
    ap.add_argument("--table", action="store_true", help="print the per-report summary table")
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory

    with make_session_factory(make_engine())() as s:
        if args.label_sheet:
            for p in write_label_sheet(s, args.out, args.incident_id, args.prompt_version):
                print(f"wrote {p}")
        else:
            paths = export_reports(s, args.out, args.incident_id, args.prompt_version)
            print(
                f"wrote {len(paths)} report file(s) + index.json to {args.out or config.EXPORT_DIR}"
            )
        if args.table:
            for ep in args.incident_id or [None]:
                rows = summary_rows(s, ep, args.prompt_version)
                print(f"\nepisode {ep}" if ep is not None else "")
                print(format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
