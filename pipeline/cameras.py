"""CLI: python -m pipeline.cameras register --id cam_day --start-time ISO8601 [--name ...]"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from pipeline.models import Camera


def register_camera(
    session,
    camera_id: str,
    start_time: datetime,
    name: str | None = None,
    config: dict | None = None,
) -> Camera:
    """Create or update a camera. start_time must carry a UTC offset (no silent timezone guess)."""
    if start_time.tzinfo is None:
        raise ValueError("start_time needs a UTC offset, e.g. 2026-12-19T09:00:00+03:00")
    cam = session.get(Camera, camera_id)
    if cam is None:
        cam = Camera(id=camera_id)
        session.add(cam)
    cam.name = name or camera_id
    cam.start_time = start_time
    if config is not None:
        cam.config = config
    session.commit()
    return cam


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.cameras")
    sub = ap.add_subparsers(dest="cmd", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--id", required=True)
    reg.add_argument("--start-time", required=True)
    reg.add_argument("--name")
    reg.add_argument("--config-json", help='e.g. \'{"source_url": "...", "licence": "Pexels"}\'')
    sub.add_parser("list")
    args = ap.parse_args(argv)

    from pipeline.db import make_engine, make_session_factory

    with make_session_factory(make_engine())() as s:
        if args.cmd == "register":
            cfg = json.loads(args.config_json) if args.config_json else None
            cam = register_camera(
                s, args.id, datetime.fromisoformat(args.start_time), args.name, cfg
            )
            print(f"registered {cam.id} start={cam.start_time.isoformat()}")
        else:
            for c in s.query(Camera).order_by(Camera.id):
                print(c.id, c.start_time.isoformat() if c.start_time else None, c.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
