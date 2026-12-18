# incident-report-pipeline

Prototype: video -> events -> incidents -> cited LLM draft -> claim check -> operator approval -> audit log.
Work in progress (Phase 1 of 7 done); see PLAN.md.

## Setup (current state)
```
uv sync                                   # Python 3.11 venv
# weights (manual, AGPL-3.0, 5,613,764 bytes):
mkdir -p models && curl -L -o models/yolo11n.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
docker compose up -d db && uv run alembic upgrade head
uv run python -m pipeline.ingest --video data/videos/clip.mp4 --camera-id cam1 \
  --start-time 2026-01-01T12:00:00+00:00
uv run ruff check . && uv run pytest
```
Rules (line crossing, zone entry) live in `config/triggers.yaml`; coordinates are pixels.
Integration test (destructive, throwaway DB only): `TEST_DATABASE_URL=... uv run pytest -m integration`.

## Known limits
- `docker-compose.yml` is **untested**: no Docker daemon was available in the dev environment. The Alembic migration was verified (up, down, up) against Postgres 16 from Homebrew instead.
- The real YOLO + ByteTrack path has only been smoke-tested on a generated video (it ran, produced 0 events). **No run on real footage yet, so no detection or tracking quality is claimed.**
- A track first seen already inside a zone does not fire `zone_entry`. An ID switch can fire it again or miss it.
- `line_crossing` uses the bbox centre between consecutive frames; a detection gap spanning the line can miss a crossing.
- Ultralytics is AGPL-3.0; fine for a prototype, check before any service deployment.
