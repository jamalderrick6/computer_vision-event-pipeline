# incident-report-pipeline

Prototype: video -> events -> incidents -> cited LLM draft -> claim check -> operator approval -> audit log.
Work in progress (Phase 1 of 7 done, plus day/night ingest); see PLAN.md.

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

## Data
Footage is not committed (`data/videos/` is git-ignored). Both clips are from Pexels, downloaded 2026-12-19, used under the Pexels licence.

| Camera | File | Source | Resolution / fps | Registered start |
|---|---|---|---|---|
| `cam_day` | `data/videos/day_clip.mp4` | https://www.pexels.com/video/busy-highway-traffic-with-diverse-vehicles-38854045/ | 1920x1080, 25 | 2026-12-19T09:00:00+03:00 |
| `cam_night` | `data/videos/night_clip.mp4` | https://www.pexels.com/video/traffic-on-highway-9945635/ | 3840x2160, 29.97 | 2026-12-19T21:00:00+03:00 |

The start times are the values supplied for this prototype, not read from the files.

**The night clip is a hard case**: 4K, mostly black frame, small vehicles near the vanishing point, headlight and tail-light glare, and wet-road reflections. The pretrained model runs at its default 640 px input, so distant vehicles are tiny. **All evaluation tables report day and night separately; they are never pooled or averaged.**

```
uv run python -m pipeline.cameras register --id cam_day --start-time 2026-12-19T09:00:00+03:00
uv run python -m pipeline.frame --video data/videos/day_clip.mp4 --at 3 --at 13 --at 24   # gridded stills, pixel coords
uv run python -m pipeline.ingest --video data/videos/day_clip.mp4 --camera-id cam_day --vid-stride 2 --replace
```

## Known limits
- `docker-compose.yml` is **untested**: no Docker daemon was available in the dev environment. The Alembic migration was verified (up, down, up) against Postgres 16 from Homebrew instead.
- The real YOLO + ByteTrack path has only been smoke-tested on a generated video (it ran, produced 0 events). **No run on real footage yet, so no detection or tracking quality is claimed.**
- A track first seen already inside a zone does not fire `zone_entry`. An ID switch can fire it again or miss it.
- `line_crossing` uses the bbox centre between consecutive frames; a detection gap spanning the line can miss a crossing.
- `--vid-stride 2` processes every second frame. Line crossings are tested between processed frames only, so fast movers have a larger gap than at stride 1. Timestamps still use the original frame index.
- Night clip is a hard case (see Data). No detection or tracking quality has been measured on either clip yet; the event counts say what the model produced, not what was there.
- Per-track class labels can change over a track's life (the detector re-labels car/truck/bus between frames), so "events by class" counts are detector output, not ground truth.
- Ultralytics is AGPL-3.0; fine for a prototype, check before any service deployment.
