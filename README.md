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

## Triggers and incidents
- Rules use a **vehicle class group** (car, truck, bus, motorcycle), because the detector re-labels one vehicle between them.
- An incident is a window of 3 s before and 3 s after a trigger event. Overlapping windows merge into one incident, which is capped at `max_incident_s` (12 s by default, my choice) so busy traffic does not become one giant incident. When the cap forces a split, the second window overlaps the first.
- Incident count is whatever the geometry produces. It is **not** capped or tuned artificially; adjust the line, zone or direction in `config/triggers.yaml` and re-ingest.
- `python -m pipeline.incidents preview --camera-id cam_day` prints, per rule, the trigger events, distinct tracks and incidents that rule yields alone, plus the combined count. It writes nothing.
- Incident clips are re-encoded by ffmpeg to at most 1280 px wide, so pixel coordinates in a clip are not the original frame's coordinates.
- Statements use each track's **most frequent class** (`pipeline/tracks.py`), computed from one observation per track per second. Each track has one of three class-stability states: `insufficient_observations` (fewer than 3 observations), `class_uncertain` (at least 3 observations and top-class share below 75%) or `stable`. The thresholds (`CLASS_MIN_OBS`, `CLASS_MIN_SHARE`) are starting values, not tuned. The claim check (Phase 4) will mark a class statement `uncertain` for `class_uncertain` tracks; how it treats `insufficient_observations` is still to be decided.
- `python -m pipeline.frame --overlay --camera-id cam_day --video ... --at 13` draws the configured lines (with an arrow for direction) and zones with their rule names onto a frame. `direction` is `up|down|left|right` (image movement, independent of how the line was drawn) or `positive|negative` (relative to the line). A rule with `comparison_only: true` records its events but builds no incidents.

## Trigger preview (real clips, `--vid-stride 2`, window -3 s/+3 s, cap 12 s)
Counts are what the pretrained detector and tracker produced; nothing was checked against hand labels.

| `cam_day` rule | trigger events | tracks | incidents alone |
|---|---|---|---|
| day_line_trucks_buses | 1 | 1 | 1 |
| day_line_all_vehicles (comparison only) | 30 | 30 | 4 |
| day_zone_right_lane | 25 | 23 | 4 |
| **combined (comparison rule excluded)** | | | **4** |

| `cam_night` rule | trigger events | tracks | incidents alone |
|---|---|---|---|
| night_line_left_carriageway | 12 | 12 | 3 |
| night_zone_right_carriageway | 24 | 24 | 3 |
| **combined** | | | **3** |

Both cameras fall below the 5-10 incidents target, and the incidents are not distinct events: the busy rules fire about once a second, so merged windows cover the whole clip and the 12 s cap alone decides where one incident ends and the next begins. Reproduce with `python -m pipeline.incidents preview --camera-id cam_day`.

## Known limits
- `docker-compose.yml` is **untested**: no Docker daemon was available in the dev environment. The Alembic migration was verified (up, down, up) against Postgres 16 from Homebrew instead.
- The real YOLO + ByteTrack path has only been smoke-tested on a generated video (it ran, produced 0 events). **No run on real footage yet, so no detection or tracking quality is claimed.**
- A track first seen already inside a zone does not fire `zone_entry`. An ID switch can fire it again or miss it.
- `line_crossing` uses the bbox centre between consecutive frames; a detection gap spanning the line can miss a crossing.
- `--vid-stride 2` processes every second frame. Line crossings are tested between processed frames only, so fast movers have a larger gap than at stride 1. Timestamps still use the original frame index.
- Class stability (stride 2, one observation per track per second): `cam_day` has 105 tracks: 49 `stable`, 7 `class_uncertain`, 49 `insufficient_observations`. `cam_night` has 69 tracks: 39 `stable`, 0 `class_uncertain`, 30 `insufficient_observations`. Many tracks are too short to judge, so "stable" is not evidence of a correct class.
- Rules match the detector's class on a single frame. `day_line_trucks_buses` therefore fires for any vehicle labelled truck or bus at the crossing frame, even one that is a car in most other frames; check the track's most frequent class before trusting it.
- On `cam_day` the right-lane zone's top edge lies on the same y=700 line, so a vehicle entering from above can fire both the line and the zone.
- Night clip is a hard case (see Data). No detection or tracking quality has been measured on either clip yet; the event counts say what the model produced, not what was there.
- Per-track class labels can change over a track's life (the detector re-labels car/truck/bus between frames), so "events by class" counts are detector output, not ground truth.
- Ultralytics is AGPL-3.0; fine for a prototype, check before any service deployment.
