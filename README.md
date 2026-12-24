# incident-report-pipeline

Prototype: video -> events -> episodes -> cited LLM draft -> claim check -> operator approval -> audit log.
Work in progress (Phases 0-4 of 7 built); see PLAN.md.

**Terminology, and what the data is.** An **episode** is a time window around one or more rule firings. It is not an incident: **the two Pexels clips contain no real incidents**, only ordinary highway traffic, so every episode and every report in this repository describes normal traffic that happened to trip a rule. For historical reasons the database table, the model and the CLI module are still called `incidents` (`python -m pipeline.incidents`); in prose, the operator UI and the report wording, the word is "episode".

## Setup (current state)
```
uv sync                                   # Python 3.11 venv
# weights (manual, AGPL-3.0, 5,613,764 bytes):
mkdir -p models && curl -L -o models/yolo11n.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
make db-rebuild                           # dev Postgres + whole DB from the two clips (see below)
uv run ruff check . && uv run pytest
```
Rules (line crossing, zone entry) live in `config/triggers.yaml`; coordinates are pixels.

**Dev database.** A Postgres 16 cluster (Homebrew) lives in `.local/pgdata` inside the project (git-ignored, survives temp-directory cleanup), on **port 5433** (override with `PIPELINE_PGPORT`; port 5432 is never used or touched). Databases `pipeline_dev` and `pipeline_test`, user `pipeline`, trust auth on 127.0.0.1 only. `DATABASE_URL` defaults to that cluster; `make db-url` prints it.

| command | what it does |
|---|---|
| `make db-start` / `db-stop` / `db-status` | start, stop or report the cluster (only its own process) |
| `make db-rebuild` | drop and recreate `pipeline_dev`, migrate, then for `cam_day` (start 2026-12-19T09:00+03:00, `data/videos/day_clip.mp4`) and `cam_night` (2026-12-19T21:00+03:00, `data/videos/night_clip.mp4`): register, ingest at `--vid-stride 2`, build episodes from `config/triggers.yaml`; leaves Postgres running |
| `make export` | write every report to `data/exports/` (below) |

Rebuilding is deterministic for events, boxes and class summaries (checked: the rebuilt `cam_day` episode matches `tests/fixtures/episode11.json`), but **database ids restart**, so episode and report ids differ between rebuilds. `docker-compose.yml` needs an explicit `DATABASE_URL` pointing at it.

**Exports.** `python -m pipeline.export [--incident-id N] [--table]` writes one JSON per report to `data/exports/` (git-ignored; only `.gitkeep` is tracked) plus `index.json`: model, prompt version, `input_sha256` / `data_sha256` / `system_prompt_sha256`, tokens, latency, cost, per-attempt usage, every statement with its cited event ids, check status and reason, and the claim-check counts with `cited_track_coverage`. File names are `report_<id>_<creation time UTC>.json`, so a rebuilt database (ids restart) never overwrites an earlier export. `writer draft` and `claimcheck run` run the export automatically at the end; a failed export only warns. `python -m pipeline.claimcheck run --incident-id N` checks every non-failed report of one episode. `--table` prints one row per report: statements, supported, unsupported, uncertain, unchecked, `cited_track_coverage`, tokens in/out, latency, cost.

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

## Triggers and episodes
- Rules use a **vehicle class group** (car, truck, bus, motorcycle), because the detector re-labels one vehicle between them.
- An episode is a window of 3 s before and 3 s after a trigger event. Overlapping windows merge into one episode, which is capped at `max_incident_s` (12 s by default, my choice) so busy traffic does not become one giant episode. When the cap forces a split, the second window overlaps the first.
- Episode count is whatever the geometry produces. It is **not** capped or tuned artificially; adjust the line, zone or direction in `config/triggers.yaml` and re-ingest.
- `python -m pipeline.incidents preview --camera-id cam_day` prints, per rule, the trigger events, distinct tracks and episodes that rule yields alone, plus the combined count. It writes nothing.
- Episode clips are re-encoded by ffmpeg to at most 1280 px wide, so pixel coordinates in a clip are not the original frame's coordinates.
- Statements use each track's **most frequent class** (`pipeline/tracks.py`), computed from one observation per track per second. Each track has one of three class-stability states: `insufficient_observations` (fewer than 3 observations), `class_uncertain` (at least 3 observations and top-class share below 75%) or `stable`. The thresholds (`CLASS_MIN_OBS`, `CLASS_MIN_SHARE`) are starting values, not tuned. The claim check (Phase 4) marks a class statement about **any non-stable track** (`class_uncertain` or `insufficient_observations`) `uncertain`, and shows the operator the reason.
- `python -m pipeline.frame --overlay --camera-id cam_day --video ... --at 13` draws the configured lines (with an arrow for direction) and zones with their rule names onto a frame. `direction` is `up|down|left|right` (image movement, independent of how the line was drawn) or `positive|negative` (relative to the line). A rule with `comparison_only: true` records its events but builds no episodes.

## Trigger preview (real clips, `--vid-stride 2`, window -3 s/+3 s, cap 12 s)
Counts are what the pretrained detector and tracker produced; nothing was checked against hand labels.

| `cam_day` rule | trigger events | tracks | episodes alone |
|---|---|---|---|
| day_line_trucks_buses | 1 | 1 | 1 |
| day_line_all_vehicles (comparison only) | 30 | 30 | 4 |
| day_zone_right_lane | 25 | 23 | 4 |
| **combined (comparison rule excluded)** | | | **4** |

| `cam_night` rule | trigger events | tracks | episodes alone |
|---|---|---|---|
| night_line_left_carriageway | 12 | 12 | 3 |
| night_zone_right_carriageway | 24 | 24 | 3 |
| **combined** | | | **3** |

Both cameras fall below the 5-10 episodes target, and the episodes are not distinct events: the busy rules fire about once a second, so merged windows cover the whole clip and the 12 s cap alone decides where one episode ends and the next begins. The target was not met and the rules were deliberately left as they are. Reproduce with `python -m pipeline.incidents preview --camera-id cam_day`.

## Report writer (Phase 3)
`python -m pipeline.writer input --incident-id N` prints the exact JSON the writer would receive (no network). `python -m pipeline.writer draft --incident-id N` calls the model (needs `ANTHROPIC_API_KEY` in the environment; it is never written to a file) and stores a `reports` row plus one `report_statements` row per statement, status `draft`. (`--incident-id` takes an episode id.)
- **Input**: per-episode events (id, kind, rule name, video seconds, UTC wall time, track id, class, confidence), and per-track summaries: `class_state`, `dominant_class`, `class_counts`, time span, image-space `direction` (8 directions such as `down_right_frame`, plus `little_movement` and `unknown`), and the ids of the track's events. No video, no images, no pixel boxes. `direction` is computed in code from the bbox centres of the track's first and last event in the episode (45-degree sectors; movement under half a box height is `little_movement`; both choices are mine, not tuned).
- **Contract**: strict JSON array of `{"text", "event_ids"}`, exactly those two keys, non-empty `event_ids`, every id in the episode. Anything else (prose, fenced JSON, empty list, unknown id, truncated or refused output) is rejected and retried with the reason appended, at most 2 retries (3 attempts). Every attempt (raw text, tokens, latency, reason) is stored in `reports.raw_output`; if all fail the report has status `failed` and no statements. An exception from the API call aborts without retrying. The `audit_log` chain arrives in Phase 5.
- **Wording rules** (in both prompt versions): say "a vehicle" for any track that is not `stable`; counts, directions, class mix and time spans only from the events; never "incident". The prompt is a request, not a guarantee; the Phase 4 claim check is what verifies it.
- **Prompt versions**: `writer-v2` is the default (`REPORT_PROMPT_VERSION`, or `--prompt-version` on `input` and `draft`); `writer-v1` stays selectable and its prompt and input are unchanged. v2 adds an `aggregates` block to the input, computed in code (`claimagg.episode_aggregates`, the same figures the claim check compares with): distinct tracks, tracks with a stable class, stable-class counts per class, tracks without a reliable class (split into `class_uncertain` and `insufficient_observations`), tracks per direction (including `unknown`), and, per rule, distinct tracks and events. The v2 prompt tells the model to copy those figures and never count anything itself, and to say "of the cited vehicles", "including" or to name the track when it means a subset. `tracks` and `events` are identical in v1 and v2. Each report stores `input_sha256` (system prompt + first user message: what the model saw; it differs between versions and is equal for two models on the same version), `data_sha256` (the episode data alone) and `system_prompt_sha256`.
- **Model**: `REPORT_MODEL`, default `claude-sonnet-5-5`; select Opus with `REPORT_MODEL=claude-opus-5-5` (or `--model`). No sampling parameters are sent; only `REPORT_EFFORT` (default `medium`) is set. Refusal fallbacks are not enabled; a refusal is logged as a rejected attempt.
- **What is recorded, and from where**: token counts (`input`, `output`, cache read/write) come from the API response's `usage`. Latency is the client-side wall time of the request (the API reports none). Cost is **not** returned by the API: it is those token counts times the price table in `pipeline/pricing.py` ($ per million tokens, input/output: Sonnet 5.5 2/10, Opus 5.5 4/20), checked against the Anthropic pricing page on 2026-12-19, which shows no last-updated date, so re-check before quoting a cost. Cost is `None` for an unknown model or when cache writes occur. `input_sha256` hashes the exact system prompt and first user message, so two reports with the same hash were drafted from byte-identical input.
- **Status**: `writer-v1` has been run for real once per model on one episode (numbers under Known limits). `writer-v2` is tested with `FakeLLM` only: **no real draft with v2 has been made yet, so there is no measurement of whether it counts better.**

## Claim check (Phase 4)
`python -m pipeline.claimcheck run --report-id N` (no network) sets each statement to `supported`, `unsupported` or `uncertain`, stores the reason in `report_statements.check_reason`, and moves the report to `checked`. Only `draft` or `checked` reports can be checked.
- **Checks**, all against the events the statement cites: every id belongs to the episode; counts (`N tracked vehicles`, `N of the M ...`, `a vehicle` = 1) against distinct tracks cited; class words against the track's stable dominant class; image-space direction phrases against `track_direction` of the cited events; video seconds, UTC wall times and durations against the cited events; a named rule must be on a cited event; terms the events cannot support (speed, accident, toward/away from the camera, ...) are `unsupported`.
- **Class rule**: a class word about a track that is `class_uncertain` or `insufficient_observations` makes the statement `uncertain`, and the reason tells the operator which track and why. "N of the M tracked vehicles were cars" counts only stable tracks.
- **Named tracks**: a statement that names a track id ("Tracked vehicle 259 ...", "vehicles 259 and 316 ...") must cite events of that track: an id with no events in the episode, or none among the cited events, is `unsupported` with the reason. Direction, class, time and rule claims are then checked against the named tracks' own cited events only, not pooled with other cited tracks (naming several tracks pools only across those).
- **Whole-window (aggregate) counts** are compared with the episode's real figures, not only with the cited ids. An unqualified count is read as an episode-wide claim and computed from all of the episode's events and track class summaries: "N tracked vehicles" (distinct tracks), stable-class totals ("Of the N tracked vehicles with a stable class"), class counts (stable tracks of that class), direction counts (tracks whose first-to-last movement has that direction, including "barely moved"), and rule counts (distinct tracks with a `zone_entry` / `line_crossing` on the named rule). A match is `supported`; a mismatch is `unsupported` with the true figure in the reason ("episode has 21 stable tracks, statement says 20"). The citation does not have to cover the counted tracks; `cited_track_coverage` (below) reports how much of the episode it does cover.
- **Subset phrasing** ("at least", "including", "among them", "some of", "of them", "of these", "such as", ...) makes that clause a subset claim: `supported` if the cited tracks satisfy it, `uncertain` if they show fewer than stated, and it is never compared with the episode total.
- **Ambiguous phrasing is `uncertain`, with the reason**: a time range that changes the count (evaluated both as "whole episode" and "within the range"; the answers must agree to be `supported`, and a statement that says "in this window / in the episode / distinct" ignores the range); a count tied to one point in time plus another condition; a class count (without "consistently/stable") while tracks with an unreliable class exist (the true figure is a range, and a stated number inside it is `uncertain`); an "of the M" whose M equals only the stable-track count; approximate or bounded quantities ("about 12", "more than 10"); several rules or classes in one clause; a class count that follows a conditioned count ("7 entered zone X and 3 were cars", which may be a part of the 7); and a count whose condition the checker cannot evaluate ("5 vehicles braked").
- **Counts the aggregate check did not read** keep the older cited-track comparison (a count above the tracks cited is `unsupported`, below is `uncertain`).
- **Times**: `video_s 21.04`, `21.04 s` and `21.04 seconds` are read the same way and must be within half a unit of the stated precision (+0.05 s writer-rounding slack) of a cited event; range ends without a unit (`video_s 21.04 to 27.44`, `21.36 to 27.12 s`) are checked as well. UTC wall times may be truncated, so they get a full unit of slack.
- **Durations** ("a span of 5.76 s", "lasted", "for N s", "N seconds apart", "duration of", "period of") are checked as the difference between the earliest and latest cited event time, tolerance 0.06 s (or half a unit when the duration is stated with no decimals). With fewer than two distinct cited times the duration is `uncertain`.
- **Unparsed time-like text is never `supported`**: a bare `video_s`, other units (ms, minutes, frames), `m:ss` forms, a number after "at/from/about/..." and any bare decimal with no unit make the statement `uncertain`, and the reason lists the token. Side effect: a bare decimal that is not a time (for example "confidence 0.91") also lands here, because the checker cannot tell.
- **`supported` means verified, not true**: at least one claim was verified and none failed. The checker reads free text with patterns, so a claim it cannot parse is not checked: "a car moved down the frame and then stopped" is `supported` if the car and direction check out, because "stopped" is not examined. A paraphrase the patterns miss (for example "a pair of vehicles") escapes the count check. A statement with nothing checkable is `uncertain`, never `supported`. How often the check misses or wrongly flags a statement has not been measured; that needs labelled drafts (Phase 6).
- **Optional LLM check** (`--llm-check`, off by default, labelled `[LLM check, non-deterministic]`): asks a model about statements the deterministic check marked `supported`, and can only downgrade them, never upgrade. Its tokens, latency and cost are stored under `reports.raw_output["llm_check"]`.
- `python -m pipeline.claimcheck replay --report-id N [--report-id M]` re-checks stored statements **read-only** and prints stored vs new status next to each statement and the report's `cited_track_coverage`. `claimcheck run` also stores `cited_track_coverage` (distinct tracks cited by any statement / distinct tracks in the episode) under `reports.raw_output["claim_check"]`. `python -m pipeline.claimcheck export-fixture` writes the real-data snapshot used by `tests/test_claimagg.py`.
- `python -m pipeline.trackcount --incident-id 11 [--report-id N ...]` prints an episode's distinct track count straight from the database (three independent ways, which must agree) and how many tracks each report cited, to compare with a count a draft states.
- Smoke-tested on real episode 11 with hand-written statements (correct and deliberately wrong), read-only; those are not metrics.

## Known limits
- Track `direction` is movement in the image, not in the world: camera pan or zoom is not compensated, and on a diagonal road a vehicle can read as `down_right_frame` or `right_frame`.
- A writer input is large: for the 7 current episodes, 31-54 tracks and 165-294 events, 34-61 thousand characters of JSON each. Counting that many tracks is error-prone for a model; the Phase 4 check is what measures how often it goes wrong. Measured once each on episode 11 (n=1 per model, identical input): 18,471 input tokens for both; Sonnet 5.5 wrote 480 output tokens in 3.9 s for $0.0417, Opus 5.5 wrote 1,892 in 15.5 s for $0.1117 (tokens from the API `usage`, latency is client wall-clock, cost = tokens x the price table). True distinct tracks in episode 11: 31 (`pipeline.trackcount`); Sonnet's draft said 32, Opus's said 31. Opus's statement "Of the 20 tracked vehicles with a stable class, 19 ... cars" was first marked `supported` although the episode has 21 stable tracks (20 cars, 1 truck); the aggregate check now marks it `unsupported`. Replaying the 15 stored statements, the zone-entry count (7 on `day_zone_right_lane`) and the direction counts (13 down-right, 12 right, 4 little movement) match the episode, and Sonnet's "32 distinct tracked vehicles" is unsupported (31).
- **Claim check: what is still unchecked** (each item below was run, not assumed):
  - Wording the patterns do not read is not examined: "a car moved down and to the right in the frame and then stopped" is `supported`; "already present" and "the first moment in the events" are not verified; a definite reference ("the truck") is not checked for uniqueness.
  - A count with extra wording is judged as if the extra wording were absent ("5 cars were seen braking" is compared with the episode's car count), which can wrongly mark a true statement `unsupported`.
  - Direction counts, class counts and stable-class counts ignore time ranges (they are episode-wide); only plain presence counts and rule counts are also evaluated inside a stated range.
  - A statement with two direction claims in separate clauses cannot be attributed by the cited-track direction check (`uncertain`, or a wrongly `unsupported` when only one clause names the frame).
  - The figures are counts of ByteTrack ids, not of vehicles: an id switch splits one vehicle in two, so "N distinct vehicles" is "N distinct track ids". Per-track direction uses the first and last event inside the episode only.
  - `cited_track_coverage` is reported but not a pass/fail gate: a statement can be `supported` while the report cites few tracks (report 1: 14 of 31 tracks, 0.4516; report 2: 31 of 31, 1.0).
  - The checker's miss and false-flag rates are still unmeasured. The 15 stored statements (`tests/fixtures/episode11.json`, drafted by Sonnet 5.5 and Opus 5.5 for one episode) are a **regression set**: they pin down what the checker does today and catch accidental changes, and several expectations were written after seeing the checker's output on them. They are **not an accuracy measure**; neither are the synthetic cases in the tests. Measuring accuracy needs independently labelled statements (Phase 6).
- Database ids are not stable: the scratch Postgres was lost to a temp-directory cleanup and rebuilt from the clips with the documented commands, and the dev database now lives in `.local/pgdata` and is rebuilt with `make db-rebuild` (ids restart each time; after the latest rebuild `cam_day` is episodes 1-4 and `cam_night` 5-7). The rebuilt `cam_day` episode with window 21.0-27.52 s (id 4, was 11) has events, bounding boxes and track class summaries identical to the stored snapshot; only the ids differ, so mentions of "episode 11" above mean that content. The two reports on it were lost with that database; their statements survive in the fixture and the token, latency and cost figures only in this README.
- `docker-compose.yml` is **untested**: no Docker daemon was available in the dev environment. The Alembic migration was verified (up, down, up) against Postgres 16 from Homebrew instead. The dev database is the Homebrew cluster in `.local/pgdata`, not Docker.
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
