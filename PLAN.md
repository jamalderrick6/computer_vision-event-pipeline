# incident-report-pipeline: PLAN

Prototype of: video -> events -> episodes -> cited LLM draft -> claim check -> operator approval -> audit log.
Prototype only. No model training. No identity or face features. Every number published afterwards must come from a recorded run (see "Metrics policy").

## Environment findings (checked 2026-12-17)

| Item | State | Consequence |
|---|---|---|
| Python | system default is 3.14.6 | Use `uv` (installed) to create a 3.11 venv. Ultralytics/torch wheels for 3.14 are not something I want to bet on. |
| ffmpeg | **not installed** | Need `brew install ffmpeg` (about 100 MB of Homebrew packages). I will ask before running it. |
| Docker | 29.4.1 present | Postgres 16 via docker-compose. |
| Git | directory is not a repo | Phase 0 runs `git init` and creates branch `build`. No remote, no push. |

## Open items (need your input)

1. (Resolved: Phases 4-7 supplied by user.) **Earlier: message ended mid-Phase 3.** I have Phases 1 to 3 in full. The intro also names claim check, operator approval and audit log. I have **assumed** Phases 4 to 6 below. Please correct them, or paste the rest of your spec.
2. **Weights download.** Ultralytics fetches `yolo11n.pt` (about 5.4 MB, AGPL-3.0) on first use. This is a download, so I will give you the exact URL and licence when we reach Phase 1 and wait for a yes. AGPL matters if you ever deploy this as a service. Fine for a prototype, and I will note it in the README.
3. **Videos.** You place them in `data/videos/`. I will not download any. Until then, tests use a generated synthetic fixture (a moving rectangle drawn with OpenCV, a few KB, generated at test time, not committed).
4. **Anthropic model.** The writer will default to a configurable model ID set through an env var (`REPORT_MODEL`). Tests use `FakeLLM` only. Real runs need `ANTHROPIC_API_KEY` in your shell. I never write it to a file.

## Phases (one commit each, on branch `build`)

### Phase 0: scaffold
`git init`, branch `build`, `.gitignore` (videos, weights `*.pt`, `.env`, `data/clips/`, venv), `pyproject.toml` (uv, Python 3.11), ruff config, pytest config, package skeleton `pipeline/`, empty README with a "Known limits" section.
Acceptance: `ruff check` and `pytest` run clean on the empty skeleton.

### Phase 1: events
- `docker-compose.yml` (Postgres 16, port 5432, volume, healthcheck).
- Alembic migration for `cameras`, `events`, `incidents`, `reports`, `report_statements`, `audit_log`.
- `python -m pipeline.ingest --video PATH --camera-id cam1 --start-time ISO8601`: YOLO plus ByteTrack (`model.track(..., tracker="bytetrack.yaml", persist=True)`), writes:
  - one `track_seen` event per track per second (first detection in each 1 s bucket),
  - `first_seen` and `last_seen` events per track,
  - `line_crossing` and `zone_entry` events (frame time, track id, rule name), evaluated on **per-frame** boxes during ingest using rules from `config/triggers.yaml` (decision moved here from Phase 2; avoids the one-per-second gap without storing every frame).
- `Detector` protocol so tests inject a stub.
- Acceptance: tiny generated fixture video plus stub detector fills `events` with the expected rows (test asserts exact counts). Real YOLO run on one of your videos is a manual step, and I report the actual event count.

### Phase 2: episode assembly (stored in the `incidents` table)
- `config/triggers.yaml`: per camera, a `line_crossing` rule (two points, direction optional, class filter) and a `zone_entry` rule (polygon, class filter). Window `before_s` and `after_s`.
- Incident assembly reads the `line_crossing` / `zone_entry` events written at ingest. A trigger event creates an `incident` with `window_start` and `window_end`. Duplicate triggers within one window merge.
- ffmpeg clip extraction per incident. `clip_ref` stores path plus start and end seconds only.
- CLI `python -m pipeline.incidents list|build`.
- Acceptance: unit tests on synthetic events give the expected incidents (crossing, no crossing, entry, merge case). CLI lists them.

### Phase 3: cited report draft
- `LLMClient` interface, `AnthropicLLM` (key from env only), `FakeLLM`.
- Terminology: the unit is an **episode** (table name stays `incidents`); the two clips contain no real incidents, only ordinary traffic. The writer and the operator UI say "episode".
- Writer input: structured events for one episode only (JSON), plus each track's class state (`stable` / `class_uncertain` / `insufficient_observations`) and image-axis direction. Never frames, never video, no pixel geometry.
- The writer must say "a vehicle" for any non-stable track, and report counts, directions, class mix and time spans only from the events.
- Output: strict JSON list of `{text, event_ids}`. Parse failure, empty list, a statement with empty `event_ids`, or `event_ids` not in the incident's event set all cause rejection. Bounded retry (2), and every attempt is logged.
- Persist `reports` and `report_statements` with status `draft`.
- Acceptance: FakeLLM tests for valid output, malformed JSON, missing ids, unknown ids.

### Phase 4: claim check
Deterministic checks first. Each statement is `supported`, `unsupported` or `uncertain`, with a reason. An optional LLM check is off by default and labelled non-deterministic.
A class statement about any non-stable track (`class_uncertain` or `insufficient_observations`) is `uncertain`, and the reason is shown to the operator.

Status: deterministic check built (`pipeline/claimcheck.py`); counts, class, direction, time, rule and wording checks; the optional LLM check can only downgrade.

### Phase 5: operator and audit
Operator can edit, remove or approve. Flagged statements block approval until resolved. Approval locks the report as an immutable, numbered version. `audit_log` is append-only: a DB trigger blocks UPDATE and DELETE, and each row stores the hash of the previous row. Logs who did what, model, prompt version, event ids used, every edit. Tests prove updates and deletes fail and a tampered chain is detected.

### Phase 6: evaluation harness
`eval/labels.json` (hand-labelled incidents; schema plus 3 examples). `python -m eval.run` computes from real runs only: identity switches per labelled incident, unsupported-statement rate before the operator sees the draft, operator edit rate, latency per stage, LLM cost per incident from API token usage. Writes `eval/results.md`. Missing labels: prints what is missing, invents nothing. **Every table is split by camera: `cam_day` and `cam_night` are reported separately, never pooled** (night is a hard case).

### Phase 7: README and demo
Mermaid architecture diagram, setup, evaluation table copied from `eval/results.md`, Known limits, `make demo`. Ends with the commands to reproduce results.

## Data model

```
cameras(id pk text, name, start_time timestamptz, config jsonb)
events(id pk, camera_id fk, video_time_seconds float, wall_time timestamptz,
       track_id int, class text, confidence float, bbox jsonb[x1,y1,x2,y2],
       kind text check in (track_seen, first_seen, last_seen),
       clip_ref jsonb{path, start_s, end_s})        -- no video bytes
incidents(id pk, camera_id fk, trigger_name, trigger_type, window_start_s, window_end_s,
          wall_start, wall_end, clip_ref jsonb, created_at)
incident_events(incident_id fk, event_id fk)        -- events inside the window
reports(id pk, incident_id fk, status check in (draft, checked, approved, rejected),
        model text, prompt_version text, raw_output jsonb, created_at, decided_at, decided_by)
report_statements(id pk, report_id fk, position int, text, event_ids int[],
                  check_status, check_reason, edited_by_operator bool)
audit_log(id pk, ts, actor, action, object_type, object_id, before jsonb, after jsonb)  -- append-only
```
Note: the spec lists six tables. `incident_events` is a seventh join table I am adding so incident-to-event membership is queryable and auditable. Tell me if you would rather keep exactly six, and I will use an `event_ids` array on `incidents` instead.

`event_ids int[]` has no FK enforcement in Postgres. The claim check enforces membership in application code, and a test covers it.

## Risks

| Risk | Mitigation |
|---|---|
| Pretrained small model misses or misclassifies objects, and ID switches in ByteTrack break tracks | Report as Known limits. I make no accuracy claim without labelled ground truth. If you want a number, you label a short segment and I compute it, otherwise I report counts only. |
| LLM invents details not in events (even with cited ids) | Claim check, closed event set, strict JSON, and the operator gate. The check is a filter, not proof of truth, and the README says so. |
| One event per second misses short crossings | Rules are evaluated on per-frame boxes at ingest (Phase 1). |
| Events say what the detector saw, not what happened. The report can only describe "a person track entered zone A", not intent or identity | Writer prompt forbids inference beyond events. This goes in the README. |
| AGPL licence of Ultralytics | Disclosed. Prototype only. |
| Footage rights and privacy | You supply footage you own or that is licensed for reuse. No face or identity features. I note the licence of each video in the README (you tell me the source). |
| Secrets | Key via env only. `.gitignore` for `.env`, weights and videos. A pre-commit check in my routine: `git diff --cached` scanned for `sk-ant` before each commit. |
| Python 3.11 vs system 3.14 | uv-managed venv. |
| Docker Postgres not running or port clash | Healthcheck and a clear error. Tests that need Postgres are marked `integration`. Unit tests use SQLite or pure functions where possible. |

## Metrics policy
Only quantities computed by code in a recorded run go into the README or `docs/run-*.md`, with the command and date that produced them. Anything I could not measure, such as detection accuracy, is stated as not measured. Failures go under "Known limits".

## Stack deviations
None so far. One flagged: Python 3.11 via uv rather than the system 3.14, for wheel compatibility.

## What I will do after your go-ahead
1. Ask permission to `brew install ffmpeg`.
2. Phase 0 and then Phase 1, showing test and lint output after each, and pausing at the weights download for your OK.
