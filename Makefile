# Dev database: Postgres 16 in .local/pgdata (git-ignored), port 5433 (PIPELINE_PGPORT overrides).
# Port 5432 is never used. See scripts/devdb.sh.
.PHONY: db-init db-start db-stop db-status db-url db-rebuild export lint test mutation label-sheet

db-init:    ; bash scripts/devdb.sh init
db-start:   ; bash scripts/devdb.sh start
db-stop:    ; bash scripts/devdb.sh stop
db-status:  ; bash scripts/devdb.sh status
db-url:     ; @bash scripts/devdb.sh url
# Recreates pipeline_dev from the clips: migrate, register cam_day and cam_night, ingest both
# (--vid-stride 2), build episodes. Leaves Postgres running; run `make db-stop` when done.
db-rebuild: ; bash scripts/devdb.sh rebuild

export:     ; DATABASE_URL=$$(bash scripts/devdb.sh url) uv run python -m pipeline.export --table
lint:       ; uv run ruff check . && uv run ruff format --check .
test:       ; uv run pytest -q

# Synthetic-error suite for the claim check (no database, no network): eval/mutation_results.md
mutation:    ; uv run python -m eval.mutation
# CSV for hand labelling + episode fact sheets in data/exports/ (needs the dev database)
label-sheet: ; DATABASE_URL=$$(bash scripts/devdb.sh url) uv run python -m pipeline.export --label-sheet
