#!/usr/bin/env bash
# Dev Postgres 16 in a durable, git-ignored folder inside the project (.local/pgdata).
#
#   scripts/devdb.sh init|start|stop|status|url|env|rebuild      (also: make db-start, ...)
#
# PORT: 5433 (override with PIPELINE_PGPORT). 5432 is deliberately NOT used: on this machine it
# belongs to another service, and this script never starts, stops or connects to anything there.
# It only ever touches the cluster in .local/pgdata. Trust auth on 127.0.0.1, user "pipeline",
# databases pipeline_dev (the app) and pipeline_test (the destructive integration test).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL="$ROOT/.local"
PGDATA="$LOCAL/pgdata"
LOG="$LOCAL/postgres.log"
PORT="${PIPELINE_PGPORT:-5433}"
DB=pipeline_dev
TESTDB=pipeline_test
PGUSER_=pipeline
URL="postgresql+psycopg://$PGUSER_@127.0.0.1:$PORT/$DB"
export LC_ALL="${LC_ALL:-en_US.UTF-8}"

# cameras: id | start time of the clip (wall clock) | video file. Triggers: config/triggers.yaml.
CAMERAS=(
  "cam_day|2026-12-19T09:00:00+03:00|data/videos/day_clip.mp4"
  "cam_night|2026-12-19T21:00:00+03:00|data/videos/night_clip.mp4"
)

if [ -z "${PGBIN:-}" ]; then
  PGBIN="$(brew --prefix postgresql@16 2>/dev/null || true)/bin"
  [ -x "$PGBIN/pg_ctl" ] || PGBIN="$(dirname "$(command -v pg_ctl 2>/dev/null || echo /nonexistent/pg_ctl)")"
fi
[ -x "$PGBIN/pg_ctl" ] || { echo "error: PostgreSQL 16 not found (brew install postgresql@16, or set PGBIN)"; exit 1; }

running() { "$PGBIN/pg_ctl" -D "$PGDATA" status >/dev/null 2>&1; }
psql_() { "$PGBIN/psql" -h 127.0.0.1 -p "$PORT" -U "$PGUSER_" -d postgres -v ON_ERROR_STOP=1 "$@"; }

cmd_init() {
  mkdir -p "$LOCAL"
  if [ ! -f "$PGDATA/PG_VERSION" ]; then
    echo "creating cluster in $PGDATA"
    "$PGBIN/initdb" -D "$PGDATA" -U "$PGUSER_" --auth=trust -E UTF8 >/dev/null
  fi
}

cmd_start() {
  cmd_init
  if running; then
    echo "postgres already running (port $PORT, $PGDATA)"
  else
    if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      echo "error: port $PORT is in use by another process; set PIPELINE_PGPORT to a free port"
      exit 1
    fi
    "$PGBIN/pg_ctl" -D "$PGDATA" -o "-p $PORT -k $LOCAL -c listen_addresses=127.0.0.1" \
      -l "$LOG" -w start >/dev/null
    echo "postgres started: port $PORT, data $PGDATA, log $LOG"
  fi
  for d in "$DB" "$TESTDB"; do
    if [ "$(psql_ -tAc "select 1 from pg_database where datname='$d'")" != "1" ]; then
      psql_ -qc "create database $d"
      echo "created database $d"
    fi
  done
}

cmd_stop() {
  if running; then "$PGBIN/pg_ctl" -D "$PGDATA" stop -m fast >/dev/null && echo "postgres stopped"
  else echo "postgres (this project's cluster) is not running"; fi
}

cmd_status() {
  if running; then echo "running: port $PORT, data $PGDATA"; else echo "stopped (data $PGDATA)"; fi
}

cmd_rebuild() {
  cd "$ROOT"
  [ -f models/yolo11n.pt ] || { echo "error: models/yolo11n.pt missing (see README Setup)"; exit 1; }
  for c in "${CAMERAS[@]}"; do
    f="${c##*|}"; [ -f "$f" ] || { echo "error: $f missing (see README Data)"; exit 1; }
  done
  cmd_start
  echo "== recreating $DB"
  psql_ -qc "drop database if exists $DB with (force)"
  psql_ -qc "create database $DB"
  export DATABASE_URL="$URL"
  uv run alembic upgrade head
  for c in "${CAMERAS[@]}"; do
    IFS='|' read -r id start video <<<"$c"
    echo "== $id"
    uv run python -m pipeline.cameras register --id "$id" --start-time "$start"
    uv run python -m pipeline.ingest --video "$video" --camera-id "$id" --vid-stride 2
    uv run python -m pipeline.incidents build --camera-id "$id"
  done
  echo "== done; episodes:"
  uv run python -m pipeline.incidents list
}

case "${1:-}" in
  init) cmd_init ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  url) echo "$URL" ;;
  env) echo "export DATABASE_URL=$URL" ;;
  rebuild) cmd_rebuild ;;
  *) echo "usage: $0 init|start|stop|status|url|env|rebuild"; exit 2 ;;
esac
