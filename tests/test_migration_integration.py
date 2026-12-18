"""Needs a throwaway Postgres: TEST_DATABASE_URL=... uv run pytest -m integration"""

import os

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from alembic import command

pytestmark = pytest.mark.integration

# Destructive (drops schema public), so it only runs against an explicitly named test database.
TEST_URL = os.environ.get("TEST_DATABASE_URL")

EXPECTED = {
    "cameras",
    "events",
    "incidents",
    "incident_events",
    "reports",
    "report_statements",
    "audit_log",
}


@pytest.mark.skipif(not TEST_URL, reason="set TEST_DATABASE_URL to a throwaway database")
def test_migration_creates_tables(monkeypatch):
    monkeypatch.setattr("pipeline.config.DATABASE_URL", TEST_URL)
    engine = create_engine(TEST_URL)
    with engine.begin() as c:
        c.execute(text("drop schema public cascade; create schema public"))
    cfg = Config("alembic.ini")
    cfg.attributes["url"] = TEST_URL
    command.upgrade(cfg, "head")
    assert EXPECTED <= set(inspect(engine).get_table_names())
    command.downgrade(cfg, "base")
    assert not (EXPECTED & set(inspect(engine).get_table_names()))
    command.upgrade(cfg, "head")
