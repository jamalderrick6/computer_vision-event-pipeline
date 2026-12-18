"""initial schema (all tables)

Revision ID: 0001
"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "cameras",
        sa.Column("id", sa.String, primary_key=True),
        sa.Column("name", sa.String),
        sa.Column("start_time", sa.DateTime(timezone=True)),
        sa.Column("config", JSONB),
    )
    op.create_table(
        "events",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("camera_id", sa.String, sa.ForeignKey("cameras.id"), nullable=False),
        sa.Column("kind", sa.String, nullable=False),
        sa.Column("rule_name", sa.String),
        sa.Column("video_time_seconds", sa.Float, nullable=False),
        sa.Column("wall_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("track_id", sa.Integer),
        sa.Column("class", sa.String, nullable=False),
        sa.Column("confidence", sa.Float),
        sa.Column("bbox", JSONB, nullable=False),
        sa.Column("clip_ref", JSONB, nullable=False),
        sa.CheckConstraint(
            "kind in ('track_seen','first_seen','last_seen','line_crossing','zone_entry')",
            name="ck_events_kind",
        ),
    )
    op.create_index("ix_events_camera_id", "events", ["camera_id"])
    op.create_index("ix_events_camera_time", "events", ["camera_id", "video_time_seconds"])
    op.create_table(
        "incidents",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("camera_id", sa.String, sa.ForeignKey("cameras.id"), nullable=False),
        sa.Column("trigger_name", sa.String, nullable=False),
        sa.Column("trigger_type", sa.String, nullable=False),
        sa.Column("window_start_s", sa.Float, nullable=False),
        sa.Column("window_end_s", sa.Float, nullable=False),
        sa.Column("wall_start", sa.DateTime(timezone=True)),
        sa.Column("wall_end", sa.DateTime(timezone=True)),
        sa.Column("clip_ref", JSONB),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_incidents_camera_id", "incidents", ["camera_id"])
    op.create_table(
        "incident_events",
        sa.Column("incident_id", sa.BigInteger, sa.ForeignKey("incidents.id"), primary_key=True),
        sa.Column("event_id", sa.BigInteger, sa.ForeignKey("events.id"), primary_key=True),
    )
    op.create_table(
        "reports",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("incident_id", sa.BigInteger, sa.ForeignKey("incidents.id"), nullable=False),
        sa.Column("version", sa.Integer),
        sa.Column("status", sa.String, nullable=False, server_default="draft"),
        sa.Column("model", sa.String),
        sa.Column("prompt_version", sa.String),
        sa.Column("raw_output", JSONB),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.Column("decided_by", sa.String),
        sa.CheckConstraint(
            "status in ('draft','checked','approved','rejected')", name="ck_reports_status"
        ),
    )
    op.create_index("ix_reports_incident_id", "reports", ["incident_id"])
    op.create_table(
        "report_statements",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("report_id", sa.BigInteger, sa.ForeignKey("reports.id"), nullable=False),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("event_ids", JSONB, nullable=False),
        sa.Column("check_status", sa.String),
        sa.Column("check_reason", sa.Text),
        sa.Column("edited_by_operator", sa.Boolean, nullable=False, server_default=sa.false()),
    )
    op.create_index("ix_report_statements_report_id", "report_statements", ["report_id"])
    op.create_table(
        "audit_log",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("ts", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("actor", sa.String, nullable=False),
        sa.Column("action", sa.String, nullable=False),
        sa.Column("object_type", sa.String),
        sa.Column("object_id", sa.String),
        sa.Column("before", JSONB),
        sa.Column("after", JSONB),
        sa.Column("prev_hash", sa.String),
        sa.Column("row_hash", sa.String),
    )


def downgrade() -> None:
    for t in (
        "audit_log",
        "report_statements",
        "reports",
        "incident_events",
        "incidents",
        "events",
        "cameras",
    ):
        op.drop_table(t)
