"""SQLAlchemy 2 models. JSON columns are JSONB on Postgres, plain JSON elsewhere (tests)."""

from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSONType = JSON().with_variant(JSONB(), "postgresql")
# SQLite only auto-increments INTEGER PRIMARY KEY, so use BigInteger with an Integer variant.
PK = BigInteger().with_variant(Integer(), "sqlite")

EVENT_KINDS = ("track_seen", "first_seen", "last_seen", "line_crossing", "zone_entry")
# "failed" = the writer's output was rejected on every attempt (no statements); "rejected" is an
# operator decision.
REPORT_STATUSES = ("draft", "checked", "approved", "rejected", "failed")


class Base(DeclarativeBase):
    pass


class Camera(Base):
    __tablename__ = "cameras"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str | None] = mapped_column(String)
    start_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    config: Mapped[dict | None] = mapped_column(JSONType)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (
        CheckConstraint(
            "kind in ('track_seen','first_seen','last_seen','line_crossing','zone_entry')",
            name="ck_events_kind",
        ),
    )
    id: Mapped[int] = mapped_column(PK, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True)
    kind: Mapped[str] = mapped_column(String)
    rule_name: Mapped[str | None] = mapped_column(String)
    video_time_seconds: Mapped[float] = mapped_column(Float)
    wall_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    track_id: Mapped[int | None] = mapped_column(Integer)
    cls: Mapped[str] = mapped_column("class", String)
    confidence: Mapped[float | None] = mapped_column(Float)
    bbox: Mapped[list] = mapped_column(JSONType)  # [x1, y1, x2, y2] pixels
    clip_ref: Mapped[dict] = mapped_column(JSONType)  # {path, start_s, end_s}; never video bytes


class Incident(Base):
    __tablename__ = "incidents"
    id: Mapped[int] = mapped_column(PK, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True)
    trigger_name: Mapped[str] = mapped_column(String)
    trigger_type: Mapped[str] = mapped_column(String)
    window_start_s: Mapped[float] = mapped_column(Float)
    window_end_s: Mapped[float] = mapped_column(Float)
    wall_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    wall_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    clip_ref: Mapped[dict | None] = mapped_column(JSONType)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class IncidentEvent(Base):
    __tablename__ = "incident_events"
    incident_id: Mapped[int] = mapped_column(ForeignKey("incidents.id"), primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), primary_key=True)


class Report(Base):
    __tablename__ = "reports"
    __table_args__ = (
        CheckConstraint(
            "status in ('draft','checked','approved','rejected','failed')", name="ck_reports_status"
        ),
    )
    id: Mapped[int] = mapped_column(PK, primary_key=True, autoincrement=True)
    incident_id: Mapped[int] = mapped_column(ForeignKey("incidents.id"), index=True)
    version: Mapped[int | None] = mapped_column(Integer)  # set on approval (Phase 5)
    status: Mapped[str] = mapped_column(String, default="draft")
    model: Mapped[str | None] = mapped_column(String)
    prompt_version: Mapped[str | None] = mapped_column(String)
    raw_output: Mapped[dict | None] = mapped_column(JSONType)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decided_by: Mapped[str | None] = mapped_column(String)


class ReportStatement(Base):
    __tablename__ = "report_statements"
    id: Mapped[int] = mapped_column(PK, primary_key=True, autoincrement=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("reports.id"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    event_ids: Mapped[list] = mapped_column(JSONType)  # JSON list of ints (no FK enforcement)
    # writer-v3: aggregate keys ("agg:direction:right_frame") the statement cites; the checker
    # resolves each to the member events of that aggregate. [] for writer-v1/v2 statements.
    aggregate_keys: Mapped[list] = mapped_column(JSONType, default=list, server_default="[]")
    check_status: Mapped[str | None] = mapped_column(String)  # supported/unsupported/uncertain
    check_reason: Mapped[str | None] = mapped_column(Text)
    edited_by_operator: Mapped[bool] = mapped_column(Boolean, default=False)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(PK, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    actor: Mapped[str] = mapped_column(String)
    action: Mapped[str] = mapped_column(String)
    object_type: Mapped[str | None] = mapped_column(String)
    object_id: Mapped[str | None] = mapped_column(String)
    before: Mapped[dict | None] = mapped_column(JSONType)
    after: Mapped[dict | None] = mapped_column(JSONType)
    prev_hash: Mapped[str | None] = mapped_column(String)  # filled in Phase 5
    row_hash: Mapped[str | None] = mapped_column(String)
