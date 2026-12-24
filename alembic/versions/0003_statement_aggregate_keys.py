"""report_statements.aggregate_keys: aggregate keys a writer-v3 statement cites

Revision ID: 0003
"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "report_statements",
        sa.Column("aggregate_keys", JSONB, nullable=False, server_default="[]"),
    )


def downgrade() -> None:
    op.drop_column("report_statements", "aggregate_keys")
