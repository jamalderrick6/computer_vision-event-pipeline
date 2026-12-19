"""reports.status gains 'failed' (writer output rejected on every attempt)

Revision ID: 0002
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_reports_status", "reports", type_="check")
    op.create_check_constraint(
        "ck_reports_status",
        "reports",
        "status in ('draft','checked','approved','rejected','failed')",
    )


def downgrade() -> None:
    op.execute("update reports set status = 'rejected' where status = 'failed'")
    op.drop_constraint("ck_reports_status", "reports", type_="check")
    op.create_check_constraint(
        "ck_reports_status", "reports", "status in ('draft','checked','approved','rejected')"
    )
