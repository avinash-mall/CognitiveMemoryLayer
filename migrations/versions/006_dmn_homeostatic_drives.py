"""DMN homeostatic drives state and watermarks.

Revision ID: 006
Revises: 005
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "006"
down_revision = "005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dmn_drives",
        sa.Column("tenant_id", sa.String(255), primary_key=True, nullable=False),
        sa.Column("epistemic_uncertainty", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("unconsolidated_load", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("goal_urgency", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("social_inhibition", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("last_consolidated_seq", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("open_goal_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("open_goals_anchor_at", sa.DateTime(), nullable=True),
        sa.Column("addressed_conflict_ids", postgresql.JSON(), nullable=False, server_default="[]"),
        sa.Column(
            "prepared_goal_watermarks", postgresql.JSON(), nullable=False, server_default="{}"
        ),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_dmn_drives_updated_at", "dmn_drives", ["updated_at"])


def downgrade() -> None:
    op.drop_index("ix_dmn_drives_updated_at", table_name="dmn_drives")
    op.drop_table("dmn_drives")
