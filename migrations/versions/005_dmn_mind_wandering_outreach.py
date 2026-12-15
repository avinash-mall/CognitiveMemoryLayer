"""DMN idle mind-wandering, prospective triggers, outreach queue, and worker leases.

Revision ID: 005
Revises: 004
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "005"
down_revision = "004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "dmn_state",
        sa.Column("tenant_id", sa.String(255), primary_key=True, nullable=False),
        sa.Column("write_seq", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_explored_seq", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_cycle_at", sa.DateTime(), nullable=True),
        sa.Column("tokens_used_hour", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("hour_window_started_at", sa.DateTime(), nullable=True),
        sa.Column("cycles_completed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("preemptions_count", sa.Integer(), nullable=False, server_default="0"),
    )

    op.create_table(
        "dmn_sampled_pairs",
        sa.Column("tenant_id", sa.String(255), primary_key=True, nullable=False),
        sa.Column("pair_hash", sa.String(64), primary_key=True, nullable=False),
        sa.Column("verdict", sa.String(64), nullable=False, server_default="none"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index(
        "ix_dmn_sampled_pairs_tenant_created",
        "dmn_sampled_pairs",
        ["tenant_id", "created_at"],
    )

    op.create_table(
        "dmn_prospective_triggers",
        sa.Column("memory_id", sa.String(64), primary_key=True, nullable=False),
        sa.Column("tenant_id", sa.String(255), nullable=False),
        sa.Column("namespace", sa.String(255), nullable=True),
        sa.Column("condition_cue", sa.Text(), nullable=False),
        sa.Column("insight_summary", sa.Text(), nullable=False),
        sa.Column("state", sa.String(32), nullable=False, server_default="armed"),
        sa.Column("fire_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_fires", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("cooldown_until", sa.DateTime(), nullable=True),
        sa.Column("expires_at", sa.DateTime(), nullable=True),
        sa.Column("evidence_ids", postgresql.JSON(), nullable=False, server_default="[]"),
        sa.Column("last_fired_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index(
        "ix_dmn_prospective_triggers_tenant_id",
        "dmn_prospective_triggers",
        ["tenant_id"],
    )
    op.create_index(
        "ix_dmn_prospective_tenant_state",
        "dmn_prospective_triggers",
        ["tenant_id", "state"],
    )

    op.create_table(
        "dmn_outreach_queue",
        sa.Column("id", sa.String(64), primary_key=True, nullable=False),
        sa.Column("tenant_id", sa.String(255), nullable=False),
        sa.Column("namespace", sa.String(255), nullable=True),
        sa.Column("dedup_key", sa.String(64), nullable=False),
        sa.Column("trigger_memory_id", sa.String(64), nullable=True),
        sa.Column("insight_type", sa.String(64), nullable=False),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("urgency", sa.String(32), nullable=False, server_default="high"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0.8"),
        sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("evidence_ids", postgresql.JSON(), nullable=False, server_default="[]"),
        sa.Column("feedback_note", sa.Text(), nullable=True),
        sa.Column("snooze_until", sa.DateTime(), nullable=True),
        sa.Column("webhook_delivered_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("acked_at", sa.DateTime(), nullable=True),
        sa.UniqueConstraint("tenant_id", "dedup_key", name="uq_dmn_outreach_tenant_dedup"),
    )
    op.create_index(
        "ix_dmn_outreach_queue_tenant_id",
        "dmn_outreach_queue",
        ["tenant_id"],
    )
    op.create_index(
        "ix_dmn_outreach_tenant_status",
        "dmn_outreach_queue",
        ["tenant_id", "status"],
    )

    op.create_table(
        "dmn_worker_leases",
        sa.Column("lease_key", sa.String(255), primary_key=True, nullable=False),
        sa.Column("worker_id", sa.String(255), nullable=False),
        sa.Column("lease_epoch", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("acquired_at", sa.DateTime(), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("dmn_worker_leases")
    op.drop_index("ix_dmn_outreach_tenant_status", table_name="dmn_outreach_queue")
    op.drop_index("ix_dmn_outreach_queue_tenant_id", table_name="dmn_outreach_queue")
    op.drop_table("dmn_outreach_queue")
    op.drop_index("ix_dmn_prospective_tenant_state", table_name="dmn_prospective_triggers")
    op.drop_index("ix_dmn_prospective_triggers_tenant_id", table_name="dmn_prospective_triggers")
    op.drop_table("dmn_prospective_triggers")
    op.drop_index("ix_dmn_sampled_pairs_tenant_created", table_name="dmn_sampled_pairs")
    op.drop_table("dmn_sampled_pairs")
    op.drop_table("dmn_state")
