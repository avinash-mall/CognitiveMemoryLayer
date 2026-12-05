"""Multivariate tenant/namespace/status/type planner statistics for pgvector HNSW routing.

Without extended multivariate statistics on ``(tenant_id, namespace, status, type)``,
PostgreSQL assumes independence between ``tenant_id`` and ``namespace`` and severely
underestimates matching row counts on large single-namespace tenants (e.g. 50k+ rows),
causing the query planner to choose a B-tree scan + exact cosine sort over
``ix_memory_embedding_hnsw``.

Revision ID: 004
Revises: 003
"""

from alembic import op

revision = "004"
down_revision = "003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE STATISTICS IF NOT EXISTS stat_memory_tenant_ns_type (dependencies, ndistinct)
        ON tenant_id, namespace, status, type
        FROM memory_records
        """
    )
    op.execute("ANALYZE memory_records")
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_semantic_facts_predicate_trgm
        ON semantic_facts
        USING gin (predicate gin_trgm_ops)
        """
    )
    op.execute("ANALYZE semantic_facts")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_semantic_facts_predicate_trgm")
    op.execute("DROP STATISTICS IF EXISTS stat_memory_tenant_ns_type")
