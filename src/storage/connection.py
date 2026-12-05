"""Database connection manager for PostgreSQL, Neo4j, and Redis."""

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse
from weakref import WeakKeyDictionary

import redis.asyncio as redis
import structlog
from neo4j import AsyncDriver, AsyncGraphDatabase
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from ..core.config import ensure_asyncpg_url, get_settings

_logger = structlog.get_logger(__name__)

# Pool sizing: max persistent connections and extra under peak load.
# The budget is PER PROCESS, so it must shrink as uvicorn workers grow: postgres
# ships max_connections=100, and a flat 40+20 per worker means two workers can
# already exceed it under load (and the startup pre-warm in app.py made 3+
# workers die with "Application startup failed" before serving a request).
_PG_TOTAL_POOL_BUDGET = 40
_PG_TOTAL_OVERFLOW_BUDGET = 20


def pg_pool_sizes() -> tuple[int, int]:
    """(pool_size, max_overflow) for THIS process, scaled by UVICORN_WORKERS."""
    try:
        workers = max(1, int(os.environ.get("UVICORN_WORKERS", "1")))
    except ValueError:
        workers = 1
    return (
        max(5, _PG_TOTAL_POOL_BUDGET // workers),
        max(2, _PG_TOTAL_OVERFLOW_BUDGET // workers),
    )


def _neo4j_host_allows_empty_password(url: str) -> bool:
    host = str(urlparse(url).hostname or "").strip().lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _attach_pool_metrics(engine: AsyncEngine) -> None:
    """Attach SQLAlchemy pool checkout/checkin metrics listeners."""
    try:
        from sqlalchemy import event

        from ..utils.metrics import (
            DB_POOL_CHECKED_OUT,
            DB_POOL_CHECKINS_TOTAL,
            DB_POOL_CHECKOUTS_TOTAL,
            DB_POOL_INVALIDATIONS_TOTAL,
        )
    except Exception:
        return

    @event.listens_for(engine.sync_engine, "checkout")
    def _on_checkout(*_args, **_kwargs) -> None:
        DB_POOL_CHECKOUTS_TOTAL.inc()
        DB_POOL_CHECKED_OUT.inc()

    @event.listens_for(engine.sync_engine, "checkin")
    def _on_checkin(*_args, **_kwargs) -> None:
        DB_POOL_CHECKINS_TOTAL.inc()
        DB_POOL_CHECKED_OUT.dec()

    @event.listens_for(engine.sync_engine, "invalidate")
    def _on_invalidate(*_args, **_kwargs) -> None:
        DB_POOL_INVALIDATIONS_TOTAL.inc()


_ENGINE_DEFAULT_EF_SEARCH: WeakKeyDictionary[Any, int] = WeakKeyDictionary()


def get_engine_default_ef_search(bind: Any) -> int | None:
    """Return session-level default HNSW ef_search configured on an engine, if any."""
    if bind is None:
        return None
    sync_eng = getattr(bind, "sync_engine", bind)
    try:
        return _ENGINE_DEFAULT_EF_SEARCH.get(sync_eng)
    except TypeError:
        return None


def _attach_pgvector_session_defaults(engine: AsyncEngine, ef_search: int) -> None:
    """Set default HNSW ef_search on new physical PG connections to skip per-query SET LOCAL."""
    try:
        from sqlalchemy import event
    except Exception:
        return

    ef_val = int(ef_search)

    @event.listens_for(engine.sync_engine, "connect")
    def _on_connect(dbapi_connection, _connection_record) -> None:
        cur = dbapi_connection.cursor()
        try:
            cur.execute(f"SET hnsw.ef_search = {ef_val}")
        except Exception:
            pass
        try:
            cur.execute("SET hnsw.iterative_scan = 'relaxed_order'")
        except Exception:
            pass
        finally:
            cur.close()

    _ENGINE_DEFAULT_EF_SEARCH[engine.sync_engine] = ef_val


class DatabaseManager:
    """Manager for database connections (explicit lifecycle)."""

    pg_engine: AsyncEngine | None
    pg_session_factory: async_sessionmaker[AsyncSession] | None
    neo4j_driver: AsyncDriver | None
    redis: Any

    @classmethod
    async def create(cls) -> "DatabaseManager":
        """Async factory that guarantees clean rollback on partial failure."""
        instance = cls()
        try:
            instance._init_connections()
        except Exception:
            await instance.close()
            raise
        return instance

    def _init_connections(self) -> None:
        """Synchronous connection setup (engines, drivers, pools)."""
        settings = get_settings()
        db = settings.database
        _pool_size, _max_overflow = pg_pool_sizes()
        self.pg_engine = create_async_engine(
            ensure_asyncpg_url(db.postgres_url),
            pool_size=_pool_size,
            max_overflow=_max_overflow,
            pool_pre_ping=True,
        )
        _attach_pool_metrics(self.pg_engine)
        if settings.features.hnsw_ef_search_tuning:
            _attach_pgvector_session_defaults(self.pg_engine, settings.retrieval.hnsw_ef_search)
        self.pg_session_factory = async_sessionmaker(
            self.pg_engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        if not (db.neo4j_password or "").strip() and not _neo4j_host_allows_empty_password(
            db.neo4j_url or ""
        ):
            raise ValueError(
                "Neo4j password is required. Set DATABASE__NEO4J_PASSWORD in environment."
            )
        self.neo4j_driver = AsyncGraphDatabase.driver(
            db.neo4j_url,
            auth=(db.neo4j_user, db.neo4j_password or ""),
        )
        self.redis = redis.from_url(db.redis_url)

    def __init__(self) -> None:
        """Initialize empty handles. Use ``await DatabaseManager.create()``."""
        self.pg_engine = None
        self.pg_session_factory = None
        self.neo4j_driver = None
        self.redis = None

    @asynccontextmanager
    async def pg_session(self) -> AsyncGenerator[AsyncSession, None]:
        if self.pg_session_factory is None:
            raise RuntimeError("DatabaseManager not initialized or PostgreSQL disabled")
        session = self.pg_session_factory()
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    @asynccontextmanager
    async def neo4j_session(self):
        if self.neo4j_driver is None:
            raise RuntimeError("DatabaseManager is closed; cannot create Neo4j session")
        session = self.neo4j_driver.session()
        try:
            yield session
        finally:
            await session.close()

    async def close(self) -> None:
        """Close all database connections safely."""
        if self.pg_engine:
            await self.pg_engine.dispose()
            self.pg_engine = None
            self.pg_session_factory = None
        if self.neo4j_driver:
            await self.neo4j_driver.close()
            self.neo4j_driver = None
        if self.redis:
            await self.redis.aclose()
            self.redis = None
