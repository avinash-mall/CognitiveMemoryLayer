"""Configuration for embedded CML mode. All URLs and model names come from env when not set."""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _env(key: str, default: str = "") -> str:
    return (os.environ.get(key) or "").strip()


class EmbeddedDatabaseConfig(BaseModel):
    """Database configuration for embedded mode."""

    model_config = ConfigDict(populate_by_name=True)

    database_url: str = Field(
        default="sqlite+aiosqlite:///cml_memory.db",
        description="Database URL. Use sqlite+aiosqlite:// for lite mode.",
        alias="postgres_url",  # backward compat with old name
    )
    neo4j_url: str | None = Field(default=None, description="Neo4j bolt URL")
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(default="")
    redis_url: str | None = Field(default=None, description="Redis URL")


def _env_int(key: str, default: int = 0) -> int:
    raw = (os.environ.get(key) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


_VALID_EMBEDDING_PROVIDERS = ("openai", "local", "openai_compatible", "vllm", "ollama", "mock")


def _default_embedding_provider() -> Any:
    prov = _env("EMBEDDING_INTERNAL__PROVIDER")
    if prov in _VALID_EMBEDDING_PROVIDERS:
        return prov
    return "local"


class EmbeddedEmbeddingConfig(BaseModel):
    """Embedding configuration for embedded mode. Read from .env: EMBEDDING_INTERNAL__*."""

    provider: Literal["openai", "local", "openai_compatible", "vllm", "ollama", "mock"] = Field(
        default_factory=_default_embedding_provider
    )
    model: str = Field(
        default="",
        description="Set EMBEDDING_INTERNAL__MODEL or EMBEDDING_INTERNAL__LOCAL_MODEL in .env",
    )
    dimensions: int = Field(default=768, description="Set EMBEDDING_INTERNAL__DIMENSIONS in .env")
    api_key: str | None = Field(default=None)
    base_url: str | None = Field(default=None)

    @model_validator(mode="before")
    @classmethod
    def from_env(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        if "provider" in data and not data.get("provider"):
            data = {k: v for k, v in data.items() if k != "provider"}
        if (not data.get("model") or data.get("model") == "") and _env("EMBEDDING_INTERNAL__MODEL"):
            data = {**data, "model": _env("EMBEDDING_INTERNAL__MODEL")}
        if (not data.get("model") or data.get("model") == "") and _env(
            "EMBEDDING_INTERNAL__LOCAL_MODEL"
        ):
            data = {**data, "model": _env("EMBEDDING_INTERNAL__LOCAL_MODEL")}
        if data.get("base_url") is None and _env("EMBEDDING_INTERNAL__BASE_URL"):
            data = {**data, "base_url": _env("EMBEDDING_INTERNAL__BASE_URL")}
        dims = _env_int("EMBEDDING_INTERNAL__DIMENSIONS")
        if "dimensions" not in data and dims > 0:
            data = {**data, "dimensions": dims}
        return data


class EmbeddedLLMConfig(BaseModel):
    """LLM configuration for embedded mode. Set LLM_INTERNAL__MODEL, LLM_INTERNAL__BASE_URL in .env."""

    provider: Literal[
        "openai", "openai_compatible", "vllm", "ollama", "gemini", "claude", "anthropic", "sglang"
    ] = Field(default="openai")
    model: str = Field(default="", description="Set LLM_INTERNAL__MODEL in .env")
    api_key: str | None = Field(default=None)
    base_url: str | None = Field(default=None)
    extra_body: dict[str, Any] | None = Field(
        default=None,
        description="Extra request body kwargs forwarded to the LLM client (JSON via LLM_INTERNAL__EXTRA_BODY)",
    )

    @model_validator(mode="before")
    @classmethod
    def from_env(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        if (not data.get("model") or data.get("model") == "") and _env("LLM_INTERNAL__MODEL"):
            data = {**data, "model": _env("LLM_INTERNAL__MODEL")}
        if data.get("base_url") is None and _env("LLM_INTERNAL__BASE_URL"):
            data = {**data, "base_url": _env("LLM_INTERNAL__BASE_URL")}
        if not data.get("provider") and _env("LLM_INTERNAL__PROVIDER"):
            data = {**data, "provider": _env("LLM_INTERNAL__PROVIDER")}
        if data.get("api_key") is None and _env("LLM_INTERNAL__API_KEY"):
            data = {**data, "api_key": _env("LLM_INTERNAL__API_KEY")}
        if data.get("extra_body") is None and _env("LLM_INTERNAL__EXTRA_BODY"):
            try:
                parsed = json.loads(_env("LLM_INTERNAL__EXTRA_BODY"))
                if isinstance(parsed, dict):
                    data = {**data, "extra_body": parsed}
            except json.JSONDecodeError:
                pass
        return data


class EmbeddedConfig(BaseModel):
    """Full configuration for embedded CognitiveMemoryLayer."""

    storage_mode: Literal["lite", "standard", "full"] = Field(
        default="lite",
        description="Storage backend complexity level",
    )
    tenant_id: str = Field(default="default")
    database: EmbeddedDatabaseConfig = Field(default_factory=EmbeddedDatabaseConfig)
    embedding: EmbeddedEmbeddingConfig = Field(default_factory=EmbeddedEmbeddingConfig)
    llm: EmbeddedLLMConfig = Field(default_factory=EmbeddedLLMConfig)
    auto_consolidate: bool = Field(
        default=False,
        description="Automatically run consolidation periodically",
    )
    auto_forget: bool = Field(
        default=False,
        description="Automatically run active forgetting periodically",
    )
    auto_dmn: bool = Field(
        default=False,
        description="Run opportunistic idle Default Mode Network (REM consolidation + mind-wandering + outreach) loop automatically in the background.",
    )
    dmn_idle_quiet_seconds: float = Field(
        default=300.0,
        ge=1.0,
        le=86400.0,
        description="Seconds of foreground inactivity before embedded auto_dmn triggers a cycle.",
    )

    @model_validator(mode="before")
    @classmethod
    def _apply_convenience_kwargs(cls, data: object) -> object:
        """Map top-level ``db_path`` and ``embedding_provider`` kwargs into nested configs."""
        if not isinstance(data, dict):
            return data
        updated = dict(data)
        db_path = updated.pop("db_path", None)
        if db_path is not None:
            db_url = (
                "sqlite+aiosqlite:///:memory:"
                if db_path == ":memory:"
                else (db_path if "://" in str(db_path) else f"sqlite+aiosqlite:///{db_path}")
            )
            existing_db = updated.get("database")
            if existing_db is None:
                updated["database"] = {"database_url": db_url}
            elif isinstance(existing_db, dict):
                if "database_url" not in existing_db and "postgres_url" not in existing_db:
                    updated["database"] = {**existing_db, "database_url": db_url}
            elif isinstance(existing_db, EmbeddedDatabaseConfig):
                if "database_url" not in existing_db.model_fields_set:
                    updated["database"] = existing_db.model_copy(update={"database_url": db_url})

        embedding_provider = updated.pop("embedding_provider", None)
        if embedding_provider is not None:
            existing_emb = updated.get("embedding")
            if existing_emb is None:
                updated["embedding"] = {"provider": embedding_provider}
            elif isinstance(existing_emb, dict):
                if "provider" not in existing_emb or not existing_emb["provider"]:
                    updated["embedding"] = {**existing_emb, "provider": embedding_provider}
            elif isinstance(existing_emb, EmbeddedEmbeddingConfig):
                if "provider" not in existing_emb.model_fields_set:
                    updated["embedding"] = existing_emb.model_copy(
                        update={"provider": embedding_provider}
                    )

        return updated
