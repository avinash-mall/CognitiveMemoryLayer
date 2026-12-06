#!/usr/bin/env python3
"""Live paired A/B/C evaluation of Extrinsic RAG vs. ActiveCML on LoCoMo-Plus & LongMemEval-V2.

Supports two execution modes:
1. ``--ultra-light`` (default): Zero-PyTorch (<220 MB RSS) direct PostgreSQL BM25 + semantic_facts
   + CML ``MemoryPacketBuilder`` + ``CA1RealityMonitor`` + ``IntrinsicController`` retrieval
   paired against the live ``basalt`` ``qwen4-35b-a3b`` serving engine on ``127.0.0.1:8000``.
   Guaranteed ``"torch" not in sys.modules`` so host RAM pressure stays negligible even when
   ``basalt`` + Neo4j occupy >24 GiB RAM.
2. ``--full-server``: Boots CML's full FastAPI app (``src.api.app.create_app()``) on a free port.

Outputs:
    evaluation/outputs/active_cml_ab/live_benchmarks_ab_summary.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import importlib.util
import json
import mimetypes
import os
import re
import resource
import socket
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_CML_SRC = REPO_ROOT / "packages" / "py-cml" / "src"
LOCOMO_PLUS_DIR = REPO_ROOT / "evaluation" / "locomo_plus"
LME_V2_ROOT = REPO_ROOT / "evaluation" / "longmemeval_v2"

for _p in (REPO_ROOT, PY_CML_SRC, LOCOMO_PLUS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BASALT_BASE_URL = "http://127.0.0.1:8000/v1"
BASALT_MODEL = "qwen4-35b-a3b"
DEFAULT_OUTPUT_PATH = (
    REPO_ROOT / "evaluation" / "outputs" / "active_cml_ab" / "live_benchmarks_ab_summary.json"
)

DOMAIN_SYSTEM_PROMPTS: dict[str, str] = {
    "web": (
        "You are an experienced colleague in a web browsing environment that has "
        "a customized magento-based shopping website, a customized magento-based "
        "shopping admin cms website, as well as a customized forum website based "
        "on reddit/postmill. Answer based on your memory of the environment. "
        "If you do not know the answer, output exactly \\boxed{UNKNOWN}. "
        "Do not guess. Never attempt to guess an answer if you are not sure. "
        "If you believe the question's construction/premise is wrong, provide an "
        "explanation in \\boxed{} explaining why the question is flawed."
    ),
    "enterprise": (
        "You are an experienced colleague working in a customized ServiceNow "
        "environment. Answer based on your memory of the environment. "
        "If you do not know the answer, output exactly \\boxed{UNKNOWN}. "
        "Do not guess. Never attempt to guess an answer if you are not sure. "
        "If you believe the question's construction/premise is wrong, provide an "
        "explanation in \\boxed{} explaining why the question is flawed."
    ),
}
LLM_EVAL_FUNCTIONS = frozenset({"llm_abstention_checker", "llm_gotchas_checker"})

_QUERY_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "did",
        "does",
        "was",
        "were",
        "are",
        "has",
        "have",
        "had",
        "been",
        "being",
        "into",
        "about",
        "after",
        "before",
        "during",
        "between",
        "through",
        "under",
        "over",
        "would",
        "could",
        "should",
        "their",
        "there",
        "these",
        "those",
        "they",
        "them",
        "your",
        "you",
        "our",
        "can",
        "will",
        "just",
        "more",
        "most",
        "some",
        "such",
        "than",
        "then",
        "only",
        "also",
        "very",
        "based",
        "answer",
        "question",
        "following",
        "provide",
        "using",
    }
)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,}")


def _load_lme_qa_metrics_module() -> Any:
    """Load LongMemEval-V2 qa_eval_metrics.py directly without importing evaluation/harness.py."""
    mod_path = LME_V2_ROOT / "evaluation" / "qa_eval_metrics.py"
    spec = importlib.util.spec_from_file_location("_lme_qa_eval_metrics", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strip_question_wrappers(raw: str) -> str:
    """Strip LongMemEval-V2 formatting instructions so retrieval focuses on domain entities."""
    lines = [
        ln.strip()
        for ln in (raw or "").splitlines()
        if ln.strip()
        and "\\boxed" not in ln
        and "Do not guess" not in ln
        and "output exactly" not in ln
    ]
    return " ".join(lines).strip() or raw.strip()


def _to_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _configure_environment(*, ultra_light: bool) -> tuple[str, str, str]:
    """Load .env credentials and configure execution environment."""
    load_dotenv(REPO_ROOT / ".env", override=False)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["LLM_INTERNAL__PROVIDER"] = "openai_compatible"
    os.environ["LLM_INTERNAL__BASE_URL"] = BASALT_BASE_URL
    os.environ["LLM_INTERNAL__MODEL"] = BASALT_MODEL
    os.environ["LLM_INTERNAL__API_KEY"] = "dummy"
    os.environ["LLM_INTERNAL__EXTRA_BODY"] = '{"chat_template_kwargs":{"enable_thinking":false}}'

    os.environ["LLM_EVAL__PROVIDER"] = "openai_compatible"
    os.environ["LLM_EVAL__BASE_URL"] = BASALT_BASE_URL
    os.environ["LLM_EVAL__MODEL"] = BASALT_MODEL
    os.environ["LLM_EVAL__API_KEY"] = "dummy"
    os.environ["LLM_EVAL__EXTRA_BODY"] = '{"chat_template_kwargs":{"enable_thinking":false}}'

    if not ultra_light:
        os.environ["EMBEDDING_INTERNAL__PROVIDER"] = "local"
        os.environ["EMBEDDING_INTERNAL__DEVICE"] = "cpu"
        os.environ["FEATURES__CROSS_ENCODER_ENABLED"] = "false"
        os.environ["DATABASE__POOL_SIZE"] = "4"
        os.environ["DATABASE__MAX_OVERFLOW"] = "4"
        os.environ["FEATURES__USE_LLM_ENABLED"] = "true"
        os.environ["LLM_STARTUP_VALIDATION_ENABLED"] = "false"

    api_key = os.environ.get("AUTH__API_KEY") or "test-key"
    admin_key = os.environ.get("AUTH__ADMIN_API_KEY") or api_key
    os.environ["AUTH__API_KEY"] = api_key
    os.environ["AUTH__ADMIN_API_KEY"] = admin_key

    pg_url = os.environ.get(
        "DATABASE__POSTGRES_URL",
        "postgresql+asyncpg://memory:memory@localhost:6432/memory",
    ).replace("postgresql+asyncpg://", "postgresql://")
    return api_key, admin_key, pg_url


def query_gpu_vram_mb() -> dict[str, int] | None:
    """Query current GPU VRAM used/total via nvidia-smi without allocating CUDA context."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0]
        used_str, total_str = [x.strip() for x in first.split(",", 1)]
        return {"used_mb": int(used_str), "total_mb": int(total_str)}
    except Exception:
        return None


def get_process_rss_mb() -> float:
    """Read current VmRSS of this Python process from /proc/self/status in MiB."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 1)
    except Exception:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


# ---------------------------------------------------------------------------
# Ultra-Light Zero-PyTorch Postgres + CML Intrinsic Retrieval Backend
# ---------------------------------------------------------------------------


def _build_or_tsquery_expr(query_text: str, max_terms: int = 16) -> tuple[str, list[str]]:
    """Extract clean alphanumeric terms and build a safe Postgres OR tsquery expression."""
    raw_tokens = _WORD_TOKEN_RE.findall(query_text or "")
    seen: set[str] = set()
    terms: list[str] = []
    # Prioritize capitalized entities and digits/hyphenated identifiers first
    prioritized = sorted(
        raw_tokens,
        key=lambda tok: (
            0
            if (tok[0].isupper() or any(c.isdigit() for c in tok) or "-" in tok or "_" in tok)
            else 1,
            -len(tok),
        ),
    )
    for tok in prioritized:
        clean = re.sub(r"[^A-Za-z0-9]", "", tok).lower()
        if len(clean) < 3 or clean in _QUERY_STOPWORDS or clean in seen:
            continue
        seen.add(clean)
        terms.append(clean)
        if len(terms) >= max_terms:
            break
    if not terms:
        return "memory", ["memory"]
    return " OR ".join(terms), terms


class UltraLightPostgresRetriever:
    """Zero-PyTorch Postgres BM25 + semantic_facts + CML PacketBuilder + IntrinsicController."""

    def __init__(self, pg_url: str) -> None:
        from src.intrinsic import IntrinsicController
        from src.retrieval.packet_builder import MemoryPacketBuilder
        from src.retrieval.reality_monitor import CA1RealityMonitor

        self.pg_url = pg_url
        self.packet_builder = MemoryPacketBuilder()
        self.reality_monitor = CA1RealityMonitor()
        self.intrinsic_controller = IntrinsicController()
        self._loop = asyncio.new_event_loop()
        self._conn: Any = None

    def open(self) -> None:
        import asyncpg

        self._conn = self._loop.run_until_complete(asyncpg.connect(self.pg_url))

    def close(self) -> None:
        if self._conn is not None:
            self._loop.run_until_complete(self._conn.close())
            self._conn = None
        self._loop.close()

    def count_tenant_memories(self, tenant_id: str) -> int:
        async def _q() -> int:
            val = await self._conn.fetchval(
                "SELECT count(*) FROM memory_records WHERE tenant_id = $1 AND status = 'active'",
                tenant_id,
            )
            return int(val or 0)

        return self._loop.run_until_complete(_q())

    def fetch_tenant_facts(self, tenant_id: str, limit: int = 200) -> list[dict[str, Any]]:
        async def _q() -> list[dict[str, Any]]:
            rows = await self._conn.fetch(
                """
                SELECT id::text AS id, category, key, subject, predicate, value, confidence
                FROM semantic_facts
                WHERE tenant_id = $1 AND is_current = true
                ORDER BY confidence DESC, evidence_count DESC, updated_at DESC
                LIMIT $2
                """,
                tenant_id,
                limit,
            )
            out: list[dict[str, Any]] = []
            for r in rows:
                val_raw = r["value"]
                if isinstance(val_raw, str):
                    try:
                        val_parsed = json.loads(val_raw)
                        val_str = (
                            str(val_parsed)
                            if not isinstance(val_parsed, dict)
                            else json.dumps(val_parsed, ensure_ascii=False)
                        )
                    except Exception:
                        val_str = val_raw
                else:
                    val_str = str(val_raw)
                out.append(
                    {
                        "id": r["id"],
                        "category": r["category"] or "fact",
                        "key": r["key"] or "",
                        "subject": r["subject"] or "",
                        "predicate": r["predicate"] or "",
                        "value": val_str,
                        "confidence": float(r["confidence"] or 0.8),
                    }
                )
            return out

        return self._loop.run_until_complete(_q())

    def read(
        self,
        *,
        tenant_id: str,
        query: str,
        max_results: int = 12,
        response_format: str = "llm_context",
        namespace: str | None = None,
        memory_types: list[str] | None = None,
    ) -> dict[str, Any]:
        from src.core.enums import MemorySource, MemoryType
        from src.core.schemas import MemoryPacket, MemoryRecord, Provenance, RetrievedMemory

        or_expr, terms = _build_or_tsquery_expr(query, max_terms=16)

        async def _q() -> tuple[list[Any], list[Any]]:
            where_clauses = ["tenant_id = $1", "status = 'active'"]
            params: list[Any] = [tenant_id, or_expr, max_results * 2]
            next_idx = 4
            if namespace is not None:
                where_clauses.append(f"namespace = ${next_idx}")
                params.append(namespace)
                next_idx += 1
            if memory_types:
                where_clauses.append(f"type = ANY(${next_idx}::varchar[])")
                params.append(memory_types)
                next_idx += 1

            where_sql = " AND ".join(where_clauses)
            sql = f"""
                SELECT id, tenant_id, type, text, key, metadata, timestamp, confidence, importance,
                       ts_rank_cd(
                           to_tsvector('english', coalesce(text, '') || ' ' || coalesce(key, '')),
                           websearch_to_tsquery('english', $2),
                           32
                       ) AS bm25_rank
                FROM memory_records
                WHERE {where_sql}
                  AND to_tsvector('english', coalesce(text, '') || ' ' || coalesce(key, ''))
                      @@ websearch_to_tsquery('english', $2)
                ORDER BY bm25_rank DESC, confidence DESC, importance DESC
                LIMIT $3
            """
            rows = await self._conn.fetch(sql, *params)

            # Fallback if strict English stemming missed rare code/IDs
            if len(rows) < 4 and terms:
                fb_params: list[Any] = [tenant_id, f"%{terms[0]}%", max_results]
                fb_where = ["tenant_id = $1", "status = 'active'", "text ILIKE $2"]
                p_i = 4
                if namespace is not None:
                    fb_where.append(f"namespace = ${p_i}")
                    fb_params.append(namespace)
                    p_i += 1
                if memory_types:
                    fb_where.append(f"type = ANY(${p_i}::varchar[])")
                    fb_params.append(memory_types)
                    p_i += 1
                fb_rows = await self._conn.fetch(
                    f"""
                    SELECT id, tenant_id, type, text, key, metadata, timestamp, confidence, importance,
                           0.25::float8 AS bm25_rank
                    FROM memory_records
                    WHERE {" AND ".join(fb_where)}
                    ORDER BY confidence DESC, importance DESC
                    LIMIT $3
                    """,
                    *fb_params,
                )
                seen_ids = {r["id"] for r in rows}
                rows = list(rows) + [r for r in fb_rows if r["id"] not in seen_ids]

            # Also retrieve matching semantic_facts when not restricted to non-fact types
            fact_rows: list[Any] = []
            if not memory_types or "semantic_fact" in memory_types:
                fact_rows = await self._conn.fetch(
                    """
                    SELECT id, tenant_id, category, key, subject, predicate, value, confidence, updated_at,
                           ts_rank_cd(
                               to_tsvector(
                                   'english',
                                   coalesce(key, '') || ' ' || coalesce(subject, '') || ' '
                                   || coalesce(predicate, '') || ' ' || coalesce(value::text, '')
                               ),
                               websearch_to_tsquery('english', $2),
                               32
                           ) AS bm25_rank
                    FROM semantic_facts
                    WHERE tenant_id = $1 AND is_current = true
                      AND to_tsvector(
                              'english',
                              coalesce(key, '') || ' ' || coalesce(subject, '') || ' '
                              || coalesce(predicate, '') || ' ' || coalesce(value::text, '')
                          ) @@ websearch_to_tsquery('english', $2)
                    ORDER BY bm25_rank DESC, confidence DESC
                    LIMIT 6
                    """,
                    tenant_id,
                    or_expr,
                )
            return list(rows), list(fact_rows)

        rec_rows, fact_rows = self._loop.run_until_complete(_q())

        def _coerce_mtype(raw_t: str) -> MemoryType:
            try:
                return MemoryType(raw_t)
            except Exception:
                return MemoryType.EPISODIC_EVENT

        retrieved: list[RetrievedMemory] = []
        seen_texts: set[str] = set()

        # Score & normalize record hits
        q_low_terms = set(terms)
        for row in rec_rows:
            txt = str(row["text"] or "").strip()
            if not txt:
                continue
            norm_t = " ".join(txt.lower().split())
            if norm_t in seen_texts:
                continue
            seen_texts.add(norm_t)

            overlap = sum(1 for t in q_low_terms if t in norm_t)
            overlap_ratio = overlap / max(1, min(len(q_low_terms), 8))
            bm25 = float(row["bm25_rank"] or 0.0)
            conf = float(row["confidence"] or 0.75)
            rel_score = min(0.99, 0.42 + 0.35 * min(1.0, bm25 * 2.5) + 0.23 * overlap_ratio)

            meta_raw = row["metadata"]
            if isinstance(meta_raw, str):
                try:
                    meta = json.loads(meta_raw)
                except Exception:
                    meta = {}
            elif isinstance(meta_raw, dict):
                meta = dict(meta_raw)
            else:
                meta = {}
            if row["key"] and "key" not in meta:
                meta["key"] = row["key"]

            mtype = _coerce_mtype(str(row["type"] or "episodic_event"))
            rec_obj = MemoryRecord(
                id=row["id"] if isinstance(row["id"], UUID) else UUID(str(row["id"])),
                tenant_id=str(row["tenant_id"]),
                type=mtype,
                text=txt,
                key=row["key"],
                metadata=meta,
                timestamp=row["timestamp"] or datetime.now(UTC).replace(tzinfo=None),
                confidence=conf,
                importance=float(row["importance"] or 0.5),
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
            retrieved.append(
                RetrievedMemory(
                    record=rec_obj,
                    relevance_score=round(rel_score, 4),
                    retrieval_source="bm25_lexical",
                )
            )

        for frow in fact_rows:
            val_raw = frow["value"]
            if isinstance(val_raw, str):
                try:
                    vp = json.loads(val_raw)
                    val_txt = str(vp) if not isinstance(vp, dict) else json.dumps(vp)
                except Exception:
                    val_txt = val_raw
            else:
                val_txt = str(val_raw)
            subj = str(frow["subject"] or "").strip()
            pred = str(frow["predicate"] or frow["key"] or "").strip()
            ftxt = f"{subj} {pred}: {val_txt}".strip(": ")
            norm_f = " ".join(ftxt.lower().split())
            if not ftxt or norm_f in seen_texts:
                continue
            seen_texts.add(norm_f)
            f_rec = MemoryRecord(
                id=frow["id"] if isinstance(frow["id"], UUID) else UUID(str(frow["id"])),
                tenant_id=str(frow["tenant_id"]),
                type=MemoryType.SEMANTIC_FACT,
                text=ftxt,
                key=frow["key"],
                metadata={"category": frow["category"] or "fact", "key": frow["key"] or ""},
                timestamp=frow["updated_at"] or datetime.now(UTC).replace(tzinfo=None),
                confidence=float(frow["confidence"] or 0.85),
                importance=0.75,
                provenance=Provenance(source=MemorySource.USER_EXPLICIT),
            )
            retrieved.append(
                RetrievedMemory(
                    record=f_rec,
                    relevance_score=0.78,
                    retrieval_source="semantic_facts",
                )
            )

        retrieved.sort(key=lambda m: m.relevance_score, reverse=True)
        top_memories = retrieved[:max_results]

        facts = [m for m in top_memories if m.record.type == MemoryType.SEMANTIC_FACT]
        preferences = [m for m in top_memories if m.record.type == MemoryType.PREFERENCE]
        constraints = [m for m in top_memories if m.record.type == MemoryType.CONSTRAINT]
        procedures = [
            m
            for m in top_memories
            if m.record.type
            in (MemoryType.PROCEDURE, getattr(MemoryType, "GOTCHA", MemoryType.PROCEDURE))
        ]
        categorized_ids = {
            id(m) for group in (facts, preferences, constraints, procedures) for m in group
        }
        episodes = [m for m in top_memories if id(m) not in categorized_ids]

        packet = MemoryPacket(
            query=query,
            facts=facts,
            recent_episodes=episodes,
            preferences=preferences,
            procedures=procedures,
            constraints=constraints,
        )
        # Populate CA1 reality monitoring warnings + ActiveCML IntrinsicInjectionSpec
        try:
            rm_res = self.reality_monitor.evaluate(query, packet)
            if getattr(rm_res, "warnings", None):
                packet.warnings.extend(rm_res.warnings)
        except Exception:
            pass

        inj_spec = self.intrinsic_controller.compute_spec(
            packet,
            tenant_id=tenant_id,
            target_model=BASALT_MODEL,
        )
        inj_dump = inj_spec.to_dict()
        packet.retrieval_meta = {"intrinsic_injection": inj_dump}
        llm_context = (
            self.packet_builder.to_llm_context(packet, max_tokens=2000)
            if response_format == "llm_context"
            else ""
        )

        memories_json = [
            {
                "id": str(m.record.id),
                "type": m.record.type.value,
                "text": m.record.text,
                "confidence": m.record.confidence,
                "relevance_score": m.relevance_score,
                "metadata": m.record.metadata,
            }
            for m in top_memories
        ]
        return {
            "query": query,
            "memories": memories_json,
            "llm_context": llm_context,
            "warnings": list(packet.warnings),
            "retrieval_meta": {
                "intrinsic_injection": inj_dump,
            },
        }


# ---------------------------------------------------------------------------
# Optional Full FastAPI Server Mode (--full-server)
# ---------------------------------------------------------------------------


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


@contextmanager
def run_cml_server(port: int):
    import uvicorn

    from src.api.app import create_app
    from src.core.config import get_settings

    get_settings.cache_clear()
    app = create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    exc_holder: list[BaseException] = []

    def _serve() -> None:
        try:
            asyncio.run(server.serve())
        except BaseException as exc:  # pragma: no cover
            exc_holder.append(exc)

    thread = threading.Thread(target=_serve, name="cml-live-server", daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 180.0
    healthy = False
    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            if exc_holder:
                raise RuntimeError(f"CML server crashed during startup: {exc_holder[0]}")
            try:
                resp = client.get(f"{base_url}/api/v1/health")
                if resp.status_code == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(0.5)

    if not healthy:
        server.should_exit = True
        thread.join(timeout=10.0)
        raise RuntimeError(f"CML server failed health check within 180s on port {port}")

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=15.0)


# ---------------------------------------------------------------------------
# Basalt Serving Engine Client & Anchor Prefix Builder
# ---------------------------------------------------------------------------


def check_basalt_server(http_client: httpx.Client) -> dict[str, Any]:
    """Verify the live basalt qwen4-35b-a3b server on port 8000 is healthy."""
    resp = http_client.get(f"{BASALT_BASE_URL}/models", timeout=10.0)
    resp.raise_for_status()
    payload = resp.json()
    model_ids = [m.get("id") for m in payload.get("data", []) if isinstance(m, dict)]
    if BASALT_MODEL not in model_ids:
        raise RuntimeError(f"Expected {BASALT_MODEL} on {BASALT_BASE_URL}, got {model_ids}")
    return payload


def basalt_chat(
    http_client: httpx.Client,
    *,
    messages: list[dict[str, Any]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    cache_prompt: bool = True,
    id_slot: int | None = 0,
    logit_bias: dict[str, float] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Call basalt /v1/chat/completions and return (content, telemetry_dict)."""
    payload: dict[str, Any] = {
        "model": BASALT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if id_slot is not None:
        payload["id_slot"] = id_slot
    if logit_bias:
        payload["logit_bias"] = logit_bias

    t0 = time.perf_counter()
    last_exc: Exception | None = None
    data: dict[str, Any] = {}
    for attempt in range(4):
        req_payload = dict(payload)
        if attempt >= 2 and "id_slot" in req_payload:
            req_payload.pop("id_slot", None)
        if attempt >= 3:
            req_payload["cache_prompt"] = False
        try:
            resp = http_client.post(
                f"{BASALT_BASE_URL}/chat/completions", json=req_payload, timeout=180.0
            )
            if resp.status_code in (400, 422) and "logit_bias" in req_payload:
                payload.pop("logit_bias", None)
                req_payload.pop("logit_bias", None)
                resp = http_client.post(
                    f"{BASALT_BASE_URL}/chat/completions", json=req_payload, timeout=180.0
                )
            if resp.status_code >= 500:
                last_exc = httpx.HTTPStatusError(
                    f"Server error {resp.status_code}: {resp.text[:200]}",
                    request=resp.request,
                    response=resp,
                )
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            break
        except httpx.RequestError as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    else:
        assert last_exc is not None
        raise last_exc

    wall_ms = (time.perf_counter() - t0) * 1000.0
    choices = data.get("choices") or []
    msg = choices[0].get("message", {}) if choices else {}
    content = str(msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        content = str(msg.get("reasoning_content") or "").strip()

    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cache_n = int(timings.get("cache_n") or prompt_details.get("cached_tokens") or 0)
    prompt_n = int(timings.get("prompt_n") or max(0, prompt_tokens - cache_n))
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    predicted_ms = float(timings.get("predicted_ms") or 0.0)

    telemetry = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "prompt_ms": round(prompt_ms, 2),
        "predicted_ms": round(predicted_ms, 2),
        "wall_ms": round(wall_ms, 2),
    }
    return content, telemetry


def build_stable_cortical_anchor_prefix(
    *,
    read_fn: Any,
    facts_fn: Any,
    tenant_id: str,
    namespace: str | None = None,
    memory_types: list[str] | None = None,
    char_budget: int = 9200,
    max_items: int = 120,
    compact_char_budget: int = 1600,
    compact_max_items: int = 14,
) -> tuple[str, str]:
    """Construct deterministic conversation/haystack-invariant <synaptic_memory_kv_prefix> blocks."""
    mtypes = memory_types or ["constraint", "semantic_fact", "preference"]
    mem_resp = read_fn(
        tenant_id=tenant_id,
        query="core user identity facts preferences rules workflows constraints",
        max_results=20,
        response_format="list",
        namespace=namespace,
        memory_types=mtypes,
    )
    fact_items = facts_fn(tenant_id=tenant_id, limit=200)

    entries: list[tuple[int, str, str, str]] = []
    seen_texts: set[str] = set()

    priority_order = {
        "constraint": 0,
        "gotcha": 1,
        "procedure": 2,
        "preference": 3,
        "semantic_fact": 4,
    }
    for mem in mem_resp.get("memories") or []:
        if not isinstance(mem, dict):
            continue
        text = " ".join(str(mem.get("text") or "").split())
        if not text:
            continue
        norm = text.lower()
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        mtype = str(mem.get("type") or "memory").lower()
        mid = str(mem.get("id") or "")
        meta = mem.get("metadata") or {}
        key = str(meta.get("key") or mid)
        prio = priority_order.get(mtype, 5)
        entries.append((prio, key, mid, f"[ANCHOR:{mtype}:{key}] {text}"))

    fact_prio_cats = {"policy": 1, "causal": 2, "state": 2, "goal": 3, "value": 3, "preference": 3}
    for fitem in fact_items:
        cat = str(fitem.get("category") or "fact").lower()
        key = str(fitem.get("key") or fitem.get("id") or "")
        val = " ".join(str(fitem.get("value") or "").split())
        fid = str(fitem.get("id") or "")
        if not val:
            continue
        norm = f"{key}: {val}".lower()
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        prio = fact_prio_cats.get(cat, 4)
        entries.append((prio, key, fid, f"[FACT:{cat}:{key}] {val}"))

    entries.sort(key=lambda x: (x[0], x[1], x[2]))

    def _render_block(limit_items: int, limit_chars: int) -> str:
        header = f'<synaptic_memory_kv_prefix tenant="{tenant_id}"'
        if namespace:
            header += f' namespace="{namespace}"'
        header += ">\n"
        footer = "</synaptic_memory_kv_prefix>"
        lines: list[str] = []
        used = len(header) + len(footer)
        for _prio, _k, _eid, line in entries[:limit_items]:
            if used + len(line) + 1 > limit_chars and lines:
                break
            lines.append(line)
            used += len(line) + 1
        if not lines:
            lines.append("[ANCHOR:empty] No stable cortical anchors indexed for this tenant.")
        return header + "\n".join(lines) + "\n" + footer

    return _render_block(max_items, char_budget), _render_block(
        compact_max_items, compact_char_budget
    )


def _format_compact_engram_delta(raw_response: dict[str, Any], spec: dict[str, Any]) -> str:
    """Build the compact query-specific delta block for Arm C (omitting verbose llm_context)."""
    parts: list[str] = []
    canonical = str(spec.get("canonical_kv_prefix") or "").strip()
    if canonical:
        parts.append(canonical)
    else:
        lines: list[str] = ["<synaptic_memory_kv_prefix>"]
        for idx, mem in enumerate((raw_response.get("memories") or [])[:12]):
            if not isinstance(mem, dict):
                continue
            mtype = str(mem.get("type") or "mem")
            mid = str(mem.get("id") or idx)
            txt = " ".join(str(mem.get("text") or "").split())[:240]
            if txt:
                lines.append(f"[ENGRAM:{mtype}:{mid}] {txt}")
        lines.append("</synaptic_memory_kv_prefix>")
        parts.append("\n".join(lines))

    warnings = raw_response.get("warnings") or []
    if isinstance(warnings, list) and warnings:
        warn_lines = [f"- {str(w).strip()}" for w in warnings[:4] if str(w).strip()]
        if warn_lines:
            parts.append("CA1 Reality Monitor Warnings:\n" + "\n".join(warn_lines))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Benchmark 1: LoCoMo-Plus Stratified Paired A/B/C Evaluation
# ---------------------------------------------------------------------------


def select_locomo_stratified_samples(
    *,
    count_memories_fn: Any,
    tenant_prefix: str = "lp_v31_qwen38",
    target_total: int = 36,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select stratified LoCoMo-Plus samples directly from locomo10.json (2.7MB) + locomo_plus.json (299KB)."""
    from data.unified_input import (
        LOCOMO_CATEGORY_NAMES,
        _cue_dialogue_to_evidence,
        _evidence_to_text,
        _normalize_relation_type,
        _parse_evidence_list,
    )

    data_dir = LOCOMO_PLUS_DIR / "data"
    locomo_raw = json.loads((data_dir / "locomo10.json").read_text(encoding="utf-8"))
    plus_raw = json.loads((data_dir / "locomo_plus.json").read_text(encoding="utf-8"))

    # Build lightweight sample metadata without duplicating 223MB of conversation transcripts
    all_samples: list[dict[str, Any]] = []
    sample_to_conv: dict[int, int] = {}
    conv_to_samples: dict[int, list[int]] = {}

    cur_idx = 0
    for item in locomo_raw:
        conv = item.get("conversation") or {}
        qa_list = item.get("qa") or []
        canonical_conv_idx = cur_idx
        conv_to_samples[canonical_conv_idx] = []
        for qa in qa_list:
            cat_id = qa.get("category")
            category = LOCOMO_CATEGORY_NAMES.get(cat_id, f"category_{cat_id}")
            ev_list = _parse_evidence_list(qa.get("evidence") or [])
            ev_text = _evidence_to_text(conv, ev_list)
            sample_dict: dict[str, Any] = {
                "trigger": str(qa.get("question") or ""),
                "evidence": ev_text,
                "category": category,
            }
            if ev_list:
                sample_dict["evidence_dia_ids"] = ev_list
            if "answer" in qa and qa["answer"] is not None:
                sample_dict["answer"] = qa["answer"]
            all_samples.append(sample_dict)
            sample_to_conv[cur_idx] = canonical_conv_idx
            conv_to_samples[canonical_conv_idx].append(cur_idx)
            cur_idx += 1

    for i, plus in enumerate(plus_raw):
        locomo_item = locomo_raw[i % len(locomo_raw)]
        conv = locomo_item.get("conversation") or {}
        speaker_a = str(conv.get("speaker_a") or "A")
        speaker_b = str(conv.get("speaker_b") or "B")
        cue_dialogue = str(plus.get("cue_dialogue") or "")
        ev_text = _cue_dialogue_to_evidence(cue_dialogue, locomo_item)
        raw_rel = (
            plus.get("relation_type")
            or plus.get("axis")
            or plus.get("relation")
            or plus.get("type")
            or "causal"
        )
        rel_type = _normalize_relation_type(raw_rel) or "causal"
        sample_dict = {
            "trigger": str(plus.get("trigger_query") or ""),
            "evidence": ev_text,
            "cue_dialogue": cue_dialogue,
            "category": "Cognitive",
            "time_gap": str(plus.get("time_gap") or ""),
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "relation_type": rel_type,
        }
        all_samples.append(sample_dict)
        sample_to_conv[cur_idx] = cur_idx
        conv_to_samples[cur_idx] = [cur_idx]
        cur_idx += 1

    del locomo_raw, plus_raw
    gc.collect()

    multi_convs = sorted(
        [(c, idxs) for c, idxs in conv_to_samples.items() if len(idxs) >= 10],
        key=lambda x: (-len(x[1]), x[0]),
    )
    anchor_convs = [c for c, _ in multi_convs[:4]]

    per_std = max(2, (target_total - 8) // 5)
    quotas = {
        "single-hop": per_std,
        "multi-hop": per_std,
        "temporal": per_std,
        "common-sense": max(2, per_std - 1),
        "adversarial": max(2, per_std - 1),
    }
    selected_indices: list[int] = []
    used_indices: set[int] = set()

    for cat, target_n in quotas.items():
        per_conv_buckets = {
            c: [
                idx
                for idx in conv_to_samples[c]
                if all_samples[idx].get("category") == cat and idx not in used_indices
            ]
            for c in anchor_convs
        }
        picked = 0
        round_pos = 0
        while picked < target_n:
            progressed = False
            for c in anchor_convs:
                if picked >= target_n:
                    break
                bucket = per_conv_buckets[c]
                if round_pos < len(bucket):
                    idx = bucket[round_pos]
                    selected_indices.append(idx)
                    used_indices.add(idx)
                    picked += 1
                    progressed = True
            if not progressed:
                break
            round_pos += 1

    cog_target = max(8, target_total - len(selected_indices))
    per_axis = max(2, cog_target // 4)
    for axis in ("causal", "state", "goal", "value"):
        axis_candidates = [
            idx
            for idx, s in enumerate(all_samples)
            if s.get("category") == "Cognitive"
            and (s.get("relation_type") or "causal") == axis
            and idx not in used_indices
        ]
        picked_axis = 0
        for idx in axis_candidates:
            if picked_axis >= per_axis:
                break
            conv_idx = sample_to_conv[idx]
            if count_memories_fn(f"{tenant_prefix}-{conv_idx}") > 0:
                selected_indices.append(idx)
                used_indices.add(idx)
                picked_axis += 1

    selected: list[dict[str, Any]] = []
    tenant_mem_counts: dict[str, int] = {}
    for idx in selected_indices:
        conv_idx = sample_to_conv[idx]
        tid = f"{tenant_prefix}-{conv_idx}"
        if tid not in tenant_mem_counts:
            cnt = count_memories_fn(tid)
            if cnt <= 0:
                raise RuntimeError(f"Expected populated tenant {tid} in DB, got {cnt} memories")
            tenant_mem_counts[tid] = cnt
        sample = dict(all_samples[idx])
        sample.pop("input_prompt", None)
        sample.pop("haystack_sessions", None)
        sample["_sample_idx"] = idx
        sample["_conv_idx"] = conv_idx
        sample["_tenant_id"] = tid
        selected.append(sample)

    conv_lens = {c: len(idxs) for c, idxs in conv_to_samples.items()}
    del all_samples, sample_to_conv, conv_to_samples
    gc.collect()

    selected.sort(key=lambda s: (conv_lens[s["_conv_idx"]] * -1, s["_conv_idx"], s["_sample_idx"]))
    return selected, tenant_mem_counts


def run_locomo_ab(
    http_client: httpx.Client,
    *,
    read_fn: Any,
    facts_fn: Any,
    count_memories_fn: Any,
    tenant_prefix: str = "lp_v31_qwen38",
    target_total: int = 36,
) -> dict[str, Any]:
    """Run paired Extrinsic RAG vs. ActiveCML A/B/C evaluation on LoCoMo-Plus samples."""
    from task_eval.llm_as_judge import _parse_judge_response, get_judge_prompt, label_to_score

    from cml.eval.locomo import (
        QA_PROMPT,
        _extract_answer,
        compute_retrieval_metrics,
        format_cognitive_trigger_and_prompt,
    )

    samples, tenant_mem_counts = select_locomo_stratified_samples(
        count_memories_fn=count_memories_fn,
        tenant_prefix=tenant_prefix,
        target_total=target_total,
    )
    print(
        f"\n[LoCoMo-Plus] Selected {len(samples)} stratified samples across "
        f"{len(tenant_mem_counts)} conversations (RSS={get_process_rss_mb()} MiB).",
        flush=True,
    )

    conv_prefixes: dict[str, tuple[str, str]] = {}
    retrieved_items: list[dict[str, Any]] = []
    for sample in samples:
        tid = sample["_tenant_id"]
        if tid not in conv_prefixes:
            conv_prefixes[tid] = build_stable_cortical_anchor_prefix(
                read_fn=read_fn,
                facts_fn=facts_fn,
                tenant_id=tid,
                memory_types=["constraint", "semantic_fact", "preference"],
            )

        category = str(sample.get("category") or "")
        trigger = str(sample.get("trigger") or "").strip()
        read_query = (
            format_cognitive_trigger_and_prompt(sample, "")[0]
            if category == "Cognitive"
            else trigger
        )
        raw_read = read_fn(
            tenant_id=tid,
            query=read_query,
            max_results=12,
            response_format="llm_context",
        )
        llm_context = str(raw_read.get("llm_context") or "").strip()
        effective_context = (
            llm_context if len(llm_context) > 30 else "(No relevant memories found for this query.)"
        )
        spec = (raw_read.get("retrieval_meta") or {}).get("intrinsic_injection") or {}
        if not isinstance(spec, dict):
            spec = {}
        ret_metrics = compute_retrieval_metrics(sample, llm_context, raw_read)

        if category == "Cognitive":
            _, task_prompt_with_ctx = format_cognitive_trigger_and_prompt(sample, effective_context)
            _, task_prompt_only = format_cognitive_trigger_and_prompt(sample, "")
            task_prompt_only = task_prompt_only.lstrip()
        else:
            task_prompt_only = QA_PROMPT.format(trigger)
            task_prompt_with_ctx = effective_context + "\n\n" + task_prompt_only

        retrieved_items.append(
            {
                "sample": sample,
                "tenant_id": tid,
                "conv_idx": sample["_conv_idx"],
                "sample_idx": sample["_sample_idx"],
                "category": category,
                "relation_type": sample.get("relation_type"),
                "trigger": trigger,
                "evidence": sample.get("evidence", ""),
                "ground_truth": sample.get("answer") or "",
                "effective_context": effective_context,
                "task_prompt_with_ctx": task_prompt_with_ctx,
                "task_prompt_only": task_prompt_only,
                "raw_read": raw_read,
                "spec": spec,
                "retrieval_metrics": ret_metrics,
                "full_apc_prefix": conv_prefixes[tid][0],
                "compact_apc_prefix": conv_prefixes[tid][1],
            }
        )

    arm_names = ("extrinsic_rag", "activecml_apc_prefix", "activecml_compact_engrams")
    arm_predictions: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arm_names}

    for arm in arm_names:
        print(
            f"[LoCoMo-Plus] Running QA Arm: {arm} ({len(retrieved_items)} queries, RSS={get_process_rss_mb()} MiB)...",
            flush=True,
        )
        for q_idx, item in enumerate(retrieved_items, start=1):
            if arm == "extrinsic_rag":
                messages = [{"role": "user", "content": item["task_prompt_with_ctx"]}]
            elif arm == "activecml_apc_prefix":
                canonical_delta = str(item["spec"].get("canonical_kv_prefix") or "").strip()
                user_parts = []
                if canonical_delta:
                    user_parts.append(canonical_delta)
                user_parts.append(item["effective_context"])
                user_parts.append(item["task_prompt_only"])
                messages = [
                    {"role": "system", "content": item["full_apc_prefix"]},
                    {"role": "user", "content": "\n\n".join(user_parts)},
                ]
            else:
                compact_delta = _format_compact_engram_delta(item["raw_read"], item["spec"])
                messages = [
                    {"role": "system", "content": item["compact_apc_prefix"]},
                    {
                        "role": "user",
                        "content": f"{compact_delta}\n\n{item['task_prompt_only']}",
                    },
                ]

            raw_pred, telemetry = basalt_chat(
                http_client,
                messages=messages,
                max_tokens=384,
                temperature=0.0,
                cache_prompt=True,
                id_slot=0,
                logit_bias=None,
            )
            prediction = _extract_answer(raw_pred)
            if q_idx % 9 == 0 or q_idx == len(retrieved_items):
                print(
                    f"  [{arm}] {q_idx}/{len(retrieved_items)} conv={item['conv_idx']} "
                    f"ptok={telemetry['prompt_tokens']} cache_n={telemetry['cache_n']} "
                    f"prompt_ms={telemetry['prompt_ms']} rss={get_process_rss_mb()}MiB",
                    flush=True,
                )
            arm_predictions[arm].append(
                {
                    "sample_idx": item["sample_idx"],
                    "conv_idx": item["conv_idx"],
                    "tenant_id": item["tenant_id"],
                    "category": item["category"],
                    "relation_type": item["relation_type"],
                    "question_input": item["trigger"],
                    "ground_truth": item["ground_truth"],
                    "evidence": item["evidence"],
                    "prediction": prediction,
                    "raw_prediction": raw_pred,
                    "telemetry": telemetry,
                    "evidence_recall": item["retrieval_metrics"]["evidence_recall"],
                    "constraint_surfaced": item["retrieval_metrics"]["constraint_surfaced"],
                    "context_chars": len(item["effective_context"]),
                }
            )

    print(
        f"[LoCoMo-Plus] Grading all {len(retrieved_items) * 3} predictions via qwen4-35b-a3b Judge...",
        flush=True,
    )
    for arm in arm_names:
        for rec in arm_predictions[arm]:
            judge_prompt = get_judge_prompt(
                rec["category"],
                str(rec["evidence"] or ""),
                str(rec["prediction"] or ""),
                str(rec["ground_truth"] or ""),
            )
            label, reason = "_parse_failed", ""
            for attempt in range(3):
                raw_judge, _ = basalt_chat(
                    http_client,
                    messages=[{"role": "user", "content": judge_prompt}],
                    max_tokens=256,
                    temperature=0.0,
                    cache_prompt=False,
                    id_slot=1,
                )
                label, reason = _parse_judge_response(raw_judge)
                if label != "_parse_failed":
                    break
                if attempt < 2:
                    time.sleep(0.4)
            rec["judge_label"] = label
            rec["judge_reason"] = reason
            rec["judge_score"] = label_to_score(label)

    arms_summary: dict[str, Any] = {}
    for arm in arm_names:
        recs = arm_predictions[arm]
        valid = [r for r in recs if r["judge_score"] is not None]
        by_cat: dict[str, Any] = {}
        for cat in (
            "single-hop",
            "multi-hop",
            "temporal",
            "common-sense",
            "adversarial",
            "Cognitive",
        ):
            cat_recs = [r for r in valid if r["category"] == cat]
            by_cat[cat] = {
                "count": len(cat_recs),
                "score": round(sum(float(r["judge_score"]) for r in cat_recs), 2),
                "accuracy_pct": (
                    round(100.0 * sum(float(r["judge_score"]) for r in cat_recs) / len(cat_recs), 2)
                    if cat_recs
                    else 0.0
                ),
            }
        cog_axes_summary: dict[str, Any] = {}
        for axis in ("causal", "state", "goal", "value"):
            ax_recs = [
                r
                for r in valid
                if r["category"] == "Cognitive" and (r.get("relation_type") or "causal") == axis
            ]
            cog_axes_summary[axis] = {
                "count": len(ax_recs),
                "score": round(sum(float(r["judge_score"]) for r in ax_recs), 2),
                "accuracy_pct": (
                    round(100.0 * sum(float(r["judge_score"]) for r in ax_recs) / len(ax_recs), 2)
                    if ax_recs
                    else 0.0
                ),
            }

        telem = compute_arm_telemetry([r["telemetry"] for r in recs])
        overall_acc = (
            round(100.0 * sum(float(r["judge_score"]) for r in valid) / len(valid), 2)
            if valid
            else 0.0
        )
        arms_summary[arm] = {
            "total_samples": len(recs),
            "valid_samples": len(valid),
            "overall_score": round(sum(float(r["judge_score"]) for r in valid), 2),
            "overall_accuracy_pct": overall_acc,
            "by_category": by_cat,
            "cognitive_axes": cog_axes_summary,
            "telemetry": telem,
        }

    base_tel = arms_summary["extrinsic_rag"]["telemetry"]
    for arm in arm_names:
        tel = arms_summary[arm]["telemetry"]
        tel["ttft_speedup_vs_extrinsic_x"] = (
            round(base_tel["mean_prompt_ms"] / tel["mean_prompt_ms"], 2)
            if tel["mean_prompt_ms"] > 0
            else 0.0
        )
        tel["prompt_token_savings_vs_extrinsic_pct"] = (
            round(100.0 * (1.0 - tel["mean_prompt_tokens"] / base_tel["mean_prompt_tokens"]), 2)
            if base_tel["mean_prompt_tokens"] > 0
            else 0.0
        )

    paired = {
        "activecml_apc_prefix_vs_extrinsic_rag": compute_paired_wtl(
            arm_predictions["activecml_apc_prefix"],
            arm_predictions["extrinsic_rag"],
        ),
        "activecml_compact_engrams_vs_extrinsic_rag": compute_paired_wtl(
            arm_predictions["activecml_compact_engrams"],
            arm_predictions["extrinsic_rag"],
        ),
        "activecml_apc_prefix_vs_activecml_compact_engrams": compute_paired_wtl(
            arm_predictions["activecml_apc_prefix"],
            arm_predictions["activecml_compact_engrams"],
        ),
    }

    return {
        "benchmark": "LoCoMo-Plus",
        "n_samples": len(samples),
        "n_conversations": len(tenant_mem_counts),
        "tenant_prefix": tenant_prefix,
        "arms": arms_summary,
        "paired_comparisons": paired,
        "records": arm_predictions,
    }


# ---------------------------------------------------------------------------
# Benchmark 2: LongMemEval-V2 Stratified Paired A/B Evaluation
# ---------------------------------------------------------------------------


def select_longmemeval_stratified_samples(
    *,
    per_domain_per_pillar: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Select deterministic stratified LongMemEval-V2 questions across all 5 pillars."""
    data_root = LME_V2_ROOT / "data" / "longmemeval-v2"
    questions = [
        json.loads(line)
        for line in (data_root / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    small_hs = json.loads(
        (data_root / "haystacks" / "lme_v2_small.json").read_text(encoding="utf-8")
    )

    domain_ns: dict[str, str] = {}
    for dom in ("web", "enterprise"):
        cache_path = data_root / ".cml_cache" / f"lme2v2_v31-{dom}_ingested_namespaces.json"
        ingested = json.loads(cache_path.read_text(encoding="utf-8"))
        if not ingested:
            raise RuntimeError(f"Empty ingested namespaces cache: {cache_path}")
        domain_ns[dom] = str(ingested[0])

    def _pick_pillar(
        pillar_name: str,
        allowed_types: tuple[str, ...],
        per_domain: int,
    ) -> list[dict[str, Any]]:
        picked: list[dict[str, Any]] = []
        for dom in ("web", "enterprise"):
            cands = [
                q
                for q in questions
                if q["domain"] == dom
                and q["question_type"] in allowed_types
                and q["id"] in small_hs
            ]
            if len(allowed_types) > 1:
                chosen: list[dict[str, Any]] = []
                seen_ids: set[str] = set()
                for qtype in allowed_types:
                    for q in cands:
                        if q["question_type"] == qtype and q["id"] not in seen_ids:
                            chosen.append(q)
                            seen_ids.add(q["id"])
                            break
                    if len(chosen) >= per_domain:
                        break
                for q in cands:
                    if len(chosen) >= per_domain:
                        break
                    if q["id"] not in seen_ids:
                        chosen.append(q)
                        seen_ids.add(q["id"])
            else:
                chosen = cands[:per_domain]

            for q in chosen[:per_domain]:
                rec = dict(q)
                rec["_pillar"] = pillar_name
                rec["_tenant_id"] = f"lme2v2_v31-{dom}"
                rec["_namespace"] = domain_ns[dom]
                picked.append(rec)
        return picked

    selected: list[dict[str, Any]] = []
    selected.extend(_pick_pillar("static", ("static-environment",), per_domain_per_pillar))
    selected.extend(_pick_pillar("dynamic", ("dynamic-environment",), per_domain_per_pillar))
    selected.extend(_pick_pillar("procedure", ("procedure",), per_domain_per_pillar))
    selected.extend(_pick_pillar("gotchas", ("errors-gotchas",), per_domain_per_pillar))
    selected.extend(
        _pick_pillar(
            "abstention",
            ("static-environment-abs", "dynamic-environment-abs", "procedure-abs"),
            per_domain_per_pillar,
        )
    )

    selected.sort(key=lambda q: (q["_tenant_id"], q["_namespace"], q["_pillar"], q["id"]))
    return selected, domain_ns


def _build_lme_user_content(
    *,
    text_body: str,
    image_rel_path: str | None,
) -> str | list[dict[str, Any]]:
    if not image_rel_path:
        return text_body
    img_path = LME_V2_ROOT / "data" / "longmemeval-v2" / image_rel_path
    if not img_path.is_file():
        return text_body
    return [
        {"type": "text", "text": text_body},
        {"type": "image_url", "image_url": {"url": _to_data_url(img_path)}},
    ]


def run_longmemeval_ab(
    http_client: httpx.Client,
    *,
    read_fn: Any,
    facts_fn: Any,
    per_domain_per_pillar: int = 2,
) -> dict[str, Any]:
    """Run paired Extrinsic RAG vs. ActiveCML A/B evaluation on LongMemEval-V2 questions."""
    qa_metrics = _load_lme_qa_metrics_module()
    eval_from_spec = qa_metrics.eval_from_spec
    extract_boxed_answer = qa_metrics.extract_boxed_answer
    is_unknown = qa_metrics.is_unknown
    score_to_bool = qa_metrics.score_to_bool
    build_gotchas_msgs = qa_metrics._build_gotchas_judge_messages
    build_abs_msgs = qa_metrics._build_abstention_judge_messages
    parse_binary = qa_metrics._parse_llm_binary_judgement

    questions, domain_ns = select_longmemeval_stratified_samples(
        per_domain_per_pillar=per_domain_per_pillar
    )
    print(
        f"\n[LongMemEval-V2] Selected {len(questions)} stratified questions across "
        f"namespaces {domain_ns} (RSS={get_process_rss_mb()} MiB).",
        flush=True,
    )

    hs_prefixes: dict[tuple[str, str], str] = {}
    retrieved_items: list[dict[str, Any]] = []

    for q in questions:
        tid = q["_tenant_id"]
        ns = q["_namespace"]
        if (tid, ns) not in hs_prefixes:
            full_prefix, _ = build_stable_cortical_anchor_prefix(
                read_fn=read_fn,
                facts_fn=facts_fn,
                tenant_id=tid,
                namespace=ns,
                memory_types=["procedure", "gotcha", "semantic_fact", "constraint"],
            )
            hs_prefixes[(tid, ns)] = full_prefix

        read_query = _strip_question_wrappers(q["question"]) or q["question"]
        raw_read = read_fn(
            tenant_id=tid,
            query=read_query,
            max_results=12,
            response_format="llm_context",
            namespace=ns,
        )
        llm_context = str(raw_read.get("llm_context") or "").strip()
        effective_context = llm_context if len(llm_context) > 30 else "(empty)"
        spec = (raw_read.get("retrieval_meta") or {}).get("intrinsic_injection") or {}
        if not isinstance(spec, dict):
            spec = {}

        retrieved_items.append(
            {
                "q": q,
                "tenant_id": tid,
                "namespace": ns,
                "domain": q["domain"],
                "pillar": q["_pillar"],
                "system_prompt": DOMAIN_SYSTEM_PROMPTS[q["domain"]],
                "hs_apc_prefix": hs_prefixes[(tid, ns)],
                "effective_context": effective_context,
                "spec": spec,
                "raw_read": raw_read,
            }
        )

    arm_names = ("extrinsic_rag", "activecml_apc_prefix")
    arm_records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arm_names}

    for arm in arm_names:
        print(
            f"[LongMemEval-V2] Running Arm: {arm} ({len(retrieved_items)} questions, RSS={get_process_rss_mb()} MiB)...",
            flush=True,
        )
        for q_idx, item in enumerate(retrieved_items, start=1):
            q = item["q"]
            if arm == "extrinsic_rag":
                sys_content = item["system_prompt"]
                user_text = (
                    f"### Memory context:\n{item['effective_context']}\n\n"
                    f"### Question to answer:\n{q['question']}"
                )
            else:
                sys_content = f"{item['system_prompt']}\n\n{item['hs_apc_prefix']}"
                canonical_delta = str(item["spec"].get("canonical_kv_prefix") or "").strip()
                ctx_parts = []
                if canonical_delta:
                    ctx_parts.append(canonical_delta)
                ctx_parts.append(item["effective_context"])
                user_text = (
                    "### Memory context:\n"
                    + "\n\n".join(ctx_parts)
                    + f"\n\n### Question to answer:\n{q['question']}"
                )

            user_content = _build_lme_user_content(
                text_body=user_text,
                image_rel_path=q.get("image"),
            )
            messages = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": user_content},
            ]
            raw_resp, telemetry = basalt_chat(
                http_client,
                messages=messages,
                max_tokens=384,
                temperature=0.0,
                cache_prompt=True,
                id_slot=0,
                logit_bias=None,
            )
            parsed = extract_boxed_answer(raw_resp)
            if q_idx % 5 == 0 or q_idx == len(retrieved_items):
                print(
                    f"  [{arm}] {q_idx}/{len(retrieved_items)} dom={item['domain']} "
                    f"ptok={telemetry['prompt_tokens']} cache_n={telemetry['cache_n']} "
                    f"prompt_ms={telemetry['prompt_ms']} rss={get_process_rss_mb()}MiB",
                    flush=True,
                )
            arm_records[arm].append(
                {
                    "id": q["id"],
                    "domain": q["domain"],
                    "pillar": item["pillar"],
                    "question_type": q["question_type"],
                    "tenant_id": item["tenant_id"],
                    "namespace": item["namespace"],
                    "question": q["question"],
                    "answer_gold": q["answer"],
                    "eval_function": q["eval_function"],
                    "response_raw": raw_resp,
                    "response_parsed_boxed": parsed,
                    "is_unknown": is_unknown(parsed),
                    "telemetry": telemetry,
                }
            )

    print("[LongMemEval-V2] Scoring predictions via official LME-V2 rubric/judge...", flush=True)
    for arm in arm_names:
        for rec in arm_records[arm]:
            q_eval_name = rec["eval_function"].split("|", 1)[0].strip()
            score_bool = False
            if q_eval_name in LLM_EVAL_FUNCTIONS:
                final_ans = str(rec["response_parsed_boxed"] or rec["response_raw"] or "").strip()
                full_resp = str(rec["response_raw"] or "").strip()
                if final_ans and full_resp:
                    if q_eval_name == "llm_gotchas_checker":
                        j_msgs = build_gotchas_msgs(
                            question_text=rec["question"],
                            reference_answer=str(rec["answer_gold"] or ""),
                            model_full_response=full_resp,
                            model_final_answer=final_ans,
                        )
                    else:
                        j_msgs = build_abs_msgs(
                            question_text=rec["question"],
                            reference_answer=str(rec["answer_gold"] or ""),
                            model_full_response=full_resp,
                            model_final_answer=final_ans,
                        )
                    for _attempt in range(3):
                        try:
                            raw_j, _ = basalt_chat(
                                http_client,
                                messages=j_msgs,
                                max_tokens=256,
                                temperature=0.0,
                                cache_prompt=False,
                                id_slot=1,
                            )
                            lbl, _ = parse_binary(raw_j)
                            score_bool = lbl == 1
                            break
                        except Exception:
                            time.sleep(0.5)
            else:
                try:
                    score_raw = eval_from_spec(
                        rec["eval_function"],
                        rec["response_parsed_boxed"],
                        rec["answer_gold"],
                    )
                    score_bool = score_to_bool(score_raw)
                except Exception:
                    score_bool = False

            if rec["is_unknown"] and q_eval_name not in LLM_EVAL_FUNCTIONS:
                score_bool = False
            rec["judge_score"] = 1.0 if score_bool else 0.0
            rec["eval_name"] = q_eval_name

    arms_summary: dict[str, Any] = {}
    for arm in arm_names:
        recs = arm_records[arm]
        by_pillar: dict[str, Any] = {}
        for pillar in ("static", "dynamic", "procedure", "gotchas", "abstention"):
            p_recs = [r for r in recs if r["pillar"] == pillar]
            score_sum = sum(float(r["judge_score"]) for r in p_recs)
            by_pillar[pillar] = {
                "count": len(p_recs),
                "score": round(score_sum, 2),
                "accuracy_pct": round(100.0 * score_sum / len(p_recs), 2) if p_recs else 0.0,
            }
        overall_sum = sum(float(r["judge_score"]) for r in recs)
        telem = compute_arm_telemetry([r["telemetry"] for r in recs])
        arms_summary[arm] = {
            "total_questions": len(recs),
            "overall_score": round(overall_sum, 2),
            "overall_accuracy_pct": round(100.0 * overall_sum / len(recs), 2) if recs else 0.0,
            "abstention_accuracy_pct": by_pillar["abstention"]["accuracy_pct"],
            "by_pillar": by_pillar,
            "telemetry": telem,
        }

    base_tel = arms_summary["extrinsic_rag"]["telemetry"]
    arm_b_tel = arms_summary["activecml_apc_prefix"]["telemetry"]
    arm_b_tel["ttft_speedup_vs_extrinsic_x"] = (
        round(base_tel["mean_prompt_ms"] / arm_b_tel["mean_prompt_ms"], 2)
        if arm_b_tel["mean_prompt_ms"] > 0
        else 0.0
    )
    base_tel["ttft_speedup_vs_extrinsic_x"] = 1.0

    paired = {
        "activecml_apc_prefix_vs_extrinsic_rag": compute_paired_wtl(
            arm_records["activecml_apc_prefix"],
            arm_records["extrinsic_rag"],
        )
    }

    return {
        "benchmark": "LongMemEval-V2",
        "n_questions": len(questions),
        "namespaces": domain_ns,
        "arms": arms_summary,
        "paired_comparisons": paired,
        "records": arm_records,
    }


# ---------------------------------------------------------------------------
# Telemetry, Paired Statistics & Markdown Reporting
# ---------------------------------------------------------------------------


def compute_arm_telemetry(tels: list[dict[str, Any]]) -> dict[str, Any]:
    if not tels:
        return {
            "mean_prompt_tokens": 0.0,
            "total_prompt_tokens": 0,
            "mean_completion_tokens": 0.0,
            "mean_cache_n": 0.0,
            "total_cache_n": 0,
            "kv_cache_hit_ratio": 0.0,
            "cache_hit_calls": 0,
            "mean_prompt_ms": 0.0,
            "median_prompt_ms": 0.0,
            "mean_wall_ms": 0.0,
        }
    ptoks = [int(t.get("prompt_tokens") or 0) for t in tels]
    ctoks = [int(t.get("completion_tokens") or 0) for t in tels]
    caches = [int(t.get("cache_n") or 0) for t in tels]
    pms = [float(t.get("prompt_ms") or 0.0) for t in tels]
    wms = [float(t.get("wall_ms") or 0.0) for t in tels]
    tot_ptok = sum(ptoks)
    tot_cache = sum(caches)
    return {
        "mean_prompt_tokens": round(statistics.mean(ptoks), 1),
        "total_prompt_tokens": tot_ptok,
        "mean_completion_tokens": round(statistics.mean(ctoks), 1),
        "mean_cache_n": round(statistics.mean(caches), 1),
        "total_cache_n": tot_cache,
        "kv_cache_hit_ratio": round(tot_cache / tot_ptok, 4) if tot_ptok > 0 else 0.0,
        "cache_hit_calls": sum(1 for c in caches if c > 0),
        "mean_prompt_ms": round(statistics.mean(pms), 1),
        "median_prompt_ms": round(statistics.median(pms), 1),
        "mean_wall_ms": round(statistics.mean(wms), 1),
    }


def compute_paired_wtl(
    arm_cand: list[dict[str, Any]],
    arm_ref: list[dict[str, Any]],
) -> dict[str, Any]:
    wins = 0
    ties = 0
    losses = 0
    skipped = 0
    deltas: list[float] = []
    for rc, rr in zip(arm_cand, arm_ref, strict=True):
        sc = rc.get("judge_score")
        sr = rr.get("judge_score")
        if sc is None or sr is None:
            skipped += 1
            continue
        diff = float(sc) - float(sr)
        deltas.append(diff)
        if diff > 1e-6:
            wins += 1
        elif diff < -1e-6:
            losses += 1
        else:
            ties += 1
    n = len(deltas)
    return {
        "n_paired": n,
        "skipped": skipped,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "net_score_delta": round(sum(deltas), 2),
        "mean_score_delta_pct": round(100.0 * sum(deltas) / n, 2) if n else 0.0,
    }


def print_markdown_tables(summary: dict[str, Any]) -> None:
    lp = summary["locomo_plus"]
    print(
        f"\n## Benchmark 1: LoCoMo-Plus (N={lp['n_samples']} Stratified Multi-Turn Paired A/B/C)\n"
    )
    print(
        "| Arm | Overall (%) | Single-Hop | Multi-Hop | Temporal | Common-Sense | Adversarial | Cognitive | Mean Prompt Toks | Mean Cache_N | KV Hit Ratio | Mean Prompt (ms) | TTFT Speedup |"
    )
    print(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for arm_name, adata in lp["arms"].items():
        bc = adata["by_category"]
        t = adata["telemetry"]
        print(
            f"| {arm_name} | {adata['overall_accuracy_pct']:.1f}% | "
            f"{bc['single-hop']['accuracy_pct']:.1f}% | "
            f"{bc['multi-hop']['accuracy_pct']:.1f}% | "
            f"{bc['temporal']['accuracy_pct']:.1f}% | "
            f"{bc['common-sense']['accuracy_pct']:.1f}% | "
            f"{bc['adversarial']['accuracy_pct']:.1f}% | "
            f"{bc['Cognitive']['accuracy_pct']:.1f}% | "
            f"{t['mean_prompt_tokens']:.1f} | "
            f"{t['mean_cache_n']:.1f} | "
            f"{100.0 * t['kv_cache_hit_ratio']:.1f}% | "
            f"{t['mean_prompt_ms']:.1f} | "
            f"{t['ttft_speedup_vs_extrinsic_x']:.2f}x |"
        )

    print("\n### LoCoMo-Plus Cognitive 4-Axis Breakdown\n")
    print("| Arm | Causal | State | Goal | Value |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for arm_name, adata in lp["arms"].items():
        ax = adata["cognitive_axes"]
        print(
            f"| {arm_name} | {ax['causal']['accuracy_pct']:.1f}% | "
            f"{ax['state']['accuracy_pct']:.1f}% | "
            f"{ax['goal']['accuracy_pct']:.1f}% | "
            f"{ax['value']['accuracy_pct']:.1f}% |"
        )

    print("\n### LoCoMo-Plus Paired Win / Tie / Loss\n")
    print("| Comparison | Paired | Wins | Ties | Losses | Mean Delta (%) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for comp_name, wtl in lp["paired_comparisons"].items():
        print(
            f"| {comp_name} | {wtl['n_paired']} | {wtl['wins']} | {wtl['ties']} | "
            f"{wtl['losses']} | {wtl['mean_score_delta_pct']:+.2f}% |"
        )

    lme = summary["longmemeval_v2"]
    print(
        f"\n## Benchmark 2: LongMemEval-V2 (N={lme['n_questions']} Stratified All-5-Pillar Paired A/B)\n"
    )
    print(
        "| Arm | Overall (%) | Static | Dynamic | Procedure | Gotchas | Abstention | Mean Prompt Toks | Mean Cache_N | KV Hit Ratio | Mean Prompt (ms) | TTFT Speedup |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm_name, adata in lme["arms"].items():
        bp = adata["by_pillar"]
        t = adata["telemetry"]
        print(
            f"| {arm_name} | {adata['overall_accuracy_pct']:.1f}% | "
            f"{bp['static']['accuracy_pct']:.1f}% | "
            f"{bp['dynamic']['accuracy_pct']:.1f}% | "
            f"{bp['procedure']['accuracy_pct']:.1f}% | "
            f"{bp['gotchas']['accuracy_pct']:.1f}% | "
            f"{bp['abstention']['accuracy_pct']:.1f}% | "
            f"{t['mean_prompt_tokens']:.1f} | "
            f"{t['mean_cache_n']:.1f} | "
            f"{100.0 * t['kv_cache_hit_ratio']:.1f}% | "
            f"{t['mean_prompt_ms']:.1f} | "
            f"{t['ttft_speedup_vs_extrinsic_x']:.2f}x |"
        )

    print("\n### LongMemEval-V2 Paired Win / Tie / Loss\n")
    for comp_name, wtl in lme["paired_comparisons"].items():
        print(
            f"- **{comp_name}**: {wtl['wins']}W / {wtl['ties']}T / {wtl['losses']}L "
            f"(delta {wtl['mean_score_delta_pct']:+.2f}%)"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run live paired Extrinsic RAG vs. ActiveCML benchmarks on LoCoMo-Plus and LongMemEval-V2."
    )
    p.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    p.add_argument("--locomo-tenant-prefix", default="lp_v31_qwen38")
    p.add_argument("--locomo-n", type=int, default=30)
    p.add_argument("--lme-per-domain-pillar", type=int, default=2)
    p.add_argument(
        "--full-server",
        action="store_true",
        help="Boot full FastAPI/local-embedding server instead of default zero-PyTorch ultra-light Postgres mode.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ultra_light = not args.full_server
    _api_key, admin_key, pg_url = _configure_environment(ultra_light=ultra_light)
    vram_before = query_gpu_vram_mb()

    with httpx.Client(timeout=180.0) as http_client:
        check_basalt_server(http_client)

        if ultra_light:
            retriever = UltraLightPostgresRetriever(pg_url)
            retriever.open()
            if "torch" in sys.modules:
                raise RuntimeError("torch was unexpectedly imported in --ultra-light mode!")
            vram_after_boot = query_gpu_vram_mb()
            print(
                f"[Setup] Ultra-Light Zero-PyTorch mode ready (torch_loaded=False, "
                f"RSS={get_process_rss_mb()} MiB, GPU VRAM={vram_after_boot}).",
                flush=True,
            )
            try:
                locomo_res = run_locomo_ab(
                    http_client,
                    read_fn=retriever.read,
                    facts_fn=retriever.fetch_tenant_facts,
                    count_memories_fn=retriever.count_tenant_memories,
                    tenant_prefix=args.locomo_tenant_prefix,
                    target_total=args.locomo_n,
                )
                # Save incremental checkpoint immediately after LoCoMo-Plus
                args.output_path.parent.mkdir(parents=True, exist_ok=True)
                args.output_path.write_text(
                    json.dumps(
                        {
                            "generated_at_utc": datetime.now(UTC).isoformat(),
                            "mode": "ultra_light_zero_pytorch_postgres_bm25_facts",
                            "status": "locomo_complete_running_lme",
                            "peak_rss_mb": get_process_rss_mb(),
                            "locomo_plus": locomo_res,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

                lme_res = run_longmemeval_ab(
                    http_client,
                    read_fn=retriever.read,
                    facts_fn=retriever.fetch_tenant_facts,
                    per_domain_per_pillar=args.lme_per_domain_pillar,
                )
            finally:
                retriever.close()
        else:
            port = pick_free_port()
            with run_cml_server(port) as cml_url:
                vram_after_boot = query_gpu_vram_mb()

                def _http_read(
                    *,
                    tenant_id: str,
                    query: str,
                    max_results: int = 12,
                    response_format: str = "llm_context",
                    namespace: str | None = None,
                    memory_types: list[str] | None = None,
                ) -> dict[str, Any]:
                    payload: dict[str, Any] = {
                        "query": query,
                        "format": response_format,
                        "max_results": max_results,
                        "fast_mode": True,
                        "target_model": BASALT_MODEL,
                    }
                    if namespace is not None:
                        payload["namespace"] = namespace
                    if memory_types is not None:
                        payload["memory_types"] = memory_types
                    resp = http_client.post(
                        f"{cml_url}/api/v1/memory/read",
                        json=payload,
                        headers={"X-API-Key": admin_key, "X-Tenant-ID": tenant_id},
                        timeout=120.0,
                    )
                    resp.raise_for_status()
                    return dict(resp.json())

                def _http_facts(*, tenant_id: str, limit: int = 200) -> list[dict[str, Any]]:
                    resp = http_client.get(
                        f"{cml_url}/api/v1/dashboard/facts",
                        params={"tenant_id": tenant_id, "current_only": "true", "limit": limit},
                        headers={"X-API-Key": admin_key},
                        timeout=30.0,
                    )
                    resp.raise_for_status()
                    return [
                        dict(x) for x in (resp.json().get("items") or []) if isinstance(x, dict)
                    ]

                def _http_count(tid: str) -> int:
                    resp = http_client.get(
                        f"{cml_url}/api/v1/memory/stats",
                        headers={"X-API-Key": admin_key, "X-Tenant-ID": tid},
                        timeout=15.0,
                    )
                    return (
                        int(resp.json().get("total_memories") or 0)
                        if resp.status_code == 200
                        else 0
                    )

                locomo_res = run_locomo_ab(
                    http_client,
                    read_fn=_http_read,
                    facts_fn=_http_facts,
                    count_memories_fn=_http_count,
                    tenant_prefix=args.locomo_tenant_prefix,
                    target_total=args.locomo_n,
                )
                lme_res = run_longmemeval_ab(
                    http_client,
                    read_fn=_http_read,
                    facts_fn=_http_facts,
                    per_domain_per_pillar=args.lme_per_domain_pillar,
                )

    if ultra_light and "torch" in sys.modules:
        raise RuntimeError("torch was imported during benchmark execution!")

    vram_after_run = query_gpu_vram_mb()
    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "mode": (
            "ultra_light_zero_pytorch_postgres_bm25_facts"
            if ultra_light
            else "full_cml_fastapi_server"
        ),
        "torch_imported": "torch" in sys.modules,
        "peak_rss_mb": get_process_rss_mb(),
        "basalt_server": {"base_url": BASALT_BASE_URL, "model": BASALT_MODEL},
        "gpu_vram_mb": {
            "before_boot": vram_before,
            "after_boot": vram_after_boot,
            "after_benchmark_run": vram_after_run,
        },
        "locomo_plus": locomo_res,
        "longmemeval_v2": lme_res,
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n[Done] Wrote summary JSON to {args.output_path} (final RSS={get_process_rss_mb()} MiB)",
        flush=True,
    )
    print_markdown_tables(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
