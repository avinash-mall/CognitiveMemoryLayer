"""High-throughput Hybrid CLS write_batch() and windowed consolidation example."""

from __future__ import annotations

import asyncio
import time

from _shared import build_cml_config, explain_connection_failure, print_header

from cml import AsyncCognitiveMemoryLayer, MemoryType, WriteBatchTurn

EXAMPLE_META = {
    "name": "bulk_ingestion",
    "kind": "python",
    "summary": "Hybrid CLS write_batch(), windowed consolidation, and semaphore-bounded multi-session ingestion.",
    "requires_api": True,
    "requires_api_key": True,
    "requires_base_url": True,
    "requires_admin_key": False,
    "requires_embedded": False,
    "requires_openai": False,
    "requires_anthropic": False,
    "interactive": False,
    "timeout_sec": 120,
}

CONCURRENCY_LIMIT = 4


def chunk_document(text: str, chunk_size: int = 420) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for word in words:
        current.append(word)
        current_length += len(word) + 1
        if current_length >= chunk_size:
            chunks.append(" ".join(current))
            current = []
            current_length = 0
    if current:
        chunks.append(" ".join(current))
    return chunks


async def ingest_session_batch(
    memory: AsyncCognitiveMemoryLayer,
    semaphore: asyncio.Semaphore,
    *,
    session_id: str,
    chunks: list[str],
    namespace: str,
) -> tuple[int, int]:
    turns = [
        WriteBatchTurn(
            content=chunk,
            memory_type=MemoryType.SEMANTIC_FACT,
            context_tags=["bulk-ingestion", "multi-session"],
        )
        for chunk in chunks
    ]
    async with semaphore:
        batch = await memory.write_batch(
            turns,
            session_id=session_id,
            namespace=namespace,
            eval_mode=True,
        )
        print(
            f"Session {session_id}: turns={batch.turns_processed} "
            f"chunks={batch.chunks_created} outcomes={batch.eval_outcomes}"
        )
        return batch.turns_processed, batch.chunks_created


async def main_async() -> int:
    print_header("CML Bulk Ingestion (Hybrid CLS)")
    session_id = "examples-bulk-ingestion"
    namespace = "bulk-docs"
    source_text = (
        "Artificial intelligence systems can ingest, summarize, retrieve, and revise facts over time. "
        "Memory layers help applications preserve user preferences, long-term constraints, and prior events. "
    ) * 24
    chunks = chunk_document(source_text)
    turns = [
        WriteBatchTurn(
            content=chunk,
            memory_type=MemoryType.SEMANTIC_FACT,
            context_tags=["bulk-ingestion", "document"],
        )
        for chunk in chunks
    ]
    started_at = time.perf_counter()

    try:
        async with AsyncCognitiveMemoryLayer(config=build_cml_config(timeout=60.0)) as memory:
            batch = await memory.write_batch(
                turns,
                session_id=session_id,
                namespace=namespace,
                eval_mode=True,
            )
            print(
                f"Primary batch: turns_processed={batch.turns_processed} "
                f"chunks_created={batch.chunks_created} eval_outcomes={batch.eval_outcomes}"
            )

            consolidation = await memory.consolidate_windowed(
                session_id=session_id,
                namespace=namespace,
            )
            print(
                f"Windowed consolidation: windows={consolidation.windows_processed} "
                f"episodes={consolidation.episodes_consolidated} facts={consolidation.facts_stored}"
            )

            semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
            corpus_sessions = [
                (f"{session_id}-part-{idx}", chunks[idx : idx + 2])
                for idx in range(0, len(chunks), 2)
            ]
            session_stats = await asyncio.gather(
                *[
                    ingest_session_batch(
                        memory,
                        semaphore,
                        session_id=sid,
                        chunks=part_chunks,
                        namespace=namespace,
                    )
                    for sid, part_chunks in corpus_sessions
                ]
            )
            total_turns = batch.turns_processed + sum(t for t, _ in session_stats)
            total_chunks = batch.chunks_created + sum(c for _, c in session_stats)

        elapsed = time.perf_counter() - started_at
        print(f"Processed {total_turns} turns ({total_chunks} chunks) in {elapsed:.2f}s")
        if elapsed > 0:
            print(f"Throughput: {total_turns / elapsed:.2f} turns/sec")
        return 0
    except Exception as exc:
        print(f"Example failed: {exc}")
        print(explain_connection_failure())
        return 1


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
