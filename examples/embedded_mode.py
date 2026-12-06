"""Embedded mode v3.2 example using the in-process CML whole-brain engine."""

from __future__ import annotations

import asyncio
from pathlib import Path

from _shared import print_header

from cml import EmbeddedCognitiveMemoryLayer, MemoryType, WriteBatchTurn

EXAMPLE_META = {
    "name": "embedded_mode",
    "kind": "python",
    "summary": "In-process embedded mode with in-memory and persistent whole-brain v3.2 flows.",
    "requires_api": False,
    "requires_api_key": False,
    "requires_base_url": False,
    "requires_admin_key": False,
    "requires_embedded": True,
    "requires_openai": False,
    "requires_anthropic": False,
    "interactive": False,
    "timeout_sec": 120,
}


async def main_async() -> int:
    print_header("CML Embedded Mode")
    db_path = Path("embedded_example.db")
    try:
        async with EmbeddedCognitiveMemoryLayer(db_path=":memory:") as memory:
            await memory.write("User prefers Python over JavaScript.")
            await memory.write("User uses VS Code as their primary editor.")
            result = await memory.read("development preferences", fast_mode=True)
            print(f"In-memory read returned {result.total_count} memories")

        async with EmbeddedCognitiveMemoryLayer(db_path=str(db_path)) as memory:
            await memory.write(
                "User has a severe shellfish allergy and avoids all seafood.",
                session_id="s1",
                memory_type=MemoryType.CONSTRAINT,
                media=[{"caption": "Allergy alert bracelet: NO SHELLFISH"}],
            )
            batch = await memory.write_batch(
                [
                    WriteBatchTurn(
                        content="User switched to vegetarian meals.",
                        memory_type=MemoryType.STATE_TRANSITION,
                    ),
                    WriteBatchTurn(
                        content="GOTCHA: Always check allergy notes before booking.",
                        memory_type=MemoryType.GOTCHA,
                    ),
                ],
                session_id="s1",
                eval_mode=True,
            )
            print(
                f"Persistent batch processed {batch.turns_processed} turns "
                f"({batch.chunks_created} chunks)"
            )

            summary = await memory.consolidate_windowed(session_id="s1")
            print(
                f"Windowed consolidation: windows={summary.windows_processed} "
                f"episodes={summary.episodes_consolidated} facts={summary.facts_stored}"
            )

            read_res = await memory.read(
                "Where should we book dinner?",
                response_format="llm_context",
                fast_mode=True,
            )
            print(f"Persistent read returned {read_res.total_count} memories")
            invariant_block = read_res.format_invariant_constraints()
            if invariant_block:
                print(invariant_block)
            print(
                f"State transitions: {len(read_res.state_transitions)} | "
                f"Gotchas: {len(read_res.gotchas)}"
            )

            sim = await memory.simulate("Book a shrimp boil table for dinner")
            print(f"Simulation compatible={sim.compatible} risk_score={sim.risk_score:.2f}")

            fb = await memory.feedback(
                outcome_reward=1.0,
                query="Where should we book dinner?",
                preferred_steps=[
                    "Verify dietary constraints",
                    "Select vegetarian-friendly venue",
                ],
            )
            print(
                f"Feedback rpe_delta={fb.rpe_delta:.3f} "
                f"procedural_skill_key={fb.procedural_skill_key}"
            )

        async with EmbeddedCognitiveMemoryLayer(db_path=str(db_path)) as memory:
            reopened = await memory.read("vegetarian meals allergy", fast_mode=True)
            print(f"Reopened persistent read returned {reopened.total_count} memories")
        return 0
    finally:
        for sidecar in (
            db_path,
            Path(f"{db_path}-wal"),
            Path(f"{db_path}-shm"),
            Path(f"{db_path}-journal"),
        ):
            if sidecar.exists():
                sidecar.unlink()


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
