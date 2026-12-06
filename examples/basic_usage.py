"""CRUD-oriented py-cml v3.2 example with typed writes, namespaces, and invariant formatting."""

from __future__ import annotations

from uuid import UUID

from _shared import build_cml_config, explain_connection_failure, print_header

from cml import CognitiveMemoryLayer, MemoryType

EXAMPLE_META = {
    "name": "basic_usage",
    "kind": "python",
    "summary": "Typed v3.2 writes, NamespacedClient, read, update, stats, and forget flows.",
    "requires_api": True,
    "requires_api_key": True,
    "requires_base_url": True,
    "requires_admin_key": False,
    "requires_embedded": False,
    "requires_openai": False,
    "requires_anthropic": False,
    "interactive": False,
    "timeout_sec": 60,
}


def main() -> int:
    print_header("CML Basic Usage")
    session_id = "examples-basic-usage"
    namespace = "profile-v3"
    try:
        with CognitiveMemoryLayer(config=build_cml_config()) as memory:
            writes: list[tuple[str, MemoryType, list[str], list[dict[str, str]] | None]] = [
                (
                    "The user is Alice and works as a software engineer.",
                    MemoryType.SEMANTIC_FACT,
                    ["identity"],
                    None,
                ),
                (
                    "The user prefers Python for backend work.",
                    MemoryType.PREFERENCE,
                    ["preferences"],
                    None,
                ),
                (
                    "The user is allergic to shellfish and should not receive seafood recommendations.",
                    MemoryType.CONSTRAINT,
                    ["medical", "constraints"],
                    [{"caption": "Medical allergy card: NO SHELLFISH"}],
                ),
                (
                    "On 2026-02-15 the user said they want to learn Rust this year.",
                    MemoryType.EPISODIC_EVENT,
                    ["timeline"],
                    None,
                ),
                (
                    "The user might be interested in machine learning.",
                    MemoryType.HYPOTHESIS,
                    ["inference"],
                    None,
                ),
                (
                    "User transitioned from a monolithic API to microservices in Q1.",
                    MemoryType.STATE_TRANSITION,
                    ["architecture"],
                    None,
                ),
                (
                    "GOTCHA: Always double-check shellfish cross-contamination before recommending restaurants.",
                    MemoryType.GOTCHA,
                    ["medical", "safety"],
                    None,
                ),
            ]

            for text, memory_type, tags, media in writes:
                response = memory.write(
                    text,
                    session_id=session_id,
                    context_tags=tags,
                    memory_type=memory_type,
                    namespace=namespace,
                    eval_mode=True,
                    media=media,
                )
                print(
                    f"Stored {memory_type.value}: success={response.success} "
                    f"eval_outcome={response.eval_outcome} eval_reason={response.eval_reason}"
                )

            namespaced = memory.with_namespace(namespace)
            namespaced.write(
                "Alice prefers dark-mode terminal themes during code reviews.",
                session_id=session_id,
                memory_type=MemoryType.PREFERENCE,
                context_tags=["preferences"],
            )

            filtered = namespaced.read(
                "What programming languages and dietary rules apply to the user?",
                memory_types=[MemoryType.PREFERENCE, MemoryType.CONSTRAINT],
                fast_mode=True,
            )
            print(f"\nFiltered read returned {filtered.total_count} memories")
            for item in filtered.memories:
                print(f"  - [{item.type}] {item.text}")

            llm_ready = namespaced.read(
                "Summarize the user profile, constraints, and recent changes",
                response_format="llm_context",
                fast_mode=True,
            )
            print(f"\nLLM context snippet: {(llm_ready.context or '')[:200]}")
            invariant_block = llm_ready.format_invariant_constraints()
            if invariant_block:
                print(f"\n{invariant_block}")
            print(
                f"\nState transitions: {len(llm_ready.state_transitions)} | "
                f"Gotchas: {len(llm_ready.gotchas)}"
            )

            hypothesis = namespaced.read("machine learning", fast_mode=True)
            if hypothesis.memories:
                memory_id = hypothesis.memories[0].id
                if not isinstance(memory_id, UUID):
                    memory_id = UUID(str(memory_id))
                updated = memory.update(memory_id=memory_id, feedback="correct")
                print(f"\nUpdated hypothesis version -> {updated.version}")

            stats = memory.stats()
            print(f"\nStats by type: {stats.by_type}")

            forgotten = memory.forget(query="learn Rust", action="archive")
            print(f"Archived {forgotten.affected_count} matching memories")
        return 0
    except Exception as exc:
        print(f"Example failed: {exc}")
        print(explain_connection_failure())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
