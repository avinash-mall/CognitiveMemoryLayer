"""OpenAI chat loop using memory.read (fast_mode) + OpenAI + memory.turn reconsolidation.

Tip: ``from cml import CMLOpenAIHelper`` wraps this exact retrieve-generate-turn
pattern in a single ``.chat()`` helper.
"""

from __future__ import annotations

from typing import Any, cast

from _shared import (
    build_cml_config,
    explain_connection_failure,
    iter_user_inputs,
    openai_settings,
    print_header,
)
from openai import OpenAI

from cml import CognitiveMemoryLayer

EXAMPLE_META = {
    "name": "chat_with_memory",
    "kind": "python",
    "summary": "OpenAI chat loop backed by fast-mode memory.read, LLM generation, and memory.turn reconsolidation.",
    "requires_api": True,
    "requires_api_key": True,
    "requires_base_url": True,
    "requires_admin_key": False,
    "requires_embedded": False,
    "requires_openai": True,
    "requires_anthropic": False,
    "interactive": True,
    "timeout_sec": 120,
}


def main() -> int:
    print_header("CML Chat With Memory")
    openai_config = openai_settings()
    client_kwargs = {"api_key": openai_config["api_key"]}
    if openai_config["base_url"] is not None:
        client_kwargs["base_url"] = openai_config["base_url"]
    openai_client = OpenAI(**client_kwargs)
    session_id = "examples-chat"

    try:
        with CognitiveMemoryLayer(config=build_cml_config(timeout=60.0)) as memory:
            for user_input in iter_user_inputs(
                "You: ",
                default_inputs=[
                    "Remember that I prefer green tea over coffee.",
                    "What drink do I prefer?",
                    "quit",
                ],
            ):
                if user_input.lower() in {"quit", "exit"}:
                    break

                read_result = memory.read(
                    user_input,
                    max_results=8,
                    response_format="llm_context",
                    fast_mode=True,
                )
                constraints_block = read_result.format_invariant_constraints()
                context_parts = [
                    part
                    for part in (constraints_block, read_result.context)
                    if part and part.strip()
                ]
                memory_block = "\n\n".join(context_parts)
                system_prompt = (
                    "You are a helpful assistant with persistent memory. "
                    "Use the provided memory context when it is relevant."
                )
                if memory_block:
                    system_prompt = f"{system_prompt}\n\n{memory_block}"

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input},
                ]
                completion = openai_client.chat.completions.create(
                    model=str(openai_config["model"]),
                    messages=cast("Any", messages),
                )
                assistant_text = completion.choices[0].message.content or ""
                turn = memory.turn(
                    user_message=user_input,
                    assistant_response=assistant_text,
                    session_id=session_id,
                )
                print(f"Assistant: {assistant_text}")
                print(
                    f"Retrieved: {read_result.total_count} | "
                    f"Stored: {turn.memories_stored} | "
                    f"Reconsolidation applied: {turn.reconsolidation_applied}\n"
                )
        return 0
    except Exception as exc:
        print(f"Example failed: {exc}")
        print(explain_connection_failure())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
