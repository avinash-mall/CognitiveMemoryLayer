"""OpenAI integration helper for py-cml. Use OPENAI_MODEL or LLM_INTERNAL__MODEL in .env for model."""

from __future__ import annotations

import os
from typing import Any

from cml.client import CognitiveMemoryLayer
from cml.integrations.slot_provenance import enforce_slot_provenance


class CMLOpenAIHelper:
    """Helper for integrating CML memory with OpenAI chat completions.

    Example:
        from openai import OpenAI
        from cml import CognitiveMemoryLayer
        from cml.integrations import CMLOpenAIHelper

        memory = CognitiveMemoryLayer(api_key="...")
        openai_client = OpenAI()
        helper = CMLOpenAIHelper(memory, openai_client)

        response = helper.chat("What should I eat tonight?", session_id="s1")
    """

    def __init__(
        self,
        memory_client: CognitiveMemoryLayer,
        openai_client: Any,
        *,
        model: str | None = None,
        enable_intrinsic: bool = False,
        vllm_lora_routing: bool = False,
    ) -> None:
        self.memory = memory_client
        self.openai = openai_client
        self.model = (
            model or os.environ.get("OPENAI_MODEL") or os.environ.get("LLM_INTERNAL__MODEL") or ""
        )
        self.enable_intrinsic = enable_intrinsic
        self.vllm_lora_routing = vllm_lora_routing
        self.last_slot_violations: list[dict[str, Any]] = []

    def chat(
        self,
        user_message: str,
        *,
        session_id: str | None = None,
        system_prompt: str = "You are a helpful assistant.",
        extra_messages: list[dict[str, Any]] | None = None,
    ) -> str:
        """Send a message with automatic memory context.

        1. Retrieves relevant memories via read().
        2. Injects them into the system prompt (plus optional ActiveCML APC prefix / logit_bias).
        3. Calls OpenAI chat completion.
        4. Stores the exchange for future recall.

        Args:
            user_message: The user's message.
            session_id: Optional session ID for conversation continuity.
            system_prompt: Base system prompt (memories are appended).
            extra_messages: Optional list of {role, content} messages before the user message.

        Returns:
            The assistant's reply text.
        """
        if not self.model:
            raise ValueError(
                "Model not set; pass model= to CMLOpenAIHelper() or set OPENAI_MODEL or LLM_INTERNAL__MODEL in .env"
            )

        # Retrieve context only (no store) to avoid duplicating the user message
        read_kwargs: dict[str, Any] = {
            "query": user_message,
            "max_results": 10,
            "response_format": "llm_context",
        }
        if self.enable_intrinsic:
            read_kwargs["target_model"] = self.model
        read_result = self.memory.read(**read_kwargs)
        memory_context = read_result.llm_context or read_result.context or ""

        system_content = f"{system_prompt}\n\n## Relevant Memories\n{memory_context}"
        create_kwargs: dict[str, Any] = {}
        effective_model = self.model

        if self.enable_intrinsic:
            prefix = read_result.synaptic_kv_prefix
            if prefix and not memory_context.strip().startswith(prefix.strip()):
                system_content = f"{prefix.strip()}\n\n{system_content}"
            if read_result.logit_bias:
                create_kwargs["logit_bias"] = read_result.logit_bias
            if self.vllm_lora_routing:
                lora_id = (read_result.intrinsic_injection or {}).get("lora_adapter_id")
                if lora_id:
                    effective_model = str(lora_id)

        self.last_slot_violations = []
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
        if extra_messages:
            sanitized_extra, slot_violations = enforce_slot_provenance(
                extra_messages,
                allow_system_role=True,
                strip_custom_keys=True,
            )
            self.last_slot_violations = slot_violations
            messages.extend(sanitized_extra)
        messages.append({"role": "user", "content": user_message})

        response = self.openai.chat.completions.create(
            model=effective_model,
            messages=messages,
            **create_kwargs,
        )
        assistant_message = response.choices[0].message.content or ""

        # Store the full exchange once
        turn_kwargs: dict[str, Any] = {
            "user_message": user_message,
            "assistant_response": assistant_message,
            "session_id": session_id,
        }
        if self.enable_intrinsic:
            turn_kwargs["target_model"] = self.model
        self.memory.turn(**turn_kwargs)

        return assistant_message
