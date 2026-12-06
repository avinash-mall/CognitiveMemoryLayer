"""Whole-brain v3.2 agent loop with typed observations, preplay simulation, and RPE feedback."""

from __future__ import annotations

import asyncio

from _shared import build_cml_config, explain_connection_failure, print_header

from cml import AsyncCognitiveMemoryLayer, MemoryType

EXAMPLE_META = {
    "name": "agent_integration",
    "kind": "python",
    "summary": "v3.2 whole-brain agent loop: observations, transitions, gotchas, read_safe, simulate, and feedback.",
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


class MemoryAgent:
    def __init__(self, memory: AsyncCognitiveMemoryLayer, agent_id: str) -> None:
        self.memory = memory
        self.agent_id = agent_id
        self.session_id = "examples-agent"

    async def observe(self, observation: str) -> None:
        await self.memory.write(
            observation,
            memory_type=MemoryType.OBSERVATION,
            context_tags=["observation", "deployment"],
            agent_id=self.agent_id,
            session_id=self.session_id,
        )

    async def record_transition(self, transition: str) -> None:
        await self.memory.write(
            transition,
            memory_type=MemoryType.STATE_TRANSITION,
            context_tags=["state_transition", "deployment"],
            agent_id=self.agent_id,
            session_id=self.session_id,
        )

    async def record_gotcha(self, gotcha: str) -> None:
        await self.memory.write(
            gotcha,
            memory_type=MemoryType.GOTCHA,
            context_tags=["gotcha", "deployment"],
            agent_id=self.agent_id,
            session_id=self.session_id,
        )

    async def plan(self, goal: str) -> str:
        result = await self.memory.read_safe(
            goal,
            max_results=5,
            response_format="llm_context",
            fast_mode=True,
        )
        invariants = result.format_invariant_constraints()
        parts = [f"Plan for '{goal}':"]
        if invariants:
            parts.append(invariants)
        if result.working_memory:
            parts.append(f"Working memory items: {len(result.working_memory)}")
        if result.procedural_skills:
            parts.append(f"Procedural skills available: {len(result.procedural_skills)}")
        if result.context:
            parts.append(result.context)
        elif not result.memories:
            parts.append("Proceed without prior context.")
        return "\n".join(parts)

    async def verify_action(self, scenario: str) -> bool:
        sim = await self.memory.simulate(scenario)
        print(
            f"Preplay '{scenario}': compatible={sim.compatible} "
            f"risk_score={sim.risk_score:.2f} adjustment={sim.recommended_adjustment}"
        )
        return sim.compatible

    async def learn_from_outcome(
        self,
        *,
        query: str,
        outcome_reward: float,
        preferred_steps: list[str],
    ) -> None:
        fb = await self.memory.feedback(
            outcome_reward=outcome_reward,
            query=query,
            preferred_steps=preferred_steps,
            session_id=self.session_id,
        )
        print(
            f"Feedback applied: rpe_delta={fb.rpe_delta:.3f} "
            f"procedural_skill_key={fb.procedural_skill_key}"
        )

    async def reflect(self, topic: str) -> None:
        result = await self.memory.read_safe(topic, max_results=5, fast_mode=True)
        print(f"Reflection on '{topic}': {result.total_count} memories")
        for item in result.memories:
            print(f"  - [{item.type}] {item.text}")


async def main_async() -> int:
    print_header("CML Agent Integration (v3.2 Whole-Brain Loop)")
    try:
        async with AsyncCognitiveMemoryLayer(config=build_cml_config()) as memory:
            agent = MemoryAgent(memory, agent_id="agent-001")
            await agent.observe("Deployment pipeline took 15 minutes today.")
            await agent.observe("Three integration tests failed due to container startup timeouts.")
            await agent.record_transition(
                "CI runner pool migrated from shared VMs to ephemeral SSD nodes."
            )
            await agent.record_gotcha(
                "GOTCHA: Never skip database migration verification before canary rollout."
            )

            print(await agent.plan("improve deployment speed safely"))
            await agent.verify_action(
                "Deploy release directly to production without migration check"
            )
            await agent.learn_from_outcome(
                query="improve deployment speed safely",
                outcome_reward=1.0,
                preferred_steps=[
                    "Run database migration verification",
                    "Warm test containers in parallel",
                    "Promote canary after health checks pass",
                ],
            )
            await agent.reflect("deployment")
        return 0
    except Exception as exc:
        print(f"Example failed: {exc}")
        print(explain_connection_failure())
        return 1


def main() -> int:
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
