import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from evaluation.harness import (
    build_messages,
    build_reader_request,
    call_reader_model_async,
    extract_row_logit_bias,
    generate_all_reader_outputs,
    load_trajectories,
    truncate_memory_context,
)
from evaluation.run_eval import build_memory_config
from memory_modules.cml_memory import CMLMemory, _cap_canonical_kv_prefix
from memory_modules.memory import Memory


def make_reader_args() -> argparse.Namespace:
    return argparse.Namespace(
        model="Qwen/Qwen3.5-9B",
        base_url="http://localhost:8023/v1",
        timeout_seconds=120.0,
        max_completion_tokens=1024,
        reasoning_effort=None,
        temperature=0.6,
        top_p=0.95,
        presence_penalty=None,
        top_k=20,
        repetition_penalty=None,
        reader_enable_thinking=True,
    )


def make_cml_args(method: str = "cml") -> argparse.Namespace:
    return argparse.Namespace(
        method=method,
        memory_context_max_tokens=200000,
        trajectory_pool_root=None,
        cml_base_url="http://127.0.0.1:8000",
        cml_api_key_env="CML_API_KEY",
        cml_tenant_prefix="lme2v2",
        controller_model="Qwen/Qwen3.5-9B",
        controller_base_url="http://localhost:8023/v1",
        controller_api_key_env="OPENAI_API_KEY",
    )


class ActiveCmlLogitBiasTest(unittest.TestCase):
    def test_extract_row_logit_bias_modes(self) -> None:
        base_bias = {"123": 1.5, "456": -2}
        for mode in ("off", "prefix"):
            with self.subTest(mode=mode):
                row = {
                    "memory_post_query_metadata": {
                        "intrinsic_mode": mode,
                        "intrinsic_injection": {"logit_bias": base_bias},
                    }
                }
                self.assertIsNone(extract_row_logit_bias(row))

        for mode in ("logit", "full", " LOGIT ", "Full"):
            with self.subTest(mode=mode):
                row = {
                    "memory_post_query_metadata": {
                        "intrinsic_mode": mode,
                        "intrinsic_injection": {"logit_bias": base_bias},
                    }
                }
                self.assertEqual(
                    extract_row_logit_bias(row),
                    {"123": 1.5, "456": -2.0},
                )

        self.assertIsNone(extract_row_logit_bias({}))
        self.assertIsNone(
            extract_row_logit_bias(
                {
                    "memory_post_query_metadata": {
                        "intrinsic_mode": "logit",
                        "intrinsic_injection": {"logit_bias": {}},
                    }
                }
            )
        )

    def test_build_reader_request_with_and_without_logit_bias(self) -> None:
        args = make_reader_args()
        messages = [{"role": "user", "content": "hello"}]

        req_without = build_reader_request(args, messages)
        self.assertNotIn("logit_bias", req_without)

        req_none = build_reader_request(args, messages, logit_bias=None)
        self.assertNotIn("logit_bias", req_none)

        req_empty = build_reader_request(args, messages, logit_bias={})
        self.assertNotIn("logit_bias", req_empty)

        bias = {"101": 2.5, "202": -1.0}
        req_with = build_reader_request(args, messages, logit_bias=bias)
        self.assertEqual(req_with["logit_bias"], {"101": 2.5, "202": -1.0})
        self.assertIsNot(req_with["logit_bias"], bias)

    def test_build_memory_config_propagates_intrinsic_env_vars(self) -> None:
        for method in ("cml", "cml_fast"):
            with self.subTest(method=method):
                with patch.dict(
                    os.environ,
                    {
                        "CML_INTRINSIC_MODE": "  LOGIT ",
                        "CML_INTRINSIC_TARGET_MODEL": " Qwen/Qwen3.5-9B ",
                    },
                    clear=False,
                ):
                    cfg = build_memory_config(make_cml_args(method), Path("/tmp"))
                cml_params = cfg["memory_params"]["cml_params"]
                self.assertEqual(cml_params["intrinsic_mode"], "logit")
                self.assertEqual(cml_params["target_model"], "Qwen/Qwen3.5-9B")

                with patch.dict(
                    os.environ,
                    {
                        "CML_INTRINSIC_MODE": "   ",
                        "CML_INTRINSIC_TARGET_MODEL": "",
                    },
                    clear=False,
                ):
                    cfg_unset = build_memory_config(make_cml_args(method), Path("/tmp"))
                cml_params_unset = cfg_unset["memory_params"]["cml_params"]
                self.assertNotIn("intrinsic_mode", cml_params_unset)
                self.assertNotIn("target_model", cml_params_unset)

    def test_load_trajectories_streams_and_filters_only_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            traj_path = Path(temp_dir) / "trajectories.jsonl"
            traj_path.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "t1", "payload": "keep-1"}),
                        "",
                        json.dumps({"id": "t2", "payload": "skip-2"}),
                        json.dumps({"id": "t3", "payload": "keep-3"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            filtered = load_trajectories(str(traj_path), only_ids={"t1", "t3"})
            self.assertEqual(set(filtered.keys()), {"t1", "t3"})
            self.assertEqual(filtered["t1"]["payload"], "keep-1")
            self.assertEqual(filtered["t3"]["payload"], "keep-3")

            unfiltered = load_trajectories(str(traj_path))
            self.assertEqual(set(unfiltered.keys()), {"t1", "t2", "t3"})

            dup_path = Path(temp_dir) / "dup.jsonl"
            dup_path.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "t2", "payload": "a"}),
                        json.dumps({"id": "t2", "payload": "b"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                load_trajectories(str(dup_path), only_ids={"t1"})

    def test_build_messages_include_api_messages_false_skips_image_reads(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            img_a = Path(temp_dir) / "ctx.png"
            img_b = Path(temp_dir) / "query.png"
            img_a.write_bytes(b"\x89PNG\r\n\x1a\nctx")
            img_b.write_bytes(b"\x89PNG\r\n\x1a\nquery")

            with patch("evaluation.harness.to_data_url") as mock_data_url:
                messages, messages_for_log = build_messages(
                    system_prompt="Sys",
                    question_text="Where?",
                    image_path=str(img_b),
                    memory_context=[
                        {"type": "text", "value": "fact"},
                        {"type": "image", "value": str(img_a)},
                    ],
                    include_api_messages=False,
                )
            mock_data_url.assert_not_called()
            self.assertEqual(messages, [])
            self.assertEqual(messages_for_log[0], {"role": "system", "content": "Sys"})
            self.assertEqual(
                messages_for_log[1]["content"],
                [
                    {"type": "text", "text": "### Memory context:\n"},
                    {"type": "text", "text": "fact"},
                    {"type": "image_path", "image_path": str(img_a)},
                    {"type": "text", "text": "\n\n### Question to answer:\nWhere?"},
                    {"type": "image_path", "image_path": str(img_b)},
                ],
            )

            full_messages, _ = build_messages(
                system_prompt="Sys",
                question_text="Where?",
                image_path=str(img_b),
                memory_context=[
                    {"type": "text", "value": "fact"},
                    {"type": "image", "value": str(img_a)},
                ],
                include_api_messages=True,
            )
            self.assertEqual(len(full_messages), 2)
            self.assertEqual(full_messages[1]["content"][2]["type"], "image_url")
            self.assertTrue(
                full_messages[1]["content"][2]["image_url"]["url"].startswith("data:image/png;base64,")
            )

    def test_finalize_inserts_default_and_cml_delegation(self) -> None:
        class DummyMemory(Memory):
            memory_type = "dummy"

            def insert(self, trajectory: dict[str, object]) -> None:
                _ = trajectory

            def query(
                self,
                query: str,
                query_image: str | None = None,
            ) -> list[dict[str, str]]:
                _ = query, query_image
                return []

        dummy = DummyMemory({})
        self.assertIsNone(dummy.finalize_inserts())

        cml = object.__new__(CMLMemory)
        flush_mock = MagicMock()
        cml._flush_pending_cml_turns = flush_mock  # type: ignore[method-assign]
        cml.finalize_inserts()
        flush_mock.assert_called_once_with()

    def test_cap_canonical_kv_prefix_bounds_oversized_block(self) -> None:
        short_block = (
            "<synaptic_memory_kv_prefix>\n"
            "[ENGRAM:fact:k1] Short memory fact.\n"
            "</synaptic_memory_kv_prefix>"
        )
        self.assertEqual(_cap_canonical_kv_prefix(short_block), short_block)

        engram_lines = [
            f"[ENGRAM:episode:k{idx:03d}] " + ("word " * 25).strip()
            for idx in range(30)
        ]
        oversized_block = "\n".join(
            [
                "<synaptic_memory_kv_prefix>",
                *engram_lines,
                "</synaptic_memory_kv_prefix>",
            ]
        )
        self.assertGreater(len(oversized_block), 1400)
        capped = _cap_canonical_kv_prefix(oversized_block)
        self.assertLessEqual(len(capped), 1400)
        self.assertTrue(capped.startswith("<synaptic_memory_kv_prefix>\n"))
        self.assertTrue(capped.endswith("\n</synaptic_memory_kv_prefix>"))
        inner_lines = capped.splitlines()[1:-1]
        self.assertGreaterEqual(len(inner_lines), 1)
        for line in inner_lines:
            self.assertIn(line, engram_lines)

        single_huge_engram = "\n".join(
            [
                "<synaptic_memory_kv_prefix>",
                "[ENGRAM:fact:huge] " + ("x" * 2000),
                "</synaptic_memory_kv_prefix>",
            ]
        )
        capped_single = _cap_canonical_kv_prefix(single_huge_engram)
        self.assertLessEqual(len(capped_single), 1400)
        self.assertTrue(capped_single.startswith("<synaptic_memory_kv_prefix>\n[ENGRAM:"))
        self.assertTrue(capped_single.endswith("\n</synaptic_memory_kv_prefix>"))

    def test_truncate_memory_context_preserves_premise_check_before_tail_slices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem = CMLMemory(
                {
                    "workspace_dir": str(Path(tmp_dir) / "ws"),
                    "cml_params": {
                        "base_url": "http://127.0.0.1:8000",
                        "api_key": "test-key",
                        "enable_windowed_consolidation": False,
                        "intrinsic_mode": "full",
                        "intrinsic_target_model": "qwen4-35b-a3b",
                    },
                    "retrieval_params": {
                        "enable_query_expansion": False,
                        "enable_vision_query": False,
                        "max_workflows": 3,
                        "max_state_slices": 3,
                        "slice_radius": 0,
                    },
                }
            )
            mem._cml_write_batch = MagicMock()  # type: ignore[method-assign]
            mem._cml_consolidate_windowed = MagicMock()  # type: ignore[method-assign]
            for idx, (tid, title, btn) in enumerate(
                [
                    ("traj_inc", "Incident | ServiceNow", "Update"),
                    ("traj_d1", "Catalog | ServiceNow", "Order Now"),
                    ("traj_d2", "Users | ServiceNow", "New User"),
                ]
            ):
                mem.insert(
                    {
                        "id": tid,
                        "goal": f"Inspect {title}",
                        "outcome": "SUCCESS",
                        "states": [
                            {
                                "state_index": 0,
                                "step": 0,
                                "url": f"https://dev.service-now.com/page_{idx}",
                                "text": (
                                    f"[1] RootWebArea '{title}', focused\n"
                                    f"[10] button '{btn}'\n"
                                    + "\n".join(
                                        f"[{20 + j}] StaticText 'Filler row {j} content'"
                                        for j in range(18)
                                    )
                                ),
                                "action": None,
                                "thoughts": "",
                            }
                        ],
                    }
                )
            mem._cml_read_with_meta = MagicMock(  # type: ignore[method-assign]
                return_value=(
                    [
                        {
                            "text": "Incident page",
                            "relevance": 0.92,
                            "type": "observation",
                            "metadata": {
                                "trajectory_id": "traj_inc",
                                "lme_kind": "state",
                                "state_index": 0,
                            },
                        },
                        {
                            "text": "Catalog page",
                            "relevance": 0.85,
                            "type": "observation",
                            "metadata": {
                                "trajectory_id": "traj_d1",
                                "lme_kind": "state",
                                "state_index": 0,
                            },
                        },
                        {
                            "text": "Users page",
                            "relevance": 0.80,
                            "type": "observation",
                            "metadata": {
                                "trajectory_id": "traj_d2",
                                "lme_kind": "state",
                                "state_index": 0,
                            },
                        },
                    ],
                    [],
                    [],
                    {
                        "intrinsic_injection": {
                            "canonical_kv_prefix": (
                                "<synaptic_memory_kv_prefix>\n"
                                "[ENGRAM:procedure:inc] ServiceNow Incident workflow\n"
                                "</synaptic_memory_kv_prefix>"
                            ),
                            "logit_bias": {"123": 1.2},
                        }
                    },
                )
            )
            memory_context = mem.query(
                "On the ServiceNow Incident page, how do I click the 'Quantum Teleport' button?"
            )

        # Untruncated output retains bottom-anchored recency block
        self.assertTrue(
            memory_context[-1]["value"].startswith(
                "## Metacognitive Source-Monitoring & Premise Check"
            )
        )

        def fake_count_tokens(items: list[dict[str, str]], loaded_images: list[object]) -> int:
            _ = loaded_images
            return sum(len(item["value"]) for item in items)

        # Budget fits prefix + primacy verifier + workflows + Slice 1, slicing off Slice 2/3 & bottom block
        prefix_len_through_slice1 = sum(len(item["value"]) for item in memory_context[:4])
        with patch("evaluation.harness.count_memory_context_tokens", side_effect=fake_count_tokens):
            truncated, orig_tokens, trunc_tokens = truncate_memory_context(
                memory_context,
                max_tokens=prefix_len_through_slice1 + 10,
                question_id="q-trunc",
            )

        self.assertGreater(orig_tokens, trunc_tokens)
        self.assertEqual(len(truncated), 4)
        joined_truncated = "\n".join(item["value"] for item in truncated)
        self.assertIn("<synaptic_memory_kv_prefix>", joined_truncated)
        self.assertIn("[DIAGNOSTIC CONTRADICTION]", joined_truncated)
        self.assertIn("Quantum Teleport", joined_truncated)
        self.assertIn("Observed Premise Disconfirmation (Recall-to-Reject)", joined_truncated)
        self.assertIn("True Unobserved Target", joined_truncated)
        self.assertNotIn("UI State Slice 2", joined_truncated)
        self.assertNotIn("UI State Slice 3", joined_truncated)


class ActiveCmlLogitBiasAsyncTest(unittest.IsolatedAsyncioTestCase):
    async def test_call_reader_model_async_retries_without_logit_bias_on_rejection(self) -> None:
        class StatusError(Exception):
            def __init__(self, message: str, status_code: int | None = None) -> None:
                super().__init__(message)
                self.status_code = status_code

        for exc in (
            StatusError("bad request", status_code=400),
            StatusError("unprocessable", status_code=422),
            StatusError("unsupported parameter: logit_bias", status_code=500),
        ):
            with self.subTest(exc=str(exc), status_code=exc.status_code):
                seen_kwargs: list[dict[str, object]] = []

                async def create(
                    *,
                    _exc: StatusError = exc,
                    _seen: list[dict[str, object]] = seen_kwargs,
                    **kwargs: object,
                ) -> object:
                    _seen.append(dict(kwargs))
                    if len(_seen) == 1:
                        raise _exc
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
                        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    )

                client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=create))
                )
                text, usage = await call_reader_model_async(
                    client,  # type: ignore[arg-type]
                    make_reader_args(),
                    [{"role": "user", "content": "hi"}],
                    logit_bias={"42": 1.25},
                )
                self.assertEqual(text, "answer")
                self.assertEqual(usage, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
                self.assertEqual(len(seen_kwargs), 2)
                self.assertEqual(seen_kwargs[0]["logit_bias"], {"42": 1.25})
                self.assertNotIn("logit_bias", seen_kwargs[1])

    async def test_call_reader_model_async_does_not_swallow_unrelated_errors(self) -> None:
        class StatusError(Exception):
            def __init__(self, message: str, status_code: int) -> None:
                super().__init__(message)
                self.status_code = status_code

        calls = 0

        async def create(**kwargs: object) -> object:
            nonlocal calls
            _ = kwargs
            calls += 1
            raise StatusError("not found", status_code=404)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with self.assertRaises(StatusError):
            await call_reader_model_async(
                client,  # type: ignore[arg-type]
                make_reader_args(),
                [{"role": "user", "content": "hi"}],
                logit_bias={"42": 1.25},
            )
        self.assertEqual(calls, 1)

    async def test_call_reader_model_async_retries_transient_500(self) -> None:
        class StatusError(Exception):
            def __init__(self, message: str, status_code: int) -> None:
                super().__init__(message)
                self.status_code = status_code

        seen_kwargs: list[dict[str, object]] = []

        async def create(**kwargs: object) -> object:
            seen_kwargs.append(dict(kwargs))
            if len(seen_kwargs) < 3:
                raise StatusError("RAM critical", status_code=500)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="recovered"))],
                usage=SimpleNamespace(prompt_tokens=8, completion_tokens=3, total_tokens=11),
            )

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with patch("evaluation.harness.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            text, usage = await call_reader_model_async(
                client,  # type: ignore[arg-type]
                make_reader_args(),
                [{"role": "user", "content": "hi"}],
                logit_bias={"42": 1.25},
            )
        self.assertEqual(text, "recovered")
        self.assertEqual(usage, {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11})
        self.assertEqual(len(seen_kwargs), 3)
        self.assertEqual(seen_kwargs[2]["logit_bias"], {"42": 1.25})
        self.assertEqual([call.args[0] for call in mock_sleep.await_args_list], [2.0, 4.0])

        seen_fail = 0

        async def always_500(**kwargs: object) -> object:
            nonlocal seen_fail
            _ = kwargs
            seen_fail += 1
            raise StatusError("RAM critical", status_code=500)

        failing_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=always_500))
        )
        with (
            patch("evaluation.harness.asyncio.sleep", new_callable=AsyncMock) as mock_sleep_fail,
            self.assertRaises(StatusError),
        ):
            await call_reader_model_async(
                failing_client,  # type: ignore[arg-type]
                make_reader_args(),
                [{"role": "user", "content": "hi"}],
            )
        self.assertEqual(seen_fail, 4)
        self.assertEqual(
            [call.args[0] for call in mock_sleep_fail.await_args_list],
            [2.0, 4.0, 6.0],
        )

    async def test_generate_all_reader_outputs_rebuilds_messages_lazily_and_compacts_checkpoint(
        self,
    ) -> None:
        args = make_reader_args()
        args.reader_max_concurrent_requests = 2
        args.api_key_env = "OPENAI_API_KEY"
        args.api_key_file = None
        args.domain = "web"

        seen_calls: list[dict[str, object]] = []

        async def create(**kwargs: object) -> object:
            seen_calls.append(dict(kwargs))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="\\boxed{42}"))],
                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4, total_tokens=16),
            )

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=AsyncMock(),
        )
        prompt_rows = [
            {
                "question_id": "q-cached",
                "question_text": "Cached?",
                "question_image": None,
                "memory_context": [{"type": "text", "value": "cached ctx"}],
                "memory_post_query_metadata": None,
            },
            {
                "question_id": "q-lazy",
                "question_text": "What is the answer?",
                "question_image": None,
                "memory_context": [{"type": "text", "value": "fact: 42"}],
                "memory_post_query_metadata": {
                    "intrinsic_mode": "logit",
                    "intrinsic_injection": {"logit_bias": {"99": 1.5}},
                },
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            ckpt_path = Path(temp_dir) / "reader_outputs.checkpoint.jsonl"
            ckpt_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "question_id": "q-cached",
                                "output": {
                                    "response_raw": "",
                                    "response_parsed_boxed": "",
                                    "is_unknown": False,
                                    "usage": {
                                        "prompt_tokens": 0,
                                        "completion_tokens": 0,
                                        "total_tokens": 0,
                                    },
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "question_id": "q-cached",
                                "output": {
                                    "response_raw": "\\boxed{cached}",
                                    "response_parsed_boxed": "cached",
                                    "is_unknown": False,
                                    "usage": {
                                        "prompt_tokens": 5,
                                        "completion_tokens": 2,
                                        "total_tokens": 7,
                                    },
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "question_id": "q-lazy",
                                "output": {
                                    "response_raw": "",
                                    "response_parsed_boxed": "",
                                    "is_unknown": False,
                                    "usage": {
                                        "prompt_tokens": 0,
                                        "completion_tokens": 0,
                                        "total_tokens": 0,
                                    },
                                },
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with patch("evaluation.harness.create_async_client", return_value=client):
                outputs = await generate_all_reader_outputs(
                    args,
                    prompt_rows,
                    system_prompt="System prompt.",
                    checkpoint_path=ckpt_path,
                )

            self.assertEqual(outputs["q-cached"]["response_parsed_boxed"], "cached")
            self.assertEqual(outputs["q-lazy"]["response_parsed_boxed"], "42")
            self.assertEqual(len(seen_calls), 1)
            self.assertEqual(seen_calls[0]["logit_bias"], {"99": 1.5})
            msgs = seen_calls[0]["messages"]
            self.assertEqual(msgs[0], {"role": "system", "content": "System prompt."})
            self.assertIn("fact: 42", msgs[1]["content"][1]["text"])
            self.assertIn("What is the answer?", msgs[1]["content"][2]["text"])
            self.assertNotIn("messages", prompt_rows[1])

            compacted_lines = [
                json.loads(line)
                for line in ckpt_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(compacted_lines), 2)
            self.assertEqual([item["question_id"] for item in compacted_lines], ["q-cached", "q-lazy"])
            client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
