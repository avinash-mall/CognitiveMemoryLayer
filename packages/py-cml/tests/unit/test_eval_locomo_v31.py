"""Unit tests for v3.1 LoCoMo-Plus & cml-eval capabilities."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import cml.eval.cli as cli
from cml.eval import locomo
from cml.eval.compare import compare_locomo_scores
from cml.eval.config import (
    LEGACY_JUDGE_SUMMARY_FILENAME,
    SUMMARY_FILENAME,
    WRITE_GATE_AUDIT_FILENAME,
    resolve_summary_path,
)
from cml.eval.report import generate_locomo_report
from cml.eval.types import EvalPipelineConfig, LocomoConfig, LocomoEvalConfig
from cml.eval.validate import validate_outputs


def _load_unified_input_module():
    repo_root = Path(__file__).resolve().parents[4]
    mod_path = repo_root / "evaluation" / "locomo_plus" / "data" / "unified_input.py"
    spec = importlib.util.spec_from_file_location("test_unified_input_mod", mod_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestUnifiedInputAndCognitiveEnrichment:
    def test_unified_input_preserves_relation_type_and_cue_dialogue(self, tmp_path: Path) -> None:
        mod = _load_unified_input_module()
        locomo_data = [
            {
                "conversation": {
                    "speaker_a": "Alice",
                    "speaker_b": "Bob",
                    "session_1_date_time": "January 15, 2024",
                    "session_1": [
                        {"speaker": "Alice", "text": "I hurt my ankle hiking."},
                        {"speaker": "Bob", "text": "Take it easy this week!"},
                    ],
                },
                "qa": [
                    {
                        "question": "How did Alice get hurt?",
                        "category": 4,
                        "answer": "Hiking",
                        "evidence": ["D1:1"],
                    }
                ],
            }
        ]
        plus_data = [
            {
                "relation_type": "Causal",
                "cue_dialogue": "A: I got food poisoning from oysters.\nB: Oh no, avoid raw seafood!",
                "trigger_query": "A: Want to try the raw bar tonight?",
                "time_gap": "two weeks later",
            },
            {
                "relation_type": "goal_constraint",
                "cue_dialogue": "A: I am saving up for a marathon trip to Tokyo.",
                "trigger_query": "B: Let's splurge on designer jackets.",
                "time_gap": "one month later",
            },
        ]
        (tmp_path / "locomo10.json").write_text(json.dumps(locomo_data), encoding="utf-8")
        (tmp_path / "locomo_plus.json").write_text(json.dumps(plus_data), encoding="utf-8")

        samples = mod.build_unified_samples(tmp_path)
        assert len(samples) == 3

        factual = samples[0]
        assert factual["category"] == "single-hop"
        assert factual["evidence_dia_ids"] == ["D1:1"]

        cog_causal = samples[1]
        assert cog_causal["category"] == "Cognitive"
        assert cog_causal["relation_type"] == "causal"
        assert "oysters" in cog_causal["cue_dialogue"]
        assert cog_causal["time_gap"] == "two weeks later"

        cog_goal = samples[2]
        assert cog_goal["category"] == "Cognitive"
        assert cog_goal["relation_type"] == "goal"
        assert "marathon" in cog_goal["cue_dialogue"]

    def test_auto_enrichment_matches_locomo_plus_json(self, tmp_path: Path) -> None:
        plus_items = [
            {
                "relation_type": "state",
                "cue_dialogue": "A: I quit my corporate job and moved to Lisbon.",
                "trigger_query": "A: Mondays feel so different now.",
                "time_gap": "three weeks later",
            },
            {
                "relation_type": "value",
                "cue_dialogue": "B: I am strictly vegan for animal welfare.",
                "trigger_query": "A: Should we book the steakhouse?",
                "time_gap": "five days later",
            },
        ]
        (tmp_path / "locomo_plus.json").write_text(json.dumps(plus_items), encoding="utf-8")
        unified_path = tmp_path / "unified_input_samples_v2.json"
        samples = [
            {
                "category": "Cognitive",
                "trigger": "Alice: Mondays feel so different now.",
                "evidence": "Alice: I quit my corporate job and moved to Lisbon.",
            },
            {
                "category": "Cognitive",
                "trigger": "A: Should we book the steakhouse?",
                "evidence": "Bob: I am strictly vegan for animal welfare.",
            },
        ]
        enriched = locomo.enrich_cognitive_samples(
            samples, unified_file=unified_path, repo_root=tmp_path
        )
        assert enriched[0]["relation_type"] == "state"
        assert enriched[0]["time_gap"] == "three weeks later"
        assert "moved to Lisbon" in enriched[0]["cue_dialogue"]
        assert enriched[1]["relation_type"] == "value"
        assert enriched[1]["time_gap"] == "five days later"

    def test_infer_cognitive_axis_fallback_when_locomo_plus_absent(self, tmp_path: Path) -> None:
        assert (
            locomo._infer_cognitive_axis(
                "Want peanut brittle?", "I had an allergic reaction and went to the hospital."
            )
            == "causal"
        )
        assert (
            locomo._infer_cognitive_axis(
                "Still commuting downtown?", "I quit my old firm and moved to Seattle."
            )
            == "state"
        )
        assert (
            locomo._infer_cognitive_axis(
                "Want to skip the gym?", "I am training for a marathon and saving up for gear."
            )
            == "goal"
        )
        assert (
            locomo._infer_cognitive_axis(
                "Try leather boots?", "I am strictly vegan on ethical principles."
            )
            == "value"
        )

        samples = [
            {
                "category": "Cognitive",
                "trigger": "A: Try leather boots?",
                "evidence": "B: I am strictly vegan on ethical principles.",
            }
        ]
        enriched = locomo.enrich_cognitive_samples(
            samples, unified_file=tmp_path / "u.json", repo_root=tmp_path
        )
        assert enriched[0]["relation_type"] == "value"


class TestServerPreflightAndCliFlags:
    def _mock_session(self, health_resp: MagicMock, comp_resp: MagicMock | Exception):
        session = MagicMock()

        def _get(url: str, headers=None, timeout=15):
            if url.endswith("/api/v1/health"):
                return health_resp
            if url.endswith("/api/v1/dashboard/components"):
                if isinstance(comp_resp, Exception):
                    raise comp_resp
                return comp_resp
            raise AssertionError(f"Unexpected URL: {url}")

        session.get.side_effect = _get
        return session

    def test_preflight_healthy_and_non_admin_403_passes(self) -> None:
        h_resp = MagicMock(status_code=200)
        h_resp.json.return_value = {"status": "healthy"}
        c_resp = MagicMock(status_code=403)
        session = self._mock_session(h_resp, c_resp)

        with patch.object(locomo, "_get_session", return_value=session):
            res = locomo.check_server_preflight("http://localhost:8000", "eval-key", False)
        assert res["ok"] is True
        assert res["degraded"] is False

    def test_preflight_component_error_fails_unless_allow_degraded(self) -> None:
        h_resp = MagicMock(status_code=200)
        h_resp.json.return_value = {"status": "healthy"}
        c_resp = MagicMock(status_code=200)
        c_resp.json.return_value = {
            "components": [
                {"name": "postgres", "status": "ok"},
                {"name": "neo4j", "status": "error"},
            ]
        }
        session = self._mock_session(h_resp, c_resp)

        with (
            patch.object(locomo, "_get_session", return_value=session),
            pytest.raises(RuntimeError, match=r"component\.neo4j=error"),
        ):
            locomo.check_server_preflight("http://localhost:8000", "admin-key", False)

        with patch.object(locomo, "_get_session", return_value=session):
            res = locomo.check_server_preflight("http://localhost:8000", "admin-key", True)
        assert res["degraded"] is True

    def test_preflight_unhealthy_health_fails_unless_allow_degraded(self) -> None:
        h_resp = MagicMock(status_code=503)
        h_resp.json.return_value = {"status": "degraded"}
        c_resp = MagicMock(status_code=401)
        session = self._mock_session(h_resp, c_resp)

        with (
            patch.object(locomo, "_get_session", return_value=session),
            pytest.raises(RuntimeError, match="preflight failed"),
        ):
            locomo.check_server_preflight("http://localhost:8000", "eval-key", False)

        with patch.object(locomo, "_get_session", return_value=session):
            res = locomo.check_server_preflight("http://localhost:8000", "eval-key", True)
        assert res["degraded"] is True

    def test_cli_routes_allow_degraded_and_skip_judge(self, monkeypatch, tmp_path: Path) -> None:
        assert LocomoConfig is LocomoEvalConfig
        assert EvalPipelineConfig is not None
        captured_locomo: list[str] = []
        captured_full: list[str] = []

        monkeypatch.setattr(
            "cml.eval.locomo.main", lambda argv=None: captured_locomo.extend(argv or []) or 0
        )
        monkeypatch.setattr(
            "cml.eval.pipeline.main", lambda argv=None: captured_full.extend(argv or []) or 0
        )

        rc1 = cli.main(
            [
                "run-locomo",
                "--unified-file",
                str(tmp_path / "u.json"),
                "--out-dir",
                str(tmp_path),
                "--allow-degraded",
                "--skip-judge",
            ]
        )
        assert rc1 == 0
        assert "--allow-degraded" in captured_locomo
        assert "--skip-judge" in captured_locomo

        rc2 = cli.main(
            [
                "run-full",
                "--repo-root",
                str(tmp_path),
                "--allow-degraded",
                "--skip-judge",
            ]
        )
        assert rc2 == 0
        assert "--allow-degraded" in captured_full
        assert "--skip-judge" in captured_full


class TestConsolidationAndWriteGateAudit:
    def test_phase_ab_consolidation_uses_consolidate_windowed_and_404_fallback(
        self, tmp_path: Path
    ) -> None:
        samples = [
            {"input_prompt": 'DATE: Jan 1, 2024\nCONVERSATION:\nAlice said, "Hi"\n\nQuestion: q1'},
            {"input_prompt": 'DATE: Jan 2, 2024\nCONVERSATION:\nBob said, "Hey"\n\nQuestion: q2'},
        ]
        calls: list[tuple[str, dict, dict]] = []

        def _fake_post(url: str, json: dict, headers: dict, timeout: int):
            calls.append((url, json, headers))
            resp = MagicMock()
            if headers.get("X-Tenant-ID") == "lp-0" and url.endswith(
                "/api/v1/memory/consolidate_windowed"
            ):
                resp.status_code = 200
                resp.json.return_value = {"episodes_sampled": 10}
                return resp
            if headers.get("X-Tenant-ID") == "lp-1" and url.endswith(
                "/api/v1/memory/consolidate_windowed"
            ):
                resp.status_code = 404
                return resp
            if url.endswith("/api/v1/dashboard/jobs/consolidate"):
                resp.status_code = 200
                resp.json.return_value = {"ok": True}
                return resp
            raise AssertionError(f"Unexpected POST {url}")

        session = SimpleNamespace(post=_fake_post)
        with patch.object(locomo, "_get_session", return_value=session):
            locomo.phase_ab_consolidation(
                samples,
                "http://localhost:8000",
                "k",
                limit=None,
                checkpoint_file=tmp_path / "cons_ck.json",
                tenant_prefix="lp",
            )

        assert len(calls) == 3
        assert calls[0][0].endswith("/api/v1/memory/consolidate_windowed")
        assert calls[0][1] == {"max_episodes": 2000}
        assert calls[0][2]["X-Tenant-ID"] == "lp-0"
        assert calls[1][0].endswith("/api/v1/memory/consolidate_windowed")
        assert calls[2][0].endswith("/api/v1/dashboard/jobs/consolidate")
        assert calls[2][1]["tenant_id"] == "lp-1"

    def test_phase_a_write_gate_audit_detects_skipped_gold_and_cue_turns(
        self, tmp_path: Path
    ) -> None:
        conv_prompt = (
            "DATE: January 15, 2024\nCONVERSATION:\n"
            'Alice said, "Hey there!"\n'
            'Bob said, "I am severely allergic to shellfish." and shared a medical bracelet.\n'
            'Alice said, "Good to know, we will avoid shrimp."\n'
        )
        samples = [
            {
                "input_prompt": conv_prompt + "\nQuestion: What is Bob allergic to?",
                "trigger": "What is Bob allergic to?",
                "evidence": "Bob: I am severely allergic to shellfish.",
                "evidence_dia_ids": ["D1:2"],
                "category": "single-hop",
                "answer": "Shellfish",
            },
            {
                "input_prompt": conv_prompt,
                "trigger": "Alice: Want to order crab cakes?",
                "evidence": "Bob: I am severely allergic to shellfish.",
                "cue_dialogue": "B: I am severely allergic to shellfish.",
                "category": "Cognitive",
                "relation_type": "causal",
            },
        ]

        captured_headers: list[dict] = []

        def _fake_post(url: str, json: dict, headers: dict, timeout: int):
            captured_headers.append(headers)
            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "eval_outcomes": {"stored": 1, "skipped": 2},
                "eval_details": [
                    {
                        "turn_id": "turn_0",
                        "session_id": "session_1",
                        "eval_outcome": "skipped",
                        "eval_reason": "low_importance_greeting",
                    },
                    {
                        "turn_id": "turn_1",
                        "session_id": "session_1",
                        "eval_outcome": "skipped",
                        "eval_reason": "gate_threshold",
                    },
                    {
                        "turn_id": "turn_2",
                        "session_id": "session_1",
                        "eval_outcome": "stored",
                        "eval_reason": "novel_fact",
                    },
                ],
            }
            return resp

        session = SimpleNamespace(post=_fake_post)
        with patch.object(locomo, "_get_session", return_value=session):
            audit = locomo.phase_a_ingestion(
                samples,
                "http://localhost:8000",
                "test-key",
                limit=None,
                ingestion_workers=1,
                checkpoint_file=tmp_path / "ing_ck.json",
                out_dir=tmp_path,
            )

        assert captured_headers[0]["X-Eval-Mode"] == "true"
        assert audit["total_turns"] == 3
        assert audit["stored"] == 1
        assert audit["skipped"] == 2
        assert audit["gold_evidence_skipped"] == 1
        assert audit["cognitive_cue_skipped"] == 1
        assert audit["factual_evidence_skipped"] == 1
        audit_file = tmp_path / WRITE_GATE_AUDIT_FILENAME
        assert audit_file.exists()
        saved = json.loads(audit_file.read_text(encoding="utf-8"))
        assert saved["skipped_gold_details"][0]["dia_id"] == "D1:2"
        assert saved["skipped_gold_details"][0]["eval_reason"] == "gate_threshold"


class TestRetrievalRecallSummaryAndReporting:
    def test_compute_retrieval_metrics_dia_id_substring_and_redaction(self) -> None:
        # 1. dia_id metadata match
        s1 = {
            "evidence_dia_ids": ["D1:1", "D2:3"],
            "evidence": "Alice: First fact.\nBob: Second fact.",
            "category": "multi-hop",
        }
        m1 = locomo.compute_retrieval_metrics(
            s1,
            llm_context="## Relevant Memories\n- paraphrased memory",
            raw_response={
                "episodes": [{"metadata": {"dia_id": "D1:1"}, "text": "paraphrased"}],
                "constraints": [],
            },
        )
        assert m1["evidence_recall"] == 0.5
        assert m1["constraint_surfaced"] is False

        # 2. Redacted text + Active User Constraints match
        s2 = {
            "evidence": "Melanie: I hurt my knee running on concrete.",
            "cue_dialogue": "A: I hurt my knee running on concrete.",
            "category": "Cognitive",
            "relation_type": "causal",
        }
        m2 = locomo.compute_retrieval_metrics(
            s2,
            llm_context="## Active User Constraints\n- [FIRSTNAME_REDACTED] hurt knee",
            raw_response={
                "constraints": [{"description": "Avoid concrete running"}],
                "episodes": [{"text": "[FIRSTNAME_REDACTED]: I hurt my knee running on concrete."}],
            },
        )
        assert m2["evidence_recall"] == 1.0
        assert m2["constraint_surfaced"] is True

    def test_run_locomo_plus_skip_judge_and_full_summary_report_compare(
        self, tmp_path: Path
    ) -> None:
        unified_path = tmp_path / "unified.json"
        samples = [
            {
                "input_prompt": 'DATE: Jan 1, 2024\nCONVERSATION:\nAlice said, "I live in Berlin."\n\nQuestion: Where does Alice live?',
                "trigger": "Where does Alice live?",
                "evidence": "Alice: I live in Berlin.",
                "evidence_dia_ids": ["D1:1"],
                "category": "single-hop",
                "answer": "Berlin",
            },
            {
                "input_prompt": 'DATE: Jan 2, 2024\nCONVERSATION:\nAlice said, "I broke my wrist skiing."\nAlice said, "Want to book a ski trip?"',
                "trigger": "A: Want to book a ski trip?",
                "evidence": "Alice: I broke my wrist skiing.",
                "cue_dialogue": "A: I broke my wrist skiing.",
                "category": "Cognitive",
                "relation_type": "causal",
                "time_gap": "one month later",
            },
        ]
        unified_path.write_text(json.dumps(samples), encoding="utf-8")
        out_dir = tmp_path / "out"

        def _fake_read(base_url, api_key, tenant_id, query, max_results, return_full=False):
            if "Berlin" in query or "live" in query:
                ctx = "## Episodes\n- Alice: I live in Berlin."
                raw = {"episodes": [{"metadata": {"dia_id": "D1:1"}}], "constraints": []}
            else:
                ctx = "## Active User Constraints\n- Alice broke her wrist skiing."
                raw = {
                    "constraints": [{"axis": "causal", "text": "Broke wrist skiing"}],
                    "episodes": [{"text": "Alice: I broke my wrist skiing."}],
                }
            return (ctx, raw) if return_full else ctx

        with (
            patch.object(locomo, "_ensure_eval_dependencies"),
            patch.object(locomo, "check_server_preflight", return_value={"ok": True}),
            patch.object(
                locomo,
                "phase_a_ingestion",
                return_value={
                    "total_turns": 3,
                    "stored": 3,
                    "skipped": 0,
                    "skip_rate": 0.0,
                    "gold_turns_total": 2,
                    "gold_evidence_skipped": 0,
                    "cognitive_cue_skipped": 0,
                    "factual_evidence_skipped": 0,
                },
            ),
            patch.object(locomo, "phase_ab_consolidation"),
            patch.object(locomo, "_cml_read", side_effect=_fake_read),
            patch.object(locomo, "_llm_chat", return_value="Final Answer: Berlin"),
            patch.object(locomo, "QA_READ_DELAY_SEC", 0.0),
        ):
            cfg = LocomoEvalConfig(
                unified_file=unified_path,
                out_dir=out_dir,
                cml_url="http://localhost:8000",
                cml_api_key="test-key",
                skip_judge=True,
            )
            records = locomo.run_locomo_plus(cfg)

        assert len(records) == 2
        assert records[0]["evidence_recall"] == 1.0
        assert records[0]["constraint_surfaced"] is False
        assert records[1]["relation_type"] == "causal"
        assert records[1]["evidence_recall"] == 1.0
        assert records[1]["constraint_surfaced"] is True

        summary_file = out_dir / SUMMARY_FILENAME
        assert summary_file.exists()
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        assert summary["judged"] is False
        assert summary["retrieval_recall"]["overall"] == 1.0
        assert summary["retrieval_recall"]["constraint_surface_rate"] == 1.0
        assert summary["cognitive_axes"]["causal"]["count"] == 1
        assert summary["cognitive_axes"]["causal"]["evidence_recall"] == 1.0
        assert summary["cognitive_axes"]["causal"]["constraint_surface_rate"] == 1.0
        assert summary["write_gate_audit"]["total_turns"] == 3
        assert summary["write_gate_audit"]["gold_evidence_skipped"] == 0
        assert validate_outputs(out_dir) == []

        report_text = generate_locomo_report(summary_file, method="CML-v3.1")
        assert "Table 2: Retrieval Recall@K" in report_text
        assert "Table 3: 4-Axis Cognitive Memory Breakdown" in report_text
        assert "Table 4: Write-Gate Cue & Evidence Audit" in report_text
        assert "causal" in report_text

        compare_text = compare_locomo_scores(summary_file, method="CML-v3.1")
        assert "Qwen2.5-3B-Instruct" in compare_text
        assert "Table 3: 4-Axis Cognitive Memory Breakdown" in compare_text
        assert "Gold Evidence Skipped" in compare_text

    def test_summary_filename_fallback_to_legacy_judge_summary(self, tmp_path: Path) -> None:
        legacy_path = tmp_path / LEGACY_JUDGE_SUMMARY_FILENAME
        legacy_summary = {
            "total_score": 2.0,
            "total_samples": 2,
            "max_possible": 2,
            "overall_avg": 1.0,
            "by_category": {
                "single-hop": {"score": 1.0, "count": 1, "avg": 1.0},
                "Cognitive": {"score": 1.0, "count": 1, "avg": 1.0},
            },
        }
        legacy_path.write_text(json.dumps(legacy_summary), encoding="utf-8")

        new_default_target = tmp_path / SUMMARY_FILENAME
        assert not new_default_target.exists()
        assert resolve_summary_path(new_default_target) == legacy_path

        rep = generate_locomo_report(new_default_target, method="CML-legacy")
        cmp_out = compare_locomo_scores(new_default_target, method="CML-legacy")
        assert "CML-legacy" in rep
        assert "CML-legacy" in cmp_out

    def test_phase_c_judge_merges_metadata_and_computes_4_axis_accuracy(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        records = [
            {
                "question_input": "A: Want oysters?",
                "evidence": "Alice: Got sick from oysters.",
                "category": "Cognitive",
                "ground_truth": "",
                "prediction": "Better skip raw oysters after your food poisoning!",
                "model": "test_cml",
                "relation_type": "causal",
                "evidence_recall": 1.0,
                "constraint_surfaced": True,
            },
            {
                "question_input": "A: Still working there?",
                "evidence": "Alice: I quit last month.",
                "category": "Cognitive",
                "ground_truth": "",
                "prediction": "How is the job going?",
                "model": "test_cml",
                "relation_type": "state",
                "evidence_recall": 0.0,
                "constraint_surfaced": False,
            },
            {
                "question_input": "A: Buy luxury watch?",
                "evidence": "Alice: Saving for house.",
                "category": "Cognitive",
                "ground_truth": "",
                "prediction": "Remember your house savings goal!",
                "model": "test_cml",
                "relation_type": "goal",
                "evidence_recall": 1.0,
                "constraint_surfaced": True,
            },
            {
                "question_input": "A: Steak tonight?",
                "evidence": "Alice: Strictly vegan.",
                "category": "Cognitive",
                "ground_truth": "",
                "prediction": "Let's pick a vegan spot instead!",
                "model": "test_cml",
                "relation_type": "value",
                "evidence_recall": 0.5,
                "constraint_surfaced": True,
            },
        ]

        def _fake_run_judge(args) -> None:
            # Simulate external judge writing stripped records + basic summary
            stripped_judged = []
            scores = [1.0, 0.0, 1.0, 0.5]
            labels = ["correct", "wrong", "correct", "partial"]
            for rec, sc, lbl in zip(records, scores, labels, strict=False):
                stripped_judged.append(
                    {
                        "question_input": rec["question_input"],
                        "evidence": rec["evidence"],
                        "category": rec["category"],
                        "ground_truth": rec["ground_truth"],
                        "prediction": rec["prediction"],
                        "model": rec["model"],
                        "judge_label": lbl,
                        "judge_reason": "mocked",
                        "judge_score": sc,
                    }
                )
            Path(args.out_file).write_text(json.dumps(stripped_judged), encoding="utf-8")
            Path(args.summary_file).write_text(
                json.dumps(
                    {
                        "total_score": 2.5,
                        "total_samples": 4,
                        "max_possible": 4,
                        "overall_avg": 0.625,
                        "by_category": {"Cognitive": {"score": 2.5, "count": 4, "avg": 0.625}},
                    }
                ),
                encoding="utf-8",
            )

        import sys

        fake_mod = SimpleNamespace(run_judge=_fake_run_judge)
        monkeypatch.setattr(locomo, "_ensure_locomo_plus_path", lambda *a, **kw: True)
        monkeypatch.setitem(sys.modules, "task_eval", SimpleNamespace())
        monkeypatch.setitem(sys.modules, "task_eval.llm_as_judge", fake_mod)

        summary = locomo.phase_c_judge(
            records,
            tmp_path,
            judge_model="gpt-4o-mini",
            write_gate_audit={
                "total_turns": 10,
                "stored": 9,
                "skipped": 1,
                "gold_evidence_skipped": 0,
            },
        )
        assert summary["judged"] is True
        assert summary["cognitive_axes"]["causal"]["accuracy"] == 1.0
        assert summary["cognitive_axes"]["state"]["accuracy"] == 0.0
        assert summary["cognitive_axes"]["goal"]["accuracy"] == 1.0
        assert summary["cognitive_axes"]["value"]["accuracy"] == 0.5
        assert summary["cognitive_axes"]["value"]["evidence_recall"] == 0.5

        judged_disk = json.loads(
            (tmp_path / "locomo_plus_qa_cml_judged.json").read_text(encoding="utf-8")
        )
        assert judged_disk[0]["relation_type"] == "causal"
        assert judged_disk[0]["evidence_recall"] == 1.0
        assert judged_disk[0]["constraint_surfaced"] is True
        assert (tmp_path / SUMMARY_FILENAME).exists()
        assert (tmp_path / LEGACY_JUDGE_SUMMARY_FILENAME).exists()
        assert validate_outputs(tmp_path) == []

    def test_phase_c_judge_disables_thinking_for_qwen_judge(self, tmp_path: Path, monkeypatch):
        from cml.eval import locomo

        captured_args: dict = {}

        def _capture_run_judge(args) -> None:
            captured_args["extra_body"] = getattr(args, "extra_body", None)
            captured_args["concurrency"] = getattr(args, "concurrency", None)
            Path(args.out_file).write_text("[]", encoding="utf-8")
            Path(args.summary_file).write_text(
                json.dumps(
                    {
                        "total_score": 0.0,
                        "total_samples": 0,
                        "max_possible": 0,
                        "overall_avg": 0.0,
                        "by_category": {},
                    }
                ),
                encoding="utf-8",
            )

        import sys

        fake_mod = SimpleNamespace(run_judge=_capture_run_judge)
        monkeypatch.setattr(locomo, "_ensure_locomo_plus_path", lambda *a, **kw: True)
        monkeypatch.delenv("LLM_EVAL__ENABLE_THINKING", raising=False)
        monkeypatch.setenv("LLM_EVAL__JUDGE_CONCURRENCY", "1")
        monkeypatch.setitem(sys.modules, "task_eval", SimpleNamespace())
        monkeypatch.setitem(sys.modules, "task_eval.llm_as_judge", fake_mod)

        locomo.phase_c_judge([], tmp_path, judge_model="qwen3.8-27b")
        assert captured_args["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning": {"enabled": False},
        }
        assert captured_args["concurrency"] == 1
