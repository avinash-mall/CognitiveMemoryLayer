# cognitive-memory-layer - Documentation

Documentation for the Python SDK for the Cognitive Memory Layer.

## Contents

- [Getting Started](getting-started.md) - installation, first calls, session usage, and structured `OpFailureCode` error handling
- [API Reference](api-reference.md) - sync/async/embedded client methods, Continuous Subconscious Associative Recall (`generate`, `generate_stream`, `calibrate_intrinsic`, `SubconsciousRecallItem`, `CMLIntrinsicClient` subconscious helpers), 17 dashboard/workbench admin methods, top-level `cml` exports (`OpFailureCode`, `classify_failure_code`, `FailureCodeRollup`), `CMLError.to_diagnostic_dict()`, `SQLiteFactStore`/`SQLiteGraphStore` invalidation-fence parity, Rounds 1–8 + `v3.4+` Frontier (`137` graduated mechanisms) provenance/quarantine/CAS/tombstone-export/slot-provenance/audit-age/origin-unverified `metadata` keys, `record_access`, `deletion_ack` (`procedural_rules`, `procedural_skills`), and `ReadResponse` models (`completeness_manifest`, `typed_constraints`, `slot_provenance`, `precedence_drift`, `prefix_stability`, `serve_status_marker`)
- [Configuration](configuration.md) - env vars, `FEATURES__SUBCONSCIOUS_RECALL_ENABLED`, `SUBCONSCIOUS__*` settings, and `EmbeddedConfig(db_path=..., embedding_provider=...)`
- [Examples](examples.md) - integration, subconscious `generate` / `generate_stream` / `calibrate_intrinsic`, `OpFailureCode` diagnostics, `ModelSwapContinuityBenchmark`, `PairedControlCalibrationHarness`, and embedded examples
- [Temporal Fidelity](temporal-fidelity.md) - historical timestamp usage
- [Evaluation Module](evaluation.md) - `cml.eval` APIs, `ModelSwapContinuityBenchmark`, `PairedControlCalibrationHarness`, `cml-eval` CLI, v3.4.0 Subconscious Associative Recall real-model A/B results (`40% -> 100%` on 2-hop chains with `qwen4-35b-a3b`, `100%` Recall@5 & `0.249 ms` zero-embedder hidden-state projection on `Qwen/Qwen2.5-0.5B-Instruct`), and `scripts/eval_v33_suggestions_ab.py` Round-3 (`22/22`) through Round-7 (`46/46`), `v3.4+` Frontiers (`52/52`) & `v3.4` Round 8 (`58/58` across `Tracks 1–12`, `137` graduated mechanisms) embedded A/B verification

## Quick links

- [Usage & API](../../../docs/usage.md) - server setup, API reference, config
- [GitHub repository](https://github.com/avinash-mall/CognitiveMemoryLayer)
- [CHANGELOG](../CHANGELOG.md)
