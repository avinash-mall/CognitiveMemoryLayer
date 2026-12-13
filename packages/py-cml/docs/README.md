# cognitive-memory-layer - Documentation

Documentation for the Python SDK for the Cognitive Memory Layer.

## Contents

- [Getting Started](getting-started.md) - installation, first calls, session usage
- [API Reference](api-reference.md) - sync/async/embedded client methods, Continuous Subconscious Associative Recall (`generate`, `generate_stream`, `calibrate_intrinsic`, `SubconsciousRecallItem`, `CMLIntrinsicClient` subconscious helpers), 17 dashboard/workbench admin methods, top-level `cml` exports, Round-3 through Round-7 provenance/quarantine/CAS/tombstone-export/slot-provenance/audit-age/origin-unverified `metadata` keys, `record_access`, `deletion_ack` (`procedural_rules`, `procedural_skills`), and `ReadResponse` models (`completeness_manifest`, `typed_constraints`, `slot_provenance`, `precedence_drift`, `prefix_stability`, `serve_status_marker`)
- [Configuration](configuration.md) - env vars, `FEATURES__SUBCONSCIOUS_RECALL_ENABLED`, `SUBCONSCIOUS__*` settings, and `EmbeddedConfig(db_path=..., embedding_provider=...)`
- [Examples](examples.md) - integration, subconscious `generate` / `generate_stream` / `calibrate_intrinsic`, and embedded examples
- [Temporal Fidelity](temporal-fidelity.md) - historical timestamp usage
- [Evaluation Module](evaluation.md) - `cml.eval` APIs, `cml-eval` CLI, v3.4.0 Subconscious Associative Recall real-model A/B results (`40% -> 100%` on 2-hop chains with `qwen4-35b-a3b`, `100%` Recall@5 & `0.249 ms` zero-embedder hidden-state projection on `Qwen/Qwen2.5-0.5B-Instruct`), and `scripts/eval_v33_suggestions_ab.py` Round-3 (`22/22`), Round-4 (`32/32`), Round-5 (`38/38`), Round-6 (`44/44`) & Round-7 (`46/46`) embedded A/B verification

## Quick links

- [Usage & API](../../../docs/usage.md) - server setup, API reference, config
- [GitHub repository](https://github.com/avinash-mall/CognitiveMemoryLayer)
- [CHANGELOG](../CHANGELOG.md)
