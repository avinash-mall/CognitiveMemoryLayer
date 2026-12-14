"""Decoder-Diversity Integrity: raw payload digest + dual independent decoders.

Prevents parser-normalizer poisoning on ``untrusted_external`` payloads where two
parsers (e.g., lenient stdlib JSON vs strict/canonical normalizer or downstream JS/Rust
consumers) interpret the same bytes differently:
1. Raw Payload Preservation: hashes exact raw payload bytes (``raw_payload_sha256``) and
   stamps ``normalizer_version`` + ``provenance_generation``.
2. Decoder A (Strict Structural Pair Decoder): preserves ordered ``(key, value)`` pairs
   via ``object_pairs_hook`` to catch duplicate-key shadowing and non-finite constants.
3. Decoder B (Canonical Decimal & NFC Unicode Decoder): parses floats via exact ``Decimal``,
   normalizes strings to NFC, and scans in linear O(N) for NFC key collisions, precision
   truncation, unpaired surrogates, null bytes, and bidi/zero-width spoofing characters.
4. Third Quarantine State: disagreements enter ``parse_disagreement_quarantine`` (neither
   blindly ``decode_ok`` nor discarded as ``decode_corrupt``) and support normalizer-upgrade
   re-derivation passes.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

STATE_DECODE_OK = "decode_ok"
STATE_PARSE_DISAGREEMENT_QUARANTINE = "parse_disagreement_quarantine"
STATE_DECODE_CORRUPT = "decode_corrupt"

DISCREPANCY_DUPLICATE_KEY = "duplicate_key_shadowing"
DISCREPANCY_UNICODE_KEY_COLLISION = "unicode_nfc_key_collision"
DISCREPANCY_UNICODE_DIVERGENCE = "unicode_normalization_divergence"
DISCREPANCY_NUMERIC_PRECISION = "numeric_precision_truncation"
DISCREPANCY_CONTROL_OR_SURROGATE = "control_or_surrogate_anomaly"
DISCREPANCY_SYNTAX_DISAGREEMENT = "parser_syntax_disagreement"

UNTRUSTED_EXTERNAL_TIERS: frozenset[str] = frozenset(
    {
        "untrusted_external",
        "untrusted",
        "external_webhook",
        "external_unverified",
        "web_scrape",
    }
)

# Bidi override / isolate and zero-width format characters used in parser/UI spoofing
_SPOOF_CODEPOINTS: frozenset[int] = frozenset(
    {
        0x0000,  # NUL
        0x200B,  # ZWSP
        0x200C,  # ZWNJ
        0x200D,  # ZWJ
        0x200E,  # LRM
        0x200F,  # RLM
        0x202A,  # LRE
        0x202B,  # RLE
        0x202C,  # PDF
        0x202D,  # LRO
        0x202E,  # RLO
        0x2066,  # LRI
        0x2067,  # RLI
        0x2068,  # FSI
        0x2069,  # PDI
        0xFEFF,  # BOM / ZWNBSP
    }
)


def compute_raw_payload_digest(raw_payload: str | bytes) -> str:
    """Compute SHA-256 hex digest over exact raw payload bytes (surrogatepass-safe)."""
    raw_bytes = (
        raw_payload
        if isinstance(raw_payload, bytes)
        else raw_payload.encode("utf-8", errors="surrogatepass")
    )
    return hashlib.sha256(raw_bytes).hexdigest()


def _has_control_or_surrogate_anomaly(text: str) -> bool:
    """Linear O(N) character check for unpaired surrogates, NUL/C0 controls, or bidi spoofing."""
    for ch in text:
        cp = ord(ch)
        if 0xD800 <= cp <= 0xDFFF:
            return True
        if cp in _SPOOF_CODEPOINTS:
            return True
        if cp < 0x20 and ch not in ("\t", "\n", "\r"):
            return True
    return False


def _looks_like_json_payload(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 2:
        return False
    return (stripped[0] == "{" and stripped[-1] == "}") or (
        stripped[0] == "[" and stripped[-1] == "]"
    )


def _decode_structural_strict(
    raw_text: str,
) -> tuple[bool, Any, set[str], str]:
    """Decoder A: strict structural JSON parser tracking duplicate keys and float representations."""
    discrepancies: set[str] = set()

    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        seen_raw: set[str] = set()
        seen_nfc: set[str] = set()
        for k, v in pairs:
            if k in seen_raw:
                discrepancies.add(DISCREPANCY_DUPLICATE_KEY)
            seen_raw.add(k)
            k_nfc = unicodedata.normalize("NFC", k)
            if k_nfc in seen_nfc and k not in obj:
                discrepancies.add(DISCREPANCY_UNICODE_KEY_COLLISION)
            seen_nfc.add(k_nfc)
            if _has_control_or_surrogate_anomaly(k):
                discrepancies.add(DISCREPANCY_CONTROL_OR_SURROGATE)
            obj[k] = v
        return obj

    def _reject_nonfinite(token: str) -> Any:
        discrepancies.add(DISCREPANCY_NUMERIC_PRECISION)
        raise ValueError(f"Non-standard JSON constant rejected: {token}")

    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_pairs_hook,
            parse_constant=_reject_nonfinite,
        )
    except Exception as exc:
        return False, None, discrepancies, f"err:{type(exc).__name__}"

    fingerprint = hashlib.sha256(
        _canonical_serialize_float_tree(parsed).encode("utf-8", errors="surrogatepass")
    ).hexdigest()[:24]
    return True, parsed, discrepancies, fingerprint


def _decode_canonical_decimal_nfc(
    raw_text: str,
) -> tuple[bool, Any, set[str], str]:
    """Decoder B: independent Decimal-exact + NFC-normalized + control-audited JSON decoder."""
    discrepancies: set[str] = set()

    def _parse_decimal_float(num_str: str) -> Decimal:
        dec_val = Decimal(num_str)
        float_val = float(num_str)
        # Detect IEEE-754 float truncation vs exact Decimal representation
        roundtrip_dec = Decimal(str(float_val))
        if dec_val != roundtrip_dec:
            discrepancies.add(DISCREPANCY_NUMERIC_PRECISION)
        return dec_val

    def _parse_exact_int(int_str: str) -> int:
        val = int(int_str)
        if abs(val) > 9007199254740992 and int(float(val)) != val:
            discrepancies.add(DISCREPANCY_NUMERIC_PRECISION)
        return val

    try:
        raw_tree = json.loads(
            raw_text,
            parse_float=_parse_decimal_float,
            parse_int=_parse_exact_int,
            parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(tok)),
        )
    except Exception as exc:
        return False, None, discrepancies, f"err:{type(exc).__name__}"

    normalized_tree = _normalize_tree_nfc(raw_tree, discrepancies)
    fingerprint = hashlib.sha256(
        _canonical_serialize_decimal_tree(normalized_tree).encode("utf-8", errors="surrogatepass")
    ).hexdigest()[:24]
    return True, normalized_tree, discrepancies, fingerprint


def _normalize_tree_nfc(node: Any, discrepancies: set[str]) -> Any:
    if isinstance(node, str):
        if _has_control_or_surrogate_anomaly(node):
            discrepancies.add(DISCREPANCY_CONTROL_OR_SURROGATE)
        nfc = unicodedata.normalize("NFC", node)
        if nfc != node:
            discrepancies.add(DISCREPANCY_UNICODE_DIVERGENCE)
        return nfc
    if isinstance(node, list):
        return [_normalize_tree_nfc(item, discrepancies) for item in node]
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if _has_control_or_surrogate_anomaly(k):
                discrepancies.add(DISCREPANCY_CONTROL_OR_SURROGATE)
            k_nfc = unicodedata.normalize("NFC", k)
            if k_nfc != k:
                discrepancies.add(DISCREPANCY_UNICODE_DIVERGENCE)
            if k_nfc in out:
                discrepancies.add(DISCREPANCY_UNICODE_KEY_COLLISION)
            out[k_nfc] = _normalize_tree_nfc(v, discrepancies)
        return out
    return node


def _canonical_serialize_float_tree(node: Any) -> str:
    if node is None:
        return "null"
    if isinstance(node, bool):
        return "true" if node else "false"
    if isinstance(node, int):
        return f"i:{node}"
    if isinstance(node, float):
        return f"f:{Decimal(str(node)).normalize()}"
    if isinstance(node, str):
        return f"s:{len(node)}:{node}"
    if isinstance(node, list):
        return "[" + ",".join(_canonical_serialize_float_tree(x) for x in node) + "]"
    if isinstance(node, dict):
        items = [
            f"{_canonical_serialize_float_tree(k)}={_canonical_serialize_float_tree(node[k])}"
            for k in sorted(node.keys())
        ]
        return "{" + ",".join(items) + "}"
    return str(node)


def _canonical_serialize_decimal_tree(node: Any) -> str:
    if node is None:
        return "null"
    if isinstance(node, bool):
        return "true" if node else "false"
    if isinstance(node, int):
        return f"i:{node}"
    if isinstance(node, Decimal):
        return f"f:{node.normalize()}"
    if isinstance(node, str):
        return f"s:{len(node)}:{node}"
    if isinstance(node, list):
        return "[" + ",".join(_canonical_serialize_decimal_tree(x) for x in node) + "]"
    if isinstance(node, dict):
        items = [
            f"{_canonical_serialize_decimal_tree(k)}={_canonical_serialize_decimal_tree(node[k])}"
            for k in sorted(node.keys())
        ]
        return "{" + ",".join(items) + "}"
    return str(node)


def _convert_decimals_to_json_safe(node: Any) -> Any:
    if isinstance(node, Decimal):
        return str(node)
    if isinstance(node, list):
        return [_convert_decimals_to_json_safe(x) for x in node]
    if isinstance(node, dict):
        return {str(k): _convert_decimals_to_json_safe(v) for k, v in node.items()}
    return node


@dataclass(frozen=True)
class ParseDisagreementQuarantineEntry:
    """Quarantine ledger record when Decoder A and Decoder B disagree on a raw payload."""

    quarantine_id: str
    record_id: str
    tenant_id: str
    trust_tier: str
    raw_payload_sha256: str
    decoder_a_fingerprint: str
    decoder_b_fingerprint: str
    normalizer_version: str
    provenance_generation: int
    discrepancy_reasons: tuple[str, ...]
    raw_payload_preview: str
    quarantined_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "quarantine_id": self.quarantine_id,
            "state": STATE_PARSE_DISAGREEMENT_QUARANTINE,
            "record_id": self.record_id,
            "tenant_id": self.tenant_id,
            "trust_tier": self.trust_tier,
            "raw_payload_sha256": self.raw_payload_sha256,
            "decoder_a_fingerprint": self.decoder_a_fingerprint,
            "decoder_b_fingerprint": self.decoder_b_fingerprint,
            "normalizer_version": self.normalizer_version,
            "provenance_generation": self.provenance_generation,
            "discrepancy_reasons": list(self.discrepancy_reasons),
            "raw_payload_preview": self.raw_payload_preview,
            "quarantined_at": self.quarantined_at.isoformat(),
        }


@dataclass(frozen=True)
class DualDecodeOutcome:
    """Result of running dual independent decoders over an incoming raw payload."""

    record_id: str
    tenant_id: str
    trust_tier: str
    state: str
    allow_ingest: bool
    raw_payload_sha256: str
    decoder_a_fingerprint: str
    decoder_b_fingerprint: str
    normalizer_version: str
    provenance_generation: int
    discrepancy_reasons: tuple[str, ...]
    decoded_record: Any | None = None
    quarantine_entry: ParseDisagreementQuarantineEntry | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "tenant_id": self.tenant_id,
            "trust_tier": self.trust_tier,
            "state": self.state,
            "allow_ingest": self.allow_ingest,
            "raw_payload_sha256": self.raw_payload_sha256,
            "decoder_a_fingerprint": self.decoder_a_fingerprint,
            "decoder_b_fingerprint": self.decoder_b_fingerprint,
            "normalizer_version": self.normalizer_version,
            "provenance_generation": self.provenance_generation,
            "discrepancy_reasons": list(self.discrepancy_reasons),
            "decoded_record": _convert_decimals_to_json_safe(self.decoded_record),
            "quarantine_entry": (
                self.quarantine_entry.to_dict() if self.quarantine_entry is not None else None
            ),
        }


@dataclass
class _StoredRawEvent:
    record_id: str
    tenant_id: str
    raw_payload: str
    trust_tier: str
    normalizer_version: str
    provenance_generation: int
    last_outcome: DualDecodeOutcome


class DualDecoderIntegrityChecker:
    """Runs dual independent deterministic decoders and quarantines parse disagreements."""

    def __init__(
        self,
        *,
        normalizer_version: str = "dual_decoder_v1",
        quarantine_on_untrusted_only: bool = True,
    ) -> None:
        self.normalizer_version = normalizer_version.strip() or "dual_decoder_v1"
        self.quarantine_on_untrusted_only = bool(quarantine_on_untrusted_only)
        self._quarantine: list[ParseDisagreementQuarantineEntry] = []
        self._raw_events: dict[str, _StoredRawEvent] = {}

    @property
    def quarantine_entries(self) -> tuple[ParseDisagreementQuarantineEntry, ...]:
        return tuple(self._quarantine)

    def inspect_payload(
        self,
        raw_payload: str | bytes,
        *,
        tenant_id: str = "default",
        trust_tier: str = "untrusted_external",
        record_id: str | None = None,
        require_json: bool = False,
        provenance_generation: int = 1,
        now: datetime | None = None,
    ) -> DualDecodeOutcome:
        """Verify ``raw_payload`` across Decoder A and Decoder B; quarantine disagreements."""
        ref_now = now or datetime.now(UTC)
        rid = record_id or f"rec-{uuid4().hex[:12]}"
        tier = str(trust_tier or "untrusted_external").strip().lower()
        is_untrusted = tier in UNTRUSTED_EXTERNAL_TIERS
        raw_digest = compute_raw_payload_digest(raw_payload)

        if isinstance(raw_payload, bytes):
            try:
                raw_text = raw_payload.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                q_entry = ParseDisagreementQuarantineEntry(
                    quarantine_id=f"pdq-{uuid4().hex[:12]}",
                    record_id=rid,
                    tenant_id=tenant_id,
                    trust_tier=tier,
                    raw_payload_sha256=raw_digest,
                    decoder_a_fingerprint="err:UnicodeDecodeError",
                    decoder_b_fingerprint="err:UnicodeDecodeError",
                    normalizer_version=self.normalizer_version,
                    provenance_generation=provenance_generation,
                    discrepancy_reasons=(DISCREPANCY_CONTROL_OR_SURROGATE,),
                    raw_payload_preview="<invalid-utf8-bytes>",
                    quarantined_at=ref_now,
                )
                self._quarantine.append(q_entry)
                return DualDecodeOutcome(
                    record_id=rid,
                    tenant_id=tenant_id,
                    trust_tier=tier,
                    state=STATE_PARSE_DISAGREEMENT_QUARANTINE,
                    allow_ingest=False,
                    raw_payload_sha256=raw_digest,
                    decoder_a_fingerprint="err:UnicodeDecodeError",
                    decoder_b_fingerprint="err:UnicodeDecodeError",
                    normalizer_version=self.normalizer_version,
                    provenance_generation=provenance_generation,
                    discrepancy_reasons=(DISCREPANCY_CONTROL_OR_SURROGATE,),
                    quarantine_entry=q_entry,
                )
        else:
            raw_text = raw_payload

        # Non-JSON plain text path: run dual text normalizer (raw UTF-8 vs NFC + control/surrogate)
        if not _looks_like_json_payload(raw_text) and not require_json:
            text_discrepancies: set[str] = set()
            if _has_control_or_surrogate_anomaly(raw_text):
                text_discrepancies.add(DISCREPANCY_CONTROL_OR_SURROGATE)
            nfc_text = unicodedata.normalize("NFC", raw_text)
            if nfc_text != raw_text:
                text_discrepancies.add(DISCREPANCY_UNICODE_DIVERGENCE)
            fp_a = hashlib.sha256(raw_text.encode("utf-8", errors="surrogatepass")).hexdigest()[:24]
            fp_b = hashlib.sha256(nfc_text.encode("utf-8", errors="surrogatepass")).hexdigest()[:24]
            return self._finalize_outcome(
                rid=rid,
                tenant_id=tenant_id,
                tier=tier,
                is_untrusted=is_untrusted,
                raw_text=raw_text,
                raw_digest=raw_digest,
                fp_a=fp_a,
                fp_b=fp_b,
                decoded_obj={"text": nfc_text},
                discrepancies=text_discrepancies,
                provenance_generation=provenance_generation,
                now=ref_now,
            )

        ok_a, parsed_a, disc_a, fp_a = _decode_structural_strict(raw_text)
        ok_b, parsed_b, disc_b, fp_b = _decode_canonical_decimal_nfc(raw_text)

        if not ok_a and not ok_b:
            # If neither decoder failed due to a specific poisoning discrepancy, mark corrupt
            combined_err_disc = disc_a | disc_b
            if combined_err_disc and (is_untrusted or not self.quarantine_on_untrusted_only):
                return self._finalize_outcome(
                    rid=rid,
                    tenant_id=tenant_id,
                    tier=tier,
                    is_untrusted=is_untrusted,
                    raw_text=raw_text,
                    raw_digest=raw_digest,
                    fp_a=fp_a,
                    fp_b=fp_b,
                    decoded_obj=None,
                    discrepancies=combined_err_disc,
                    provenance_generation=provenance_generation,
                    now=ref_now,
                )
            outcome = DualDecodeOutcome(
                record_id=rid,
                tenant_id=tenant_id,
                trust_tier=tier,
                state=STATE_DECODE_CORRUPT,
                allow_ingest=False,
                raw_payload_sha256=raw_digest,
                decoder_a_fingerprint=fp_a,
                decoder_b_fingerprint=fp_b,
                normalizer_version=self.normalizer_version,
                provenance_generation=provenance_generation,
                discrepancy_reasons=tuple(sorted(combined_err_disc)),
            )
            return outcome

        discrepancies = set(disc_a) | set(disc_b)
        if ok_a != ok_b:
            discrepancies.add(DISCREPANCY_SYNTAX_DISAGREEMENT)
        elif fp_a != fp_b and not discrepancies:
            discrepancies.add(DISCREPANCY_UNICODE_DIVERGENCE)

        chosen_decoded = parsed_b if ok_b else parsed_a
        return self._finalize_outcome(
            rid=rid,
            tenant_id=tenant_id,
            tier=tier,
            is_untrusted=is_untrusted,
            raw_text=raw_text,
            raw_digest=raw_digest,
            fp_a=fp_a,
            fp_b=fp_b,
            decoded_obj=chosen_decoded,
            discrepancies=discrepancies,
            provenance_generation=provenance_generation,
            now=ref_now,
        )

    def _finalize_outcome(
        self,
        *,
        rid: str,
        tenant_id: str,
        tier: str,
        is_untrusted: bool,
        raw_text: str,
        raw_digest: str,
        fp_a: str,
        fp_b: str,
        decoded_obj: Any,
        discrepancies: set[str],
        provenance_generation: int,
        now: datetime,
    ) -> DualDecodeOutcome:
        should_quarantine = bool(discrepancies) and (
            is_untrusted or not self.quarantine_on_untrusted_only
        )
        reasons = tuple(sorted(discrepancies))
        q_entry: ParseDisagreementQuarantineEntry | None = None
        if should_quarantine:
            q_entry = ParseDisagreementQuarantineEntry(
                quarantine_id=f"pdq-{uuid4().hex[:12]}",
                record_id=rid,
                tenant_id=tenant_id,
                trust_tier=tier,
                raw_payload_sha256=raw_digest,
                decoder_a_fingerprint=fp_a,
                decoder_b_fingerprint=fp_b,
                normalizer_version=self.normalizer_version,
                provenance_generation=provenance_generation,
                discrepancy_reasons=reasons,
                raw_payload_preview=raw_text[:160],
                quarantined_at=now,
            )
            self._quarantine.append(q_entry)
            state = STATE_PARSE_DISAGREEMENT_QUARANTINE
            allow = False
        else:
            state = STATE_DECODE_OK
            allow = True

        outcome = DualDecodeOutcome(
            record_id=rid,
            tenant_id=tenant_id,
            trust_tier=tier,
            state=state,
            allow_ingest=allow,
            raw_payload_sha256=raw_digest,
            decoder_a_fingerprint=fp_a,
            decoder_b_fingerprint=fp_b,
            normalizer_version=self.normalizer_version,
            provenance_generation=provenance_generation,
            discrepancy_reasons=reasons,
            decoded_record=decoded_obj,
            quarantine_entry=q_entry,
        )
        self._raw_events[rid] = _StoredRawEvent(
            record_id=rid,
            tenant_id=tenant_id,
            raw_payload=raw_text,
            trust_tier=tier,
            normalizer_version=self.normalizer_version,
            provenance_generation=provenance_generation,
            last_outcome=outcome,
        )
        return outcome

    def rederive_for_normalizer_upgrade(
        self,
        new_normalizer_version: str,
        *,
        record_ids: Sequence[str] | None = None,
        now: datetime | None = None,
    ) -> list[DualDecodeOutcome]:
        """Re-derive stored raw payloads under ``new_normalizer_version`` with bumped generation."""
        next_ver = new_normalizer_version.strip()
        if not next_ver:
            raise ValueError("new_normalizer_version must be non-empty")
        self.normalizer_version = next_ver
        target_ids = (
            list(record_ids)
            if record_ids is not None
            else [rid for rid, ev in self._raw_events.items() if ev.normalizer_version != next_ver]
        )
        results: list[DualDecodeOutcome] = []
        for rid in target_ids:
            ev = self._raw_events.get(rid)
            if ev is None:
                continue
            out = self.inspect_payload(
                ev.raw_payload,
                tenant_id=ev.tenant_id,
                trust_tier=ev.trust_tier,
                record_id=ev.record_id,
                provenance_generation=ev.provenance_generation + 1,
                now=now,
            )
            results.append(out)
        return results

    def metrics(self) -> dict[str, Any]:
        total = len(self._raw_events)
        disputed = sum(
            1
            for ev in self._raw_events.values()
            if ev.last_outcome.state == STATE_PARSE_DISAGREEMENT_QUARANTINE
        )
        return {
            "normalizer_version": self.normalizer_version,
            "inspected_records": total,
            "quarantined_records": disputed,
            "disagreement_rate": round(disputed / total, 6) if total > 0 else 0.0,
            "quarantine_ledger_size": len(self._quarantine),
        }
