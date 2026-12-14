"""Pre-append write-time privacy gate with linear O(N) PII/secret scanners (v3.4+ frontier).

In append-only / WAL-backed memory stores, post-hoc read-time or UPDATE-time
redaction produces a "deletion receipt" rather than erasure because the durable
journal, replication stream, and compaction checkpoints retain the unredacted first
append.

`PreAppendPrivacyGate` enforces a strict timing invariant BEFORE the first durable
append:
1. Uses 100% linear `O(N)` character/token scanners (zero `re` imports, zero
   backtracking / zero CodeQL `py/polynomial-redos` risk) to classify secrets
   (`sk-`, `ghp_`, `AKIA`, `xoxb-`, JWTs, PEM private keys, `api_key=`/`password=`
   assignments) and PII (emails via `@` walk, SSNs via `DDD-DD-DDDD` boundary walk,
   credit cards via Luhn digit-run check, phone numbers).
2. Enforces configurable `public | redact | quarantine` actions per sensitivity
   class before storage append so raw PII/secrets never enter Postgres/SQLite WAL.
3. Emits zero-plaintext salted SHA-256 `RedactionReceipt` digests, logs
   `PostHocRedactionWarning` if UPDATE-style post-hoc rewrites are attempted, and
   provides `audit_appended_batch` to verify zero leaks across WAL/journal batches.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4


class PrivacyClassification(StrEnum):
    """Sensitivity classification of a pre-append payload."""

    PUBLIC = "public"
    PII = "pii"
    SECRET = "secret"


class PrivacyAction(StrEnum):
    """Pre-append enforcement policy action."""

    PUBLIC = "public"
    REDACT = "redact"
    QUARANTINE = "quarantine"


@dataclass(frozen=True)
class DetectedSensitiveSpan:
    """Internal linear-scanner span finding (never persisted as raw plaintext)."""

    start: int
    end: int
    sensitivity: PrivacyClassification
    category: str


@dataclass(frozen=True)
class RedactionReceipt:
    """Zero-plaintext cryptographic receipt proving pre-append privacy gate execution."""

    receipt_id: str
    tenant_id: str
    classification: str
    applied_action: str
    allow_append: bool
    finding_count: int
    detected_categories: tuple[str, ...]
    span_salted_digests: tuple[str, ...]
    pre_append_salted_digest: str
    post_gate_digest: str
    quarantine_pointer: str | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tenant_id": self.tenant_id,
            "classification": self.classification,
            "applied_action": self.applied_action,
            "allow_append": self.allow_append,
            "finding_count": self.finding_count,
            "detected_categories": list(self.detected_categories),
            "span_salted_digests": list(self.span_salted_digests),
            "pre_append_salted_digest": self.pre_append_salted_digest,
            "post_gate_digest": self.post_gate_digest,
            "quarantine_pointer": self.quarantine_pointer,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class QuarantinePointerRecord:
    """Zero-plaintext quarantine metadata pointer emitted when `action == 'quarantine'`."""

    quarantine_id: str
    tenant_id: str
    classification: str
    categories: tuple[str, ...]
    payload_salted_digest: str
    span_salted_digests: tuple[str, ...]
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class PreAppendGateOutcome:
    """Pre-append write boundary outcome holding sanitized text and zero-plaintext receipt."""

    allow_append: bool
    action: str
    classification: str
    sanitized_text: str
    receipt: RedactionReceipt


@dataclass(frozen=True)
class PostHocRedactionWarning:
    """Audit anomaly emitted if an UPDATE-style post-hoc redaction is attempted on an append log."""

    warning_id: str
    tenant_id: str
    record_id: str
    reason: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class AppendBatchAnomaly:
    """Zero-plaintext leak finding detected during an offline journal/WAL audit."""

    batch_index: int
    classification: str
    categories: tuple[str, ...]
    row_salted_digest: str


@dataclass(frozen=True)
class AppendBatchPrivacyAudit:
    """Offline verification report asserting zero private/secret payloads reached the WAL."""

    checked_count: int
    leak_count: int
    passed: bool
    anomalies: tuple[AppendBatchAnomaly, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Strictly Linear O(N) Character & Token Scanners (Zero Regex / Zero ReDoS)
# ---------------------------------------------------------------------------

_EMAIL_LOCAL_CHARS: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-"
)
_EMAIL_DOMAIN_CHARS: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-"
)
_TOKEN_VALUE_STOP_CHARS: frozenset[str] = frozenset(" \t\r\n,;\"'`()[]{}<>")
_BASE64URL_CHARS: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)

_SECRET_PREFIXES: tuple[tuple[str, int, str], ...] = (
    ("sk-proj-", 20, "openai_api_key"),
    ("sk-ant-", 20, "anthropic_api_key"),
    ("sk-live-", 20, "stripe_secret_key"),
    ("sk-", 16, "api_secret_token"),
    ("ghp_", 20, "github_pat"),
    ("gho_", 20, "github_oauth_token"),
    ("ghs_", 20, "github_server_token"),
    ("github_pat_", 24, "github_fine_grained_pat"),
    ("xoxb-", 18, "slack_bot_token"),
    ("xoxp-", 18, "slack_user_token"),
    ("glpat-", 18, "gitlab_pat"),
)

_SECRET_KV_NAMES: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "api_key",
        "apikey",
        "api-key",
        "api_secret",
        "client_secret",
        "secret_key",
        "jwt_secret",
        "access_token",
        "auth_token",
        "bearer_token",
        "refresh_token",
        "private_key",
    }
)


def _is_ascii_alnum(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9")


def _luhn_valid(digits: str) -> bool:
    """Linear O(K) Luhn checksum verification over a digit string."""
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = ord(ch) - 48
        if d < 0 or d > 9:
            return False
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0 and any(ch != "0" for ch in digits)


def _scan_emails_linear(text: str) -> list[DetectedSensitiveSpan]:
    """Single-pass O(N) `@`-anchored email scanner."""
    spans: list[DetectedSensitiveSpan] = []
    n = len(text)
    idx = 0
    while idx < n:
        at_pos = text.find("@", idx)
        if at_pos == -1:
            break
        # Walk left up to 64 local-part characters
        left = at_pos
        min_left = max(0, at_pos - 64)
        while left > min_left and text[left - 1] in _EMAIL_LOCAL_CHARS:
            left -= 1
        # Trim leading dots/hyphens
        while left < at_pos and text[left] in ".-":
            left += 1

        # Walk right up to 253 domain characters
        right = at_pos + 1
        max_right = min(n, at_pos + 254)
        while right < max_right and text[right] in _EMAIL_DOMAIN_CHARS:
            right += 1
        # Trim trailing punctuation dots/hyphens at sentence end
        while right > at_pos + 1 and text[right - 1] in ".-":
            right -= 1

        local = text[left:at_pos]
        domain = text[at_pos + 1 : right]
        if (
            local
            and not local.endswith(".")
            and ".." not in local
            and "." in domain
            and ".." not in domain
        ):
            labels = domain.split(".")
            tld = labels[-1]
            if (
                all(lbl and not lbl.startswith("-") and not lbl.endswith("-") for lbl in labels)
                and len(tld) >= 2
                and all(("a" <= c <= "z") or ("A" <= c <= "Z") for c in tld)
            ):
                spans.append(DetectedSensitiveSpan(left, right, PrivacyClassification.PII, "email"))
                idx = right
                continue
        idx = at_pos + 1
    return spans


def _scan_ssns_linear(text: str) -> list[DetectedSensitiveSpan]:
    """Single-pass O(N) fixed-window `DDD-DD-DDDD` US SSN scanner."""
    spans: list[DetectedSensitiveSpan] = []
    n = len(text)
    i = 0
    while i <= n - 11:
        if (
            text[i + 3] == "-"
            and text[i + 6] == "-"
            and (i == 0 or not _is_ascii_alnum(text[i - 1]))
            and (i + 11 == n or not _is_ascii_alnum(text[i + 11]))
        ):
            p1 = text[i : i + 3]
            p2 = text[i + 4 : i + 6]
            p3 = text[i + 7 : i + 11]
            if p1.isdigit() and p2.isdigit() and p3.isdigit():
                area = int(p1)
                if area not in (0, 666) and area < 900 and int(p2) != 0 and int(p3) != 0:
                    spans.append(DetectedSensitiveSpan(i, i + 11, PrivacyClassification.PII, "ssn"))
                    i += 11
                    continue
        i += 1
    return spans


def _scan_credit_cards_and_phones_linear(text: str) -> list[DetectedSensitiveSpan]:
    """Single-pass O(N) digit-run scanner for Luhn credit cards and formatted phone numbers."""
    spans: list[DetectedSensitiveSpan] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        starts_phone_plus = (
            ch == "+" and i + 1 < n and (text[i + 1].isdigit() or text[i + 1] == "(")
        )
        starts_paren_area = (
            ch == "(" and i + 4 < n and text[i + 1 : i + 4].isdigit() and text[i + 4] == ")"
        )
        if not (ch.isdigit() or starts_phone_plus or starts_paren_area):
            i += 1
            continue
        if i > 0 and _is_ascii_alnum(text[i - 1]):
            i += 1
            continue

        start = i
        j = i
        digits: list[str] = []
        sep_count = 0
        has_plus_or_paren = ch in "+("
        last_was_sep = False

        while j < n:
            c = text[j]
            if c.isdigit():
                digits.append(c)
                last_was_sep = False
                j += 1
            elif c in " -.()" and len(digits) < 19:
                if c in "()":
                    has_plus_or_paren = True
                # Allow at most 2 consecutive separator chars such as ") " or "- "
                if last_was_sep and text[j - 1] not in ")":
                    break
                # Peek ahead: must see another digit within 2 chars to continue the run
                if j + 1 < n and text[j + 1].isdigit():
                    sep_count += 1
                    last_was_sep = True
                    j += 1
                elif c == ")" and j + 2 < n and text[j + 1] in " -" and text[j + 2].isdigit():
                    sep_count += 1
                    has_plus_or_paren = True
                    j += 2
                    last_was_sep = True
                else:
                    break
            elif j == start and c == "+":
                j += 1
            else:
                break

        # Trim any trailing non-digit characters
        end = j
        while end > start and not text[end - 1].isdigit():
            end -= 1

        boundary_ok = end == n or not _is_ascii_alnum(text[end])
        digit_str = "".join(digits)
        d_len = len(digit_str)

        if boundary_ok and 13 <= d_len <= 19 and not has_plus_or_paren and _luhn_valid(digit_str):
            spans.append(
                DetectedSensitiveSpan(start, end, PrivacyClassification.PII, "credit_card")
            )
            i = max(i + 1, end)
            continue

        if (
            boundary_ok
            and 10 <= d_len <= 15
            and (has_plus_or_paren or sep_count >= 2)
            and not (d_len == 9 and end - start == 11)
        ):
            spans.append(DetectedSensitiveSpan(start, end, PrivacyClassification.PII, "phone"))
            i = max(i + 1, end)
            continue

        i = max(i + 1, end)
    return spans


def _scan_secrets_linear(text: str) -> list[DetectedSensitiveSpan]:
    """Single-pass O(N) secret scanner covering PEM blocks, token prefixes, JWTs, AWS keys, and KV pairs."""
    spans: list[DetectedSensitiveSpan] = []
    n = len(text)

    # 1. PEM private key blocks via linear .find() cursor advance
    pem_cursor = 0
    while pem_cursor < n:
        b_start = text.find("-----BEGIN ", pem_cursor)
        if b_start == -1:
            break
        header_end = text.find("PRIVATE KEY-----", b_start + 11)
        if header_end != -1 and header_end - b_start <= 64:
            end_marker = text.find("-----END ", header_end + 16)
            if end_marker != -1:
                tail = text.find("PRIVATE KEY-----", end_marker + 9)
                b_end = (tail + 16) if tail != -1 else min(n, end_marker + 40)
            else:
                b_end = min(n, header_end + 16)
            spans.append(
                DetectedSensitiveSpan(
                    b_start, b_end, PrivacyClassification.SECRET, "pem_private_key"
                )
            )
            pem_cursor = b_end
        else:
            pem_cursor = b_start + 11

    # 2. Linear token walk for prefixed tokens, AWS AKIA/ASIA IDs, JWTs, Bearer tokens, and KV secrets
    i = 0
    while i < n:
        while i < n and text[i] in _TOKEN_VALUE_STOP_CHARS:
            i += 1
        if i >= n:
            break
        tok_start = i
        while i < n and text[i] not in _TOKEN_VALUE_STOP_CHARS:
            i += 1
        tok_end = i
        token = text[tok_start:tok_end].rstrip(".:?!")
        eff_end = tok_start + len(token)
        if not token:
            continue

        # Check inline `key=value` or `key:value` inside single whitespace-delimited token
        eq_pos = -1
        for sep_ch in ("=", ":"):
            p = token.find(sep_ch)
            if p > 0 and (eq_pos == -1 or p < eq_pos):
                eq_pos = p

        if eq_pos > 0:
            key_cand = token[:eq_pos].strip("_-").lower()
            # Normalize e.g. my_api_key -> check suffix match against known secret keys
            norm_key = token[:eq_pos].lower()
            is_secret_key = (
                norm_key in _SECRET_KV_NAMES
                or key_cand in _SECRET_KV_NAMES
                or any(
                    norm_key.endswith(f"_{sk}") or norm_key.endswith(f"-{sk}")
                    for sk in _SECRET_KV_NAMES
                )
            )
            val_part = token[eq_pos + 1 :].strip("'\"")
            if is_secret_key and len(val_part) >= 4:
                spans.append(
                    DetectedSensitiveSpan(
                        tok_start, eff_end, PrivacyClassification.SECRET, "secret_kv"
                    )
                )
                continue
            # Also check if val_part itself starts with a known secret token prefix
            val_offset = tok_start + eq_pos + 1
            while val_offset < eff_end and text[val_offset] in "'\"":
                val_offset += 1
            sub_tok = text[val_offset:eff_end].rstrip("'\"")
            matched_sub = False
            for pref, min_len, cat in _SECRET_PREFIXES:
                if sub_tok.startswith(pref) and len(sub_tok) >= min_len:
                    spans.append(
                        DetectedSensitiveSpan(
                            val_offset,
                            val_offset + len(sub_tok),
                            PrivacyClassification.SECRET,
                            cat,
                        )
                    )
                    matched_sub = True
                    break
            if matched_sub:
                continue

        # Check multi-token `password = <val>`, `api_key: <val>`, or `Bearer <token>`
        low_tok = token.lower().rstrip(":=")
        if low_tok in _SECRET_KV_NAMES or low_tok == "bearer":
            k = tok_end
            while k < n and text[k] in " \t":
                k += 1
            has_sep = token.endswith((":", "="))
            if low_tok == "bearer":
                has_sep = k > tok_end
            elif k < n and text[k] in ":=":
                has_sep = True
                k += 1
                while k < n and text[k] in " \t":
                    k += 1
            if has_sep and k < n:
                if text[k] in "'\"":
                    quote_ch = text[k]
                    v_start = k + 1
                    v_end = v_start
                    while v_end < n and text[v_end] != quote_ch and text[v_end] not in "\r\n":
                        v_end += 1
                    val_candidate = text[v_start:v_end]
                    span_end = v_end + (1 if v_end < n and text[v_end] == quote_ch else 0)
                else:
                    v_start = k
                    v_end = k
                    while v_end < n and text[v_end] not in _TOKEN_VALUE_STOP_CHARS:
                        v_end += 1
                    val_candidate = text[v_start:v_end].rstrip(".:?!")
                    span_end = v_start + len(val_candidate)

                min_v_len = 16 if low_tok == "bearer" else 4
                if len(val_candidate) >= min_v_len:
                    cat = "bearer_token" if low_tok == "bearer" else "secret_kv"
                    spans.append(
                        DetectedSensitiveSpan(
                            tok_start, span_end, PrivacyClassification.SECRET, cat
                        )
                    )
                    i = max(i, span_end)
                    continue

        # Check standalone secret prefixes (`sk-...`, `ghp_...`, `xoxb-...`)
        matched_pref = False
        for pref, min_len, cat in _SECRET_PREFIXES:
            if token.startswith(pref) and len(token) >= min_len:
                spans.append(
                    DetectedSensitiveSpan(tok_start, eff_end, PrivacyClassification.SECRET, cat)
                )
                matched_pref = True
                break
        if matched_pref:
            continue

        # Check AWS Access Key ID (`AKIA` or `ASIA` + 16 uppercase ASCII alnum = 20 chars)
        if (
            len(token) == 20
            and (token.startswith("AKIA") or token.startswith("ASIA"))
            and all(("A" <= c <= "Z") or ("0" <= c <= "9") for c in token)
        ):
            spans.append(
                DetectedSensitiveSpan(
                    tok_start, eff_end, PrivacyClassification.SECRET, "aws_access_key"
                )
            )
            continue

        # Check 3-segment JWT (`eyJ... . eyJ... . sig`)
        if token.startswith("eyJ") and token.count(".") == 2:
            segs = token.split(".")
            if (
                all(len(s) >= 8 for s in segs)
                and segs[1].startswith("eyJ")
                and all(all(c in _BASE64URL_CHARS for c in s) for s in segs)
            ):
                spans.append(
                    DetectedSensitiveSpan(tok_start, eff_end, PrivacyClassification.SECRET, "jwt")
                )

    return spans


def scan_sensitive_spans_linear(text: str) -> tuple[DetectedSensitiveSpan, ...]:
    """Run all linear O(N) secret and PII detectors and merge overlapping spans."""
    if not text:
        return ()

    all_candidates = [
        *_scan_secrets_linear(text),
        *_scan_emails_linear(text),
        *_scan_ssns_linear(text),
        *_scan_credit_cards_and_phones_linear(text),
    ]
    if not all_candidates:
        return ()

    # Prioritize SECRET over PII, then earliest start, then longest span
    all_candidates.sort(
        key=lambda s: (
            s.start,
            0 if s.sensitivity == PrivacyClassification.SECRET else 1,
            -(s.end - s.start),
        )
    )

    merged: list[DetectedSensitiveSpan] = []
    for cand in all_candidates:
        if not merged:
            merged.append(cand)
            continue
        prev = merged[-1]
        if cand.start >= prev.end:
            merged.append(cand)
        elif (
            cand.sensitivity == PrivacyClassification.SECRET
            and prev.sensitivity != PrivacyClassification.SECRET
        ):
            # Upgrade overlapping PII span to SECRET if a secret span covers or overlaps it
            merged[-1] = DetectedSensitiveSpan(
                min(prev.start, cand.start),
                max(prev.end, cand.end),
                PrivacyClassification.SECRET,
                cand.category,
            )
    return tuple(merged)


class PreAppendPrivacyGate:
    """Enforces configurable `public | redact | quarantine` policy BEFORE durable append."""

    def __init__(
        self,
        *,
        pii_action: PrivacyAction | str = PrivacyAction.REDACT,
        secret_action: PrivacyAction | str = PrivacyAction.QUARANTINE,
        salt_bytes: bytes | None = None,
    ) -> None:
        self.pii_action = PrivacyAction(str(pii_action).strip().lower())
        self.secret_action = PrivacyAction(str(secret_action).strip().lower())
        self._salt: bytes = salt_bytes if salt_bytes is not None else secrets.token_bytes(32)
        if len(self._salt) < 16:
            raise ValueError("salt_bytes must be at least 16 bytes")

        self._quarantine_pointers: dict[str, QuarantinePointerRecord] = {}
        self._post_hoc_warnings: list[PostHocRedactionWarning] = []
        self._classified_count: int = 0
        self._redacted_count: int = 0
        self._quarantined_count: int = 0

    @property
    def gate_stats(self) -> dict[str, int]:
        return {
            "classified_count": self._classified_count,
            "redacted_count": self._redacted_count,
            "quarantined_count": self._quarantined_count,
            "post_hoc_warning_count": len(self._post_hoc_warnings),
        }

    @property
    def post_hoc_warnings(self) -> tuple[PostHocRedactionWarning, ...]:
        return tuple(self._post_hoc_warnings)

    def get_quarantine_pointer(self, quarantine_id: str) -> QuarantinePointerRecord | None:
        return self._quarantine_pointers.get(quarantine_id)

    def _salted_digest(self, plaintext: str) -> str:
        return hmac.new(self._salt, plaintext.encode("utf-8"), hashlib.sha256).hexdigest()

    def inspect_before_append(
        self,
        text: str,
        *,
        tenant_id: str = "default",
    ) -> PreAppendGateOutcome:
        """Classify and redact/quarantine `text` BEFORE any storage/WAL append."""
        raw = text or ""
        t_id = (tenant_id or "default").strip() or "default"
        self._classified_count += 1

        spans = scan_sensitive_spans_linear(raw)
        pre_salted = self._salted_digest(raw)

        if not spans:
            post_digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            receipt = RedactionReceipt(
                receipt_id=f"pgr-{uuid4().hex[:12]}",
                tenant_id=t_id,
                classification=PrivacyClassification.PUBLIC.value,
                applied_action=PrivacyAction.PUBLIC.value,
                allow_append=True,
                finding_count=0,
                detected_categories=(),
                span_salted_digests=(),
                pre_append_salted_digest=pre_salted,
                post_gate_digest=post_digest,
                quarantine_pointer=None,
            )
            return PreAppendGateOutcome(
                allow_append=True,
                action=PrivacyAction.PUBLIC.value,
                classification=PrivacyClassification.PUBLIC.value,
                sanitized_text=raw,
                receipt=receipt,
            )

        has_secret = any(s.sensitivity == PrivacyClassification.SECRET for s in spans)
        overall_cls = PrivacyClassification.SECRET if has_secret else PrivacyClassification.PII

        # Determine effective action: most restrictive policy across detected spans wins
        action_rank = {
            PrivacyAction.PUBLIC: 0,
            PrivacyAction.REDACT: 1,
            PrivacyAction.QUARANTINE: 2,
        }
        span_actions = [
            self.secret_action if s.sensitivity == PrivacyClassification.SECRET else self.pii_action
            for s in spans
        ]
        chosen_action = max(span_actions, key=lambda a: action_rank[a])

        categories = tuple(dict.fromkeys(s.category for s in spans))
        span_digests = tuple(self._salted_digest(raw[s.start : s.end])[:24] for s in spans)

        if chosen_action == PrivacyAction.QUARANTINE:
            self._quarantined_count += 1
            q_id = f"qptr-{uuid4().hex[:12]}"
            q_rec = QuarantinePointerRecord(
                quarantine_id=q_id,
                tenant_id=t_id,
                classification=overall_cls.value,
                categories=categories,
                payload_salted_digest=pre_salted,
                span_salted_digests=span_digests,
            )
            self._quarantine_pointers[q_id] = q_rec
            placeholder = f"[QUARANTINED:ptr={q_id}:sha256={pre_salted[:16]}]"
            post_digest = hashlib.sha256(placeholder.encode("utf-8")).hexdigest()
            receipt = RedactionReceipt(
                receipt_id=f"pgr-{uuid4().hex[:12]}",
                tenant_id=t_id,
                classification=overall_cls.value,
                applied_action=PrivacyAction.QUARANTINE.value,
                allow_append=False,
                finding_count=len(spans),
                detected_categories=categories,
                span_salted_digests=span_digests,
                pre_append_salted_digest=pre_salted,
                post_gate_digest=post_digest,
                quarantine_pointer=q_id,
            )
            return PreAppendGateOutcome(
                allow_append=False,
                action=PrivacyAction.QUARANTINE.value,
                classification=overall_cls.value,
                sanitized_text=placeholder,
                receipt=receipt,
            )

        if chosen_action == PrivacyAction.REDACT:
            self._redacted_count += 1
            pieces: list[str] = []
            cursor = 0
            for sp, sp_dig in zip(spans, span_digests, strict=True):
                sp_action = (
                    self.secret_action
                    if sp.sensitivity == PrivacyClassification.SECRET
                    else self.pii_action
                )
                pieces.append(raw[cursor : sp.start])
                if sp_action == PrivacyAction.PUBLIC:
                    pieces.append(raw[sp.start : sp.end])
                else:
                    pieces.append(f"[REDACTED:{sp.category.upper()}:sha256={sp_dig[:12]}]")
                cursor = sp.end
            pieces.append(raw[cursor:])
            sanitized = "".join(pieces)
            post_digest = hashlib.sha256(sanitized.encode("utf-8")).hexdigest()
            receipt = RedactionReceipt(
                receipt_id=f"pgr-{uuid4().hex[:12]}",
                tenant_id=t_id,
                classification=overall_cls.value,
                applied_action=PrivacyAction.REDACT.value,
                allow_append=True,
                finding_count=len(spans),
                detected_categories=categories,
                span_salted_digests=span_digests,
                pre_append_salted_digest=pre_salted,
                post_gate_digest=post_digest,
                quarantine_pointer=None,
            )
            return PreAppendGateOutcome(
                allow_append=True,
                action=PrivacyAction.REDACT.value,
                classification=overall_cls.value,
                sanitized_text=sanitized,
                receipt=receipt,
            )

        # Explicit PrivacyAction.PUBLIC policy configured for all detected span classes
        post_digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        receipt = RedactionReceipt(
            receipt_id=f"pgr-{uuid4().hex[:12]}",
            tenant_id=t_id,
            classification=overall_cls.value,
            applied_action=PrivacyAction.PUBLIC.value,
            allow_append=True,
            finding_count=len(spans),
            detected_categories=categories,
            span_salted_digests=span_digests,
            pre_append_salted_digest=pre_salted,
            post_gate_digest=post_digest,
            quarantine_pointer=None,
        )
        return PreAppendGateOutcome(
            allow_append=True,
            action=PrivacyAction.PUBLIC.value,
            classification=overall_cls.value,
            sanitized_text=raw,
            receipt=receipt,
        )

    def flag_post_hoc_rewrite_attempt(
        self,
        record_id: str,
        *,
        tenant_id: str = "default",
        reason: str = "post_hoc_update_leaves_unredacted_wal_history",
    ) -> PostHocRedactionWarning:
        """Emit audit warning when an UPDATE-style post-hoc redaction is attempted on an append log."""
        warn = PostHocRedactionWarning(
            warning_id=f"phw-{uuid4().hex[:12]}",
            tenant_id=(tenant_id or "default").strip() or "default",
            record_id=str(record_id).strip(),
            reason=reason,
        )
        self._post_hoc_warnings.append(warn)
        return warn

    def audit_appended_batch(
        self,
        appended_texts: Sequence[str],
    ) -> AppendBatchPrivacyAudit:
        """Offline verification job replaying linear detectors over WAL/journal append batches."""
        anomalies: list[AppendBatchAnomaly] = []
        for idx, entry_text in enumerate(appended_texts):
            raw = entry_text or ""
            spans = scan_sensitive_spans_linear(raw)
            # Filter spans whose class policy was NOT intentionally configured as PUBLIC
            leaked_spans = [
                sp
                for sp in spans
                if (
                    self.secret_action != PrivacyAction.PUBLIC
                    if sp.sensitivity == PrivacyClassification.SECRET
                    else self.pii_action != PrivacyAction.PUBLIC
                )
            ]
            if leaked_spans:
                has_sec = any(s.sensitivity == PrivacyClassification.SECRET for s in leaked_spans)
                cls_val = (
                    PrivacyClassification.SECRET.value
                    if has_sec
                    else PrivacyClassification.PII.value
                )
                cats = tuple(dict.fromkeys(s.category for s in leaked_spans))
                anomalies.append(
                    AppendBatchAnomaly(
                        batch_index=idx,
                        classification=cls_val,
                        categories=cats,
                        row_salted_digest=self._salted_digest(raw)[:24],
                    )
                )

        return AppendBatchPrivacyAudit(
            checked_count=len(appended_texts),
            leak_count=len(anomalies),
            passed=len(anomalies) == 0,
            anomalies=tuple(anomalies),
        )
