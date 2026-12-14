"""Format-Version Fencing for State Writes: zero-downtime rolling upgrades and safe rollbacks.

Prevents the first ``v+1`` state write from making an in-place upgrade irreversibly one-way
and blocks down-level writers from silently clobbering newer state envelopes:
1. Envelope Stamping: every serialized state or calibration artifact carries
   ``(format_version, min_readable_version, writer_compat_epoch)``.
2. Write-Time Compatibility Window: while ``rollback_floor_version < format_version``, writes
   must either be readable at ``rollback_floor_version`` or carry/synthesize a dual-write
   ``compat_fallback_payload``; otherwise the one-way write is fenced and logged.
3. Down-Level Overwrite Protection: blocks stale writers (``writer_version < existing.min_readable_version``
   or ``writer_epoch < existing.writer_compat_epoch``) from overwriting newer state.
4. Dual-Read / Safe-Rollback Resolution: rolled-back readers transparently consume
   ``compat_fallback_payload`` or downgrade converters, quarantining out-of-window records
   instead of crashing or losing state.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

WRITE_ALLOWED = "allowed"
WRITE_ALLOWED_DUAL_WRITE = "allowed_dual_write"
WRITE_BLOCKED_ONE_WAY = "blocked_one_way_migration"
WRITE_BLOCKED_DOWNLEVEL = "blocked_downlevel_overwrite"

READ_NATIVE = "native_read"
READ_COMPAT_FALLBACK = "compat_fallback_read"
READ_DOWNGRADE_CONVERTED = "downgrade_converted_read"
READ_BACKWARD_COMPATIBLE = "backward_compatible_read"
READ_QUARANTINED_INCOMPATIBLE = "quarantined_incompatible_format"


class IncompatibleFormatWriteError(RuntimeError):
    """Raised when ``FormatVersionFence`` blocks an unsafe one-way or down-level state write."""

    def __init__(self, verdict: WriteFenceVerdict) -> None:
        self.verdict = verdict
        super().__init__(f"{verdict.status}: {verdict.reason} (key={verdict.artifact_key!r})")


@dataclass(frozen=True)
class VersionedStateEnvelope:
    """Serialized state/calibration envelope stamped with format compatibility bounds."""

    artifact_key: str
    format_version: int
    min_readable_version: int
    writer_compat_epoch: int
    payload: dict[str, Any]
    compat_fallback_payload: dict[str, Any] | None = None
    conversion_marker: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.format_version < 1:
            raise ValueError("format_version must be >= 1")
        if self.min_readable_version < 1 or self.min_readable_version > self.format_version:
            raise ValueError(
                "min_readable_version must satisfy 1 <= min_readable_version <= format_version"
            )
        if self.writer_compat_epoch < 1:
            raise ValueError("writer_compat_epoch must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_key": self.artifact_key,
            "format_version": self.format_version,
            "min_readable_version": self.min_readable_version,
            "writer_compat_epoch": self.writer_compat_epoch,
            "payload": dict(self.payload),
            "compat_fallback_payload": (
                dict(self.compat_fallback_payload)
                if self.compat_fallback_payload is not None
                else None
            ),
            "conversion_marker": self.conversion_marker,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VersionedStateEnvelope:
        raw_ts = data.get("created_at")
        created = datetime.now(UTC)
        if isinstance(raw_ts, datetime):
            created = raw_ts
        elif isinstance(raw_ts, str) and raw_ts:
            try:
                created = datetime.fromisoformat(raw_ts)
            except ValueError:
                created = datetime.now(UTC)
        raw_payload = data.get("payload")
        payload_dict = dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
        raw_fb = data.get("compat_fallback_payload")
        fb_dict = dict(raw_fb) if isinstance(raw_fb, Mapping) else None
        return cls(
            artifact_key=str(data.get("artifact_key") or ""),
            format_version=int(data.get("format_version", 1)),
            min_readable_version=int(
                data.get("min_readable_version", data.get("format_version", 1))
            ),
            writer_compat_epoch=int(data.get("writer_compat_epoch", 1)),
            payload=payload_dict,
            compat_fallback_payload=fb_dict,
            conversion_marker=(
                str(data["conversion_marker"])
                if data.get("conversion_marker") is not None
                else None
            ),
            created_at=created,
        )


@dataclass(frozen=True)
class WriteFenceVerdict:
    """Write-time format fence decision."""

    allowed: bool
    status: str
    artifact_key: str
    reason: str
    envelope: VersionedStateEnvelope | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "status": self.status,
            "artifact_key": self.artifact_key,
            "reason": self.reason,
            "envelope": self.envelope.to_dict() if self.envelope is not None else None,
        }


@dataclass(frozen=True)
class FormatReadOutcome:
    """Read-time format compatibility and rollback resolution outcome."""

    readable: bool
    status: str
    reader_version: int
    envelope: VersionedStateEnvelope
    resolved_payload: dict[str, Any] | None
    used_compat_fallback: bool = False
    used_converter: bool = False
    conversion_needed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "readable": self.readable,
            "status": self.status,
            "reader_version": self.reader_version,
            "format_version": self.envelope.format_version,
            "min_readable_version": self.envelope.min_readable_version,
            "writer_compat_epoch": self.envelope.writer_compat_epoch,
            "used_compat_fallback": self.used_compat_fallback,
            "used_converter": self.used_converter,
            "conversion_needed": self.conversion_needed,
            "resolved_payload": (
                dict(self.resolved_payload) if self.resolved_payload is not None else None
            ),
        }


class FormatVersionFence:
    """Enforces rolling-upgrade and safe-rollback format compatibility windows on state I/O."""

    def __init__(
        self,
        *,
        current_format_version: int = 1,
        rollback_floor_version: int | None = None,
        writer_compat_epoch: int = 1,
    ) -> None:
        if current_format_version < 1:
            raise ValueError("current_format_version must be >= 1")
        floor = (
            current_format_version
            if rollback_floor_version is None
            else int(rollback_floor_version)
        )
        if floor < 1 or floor > current_format_version:
            raise ValueError(
                "rollback_floor_version must satisfy 1 <= rollback_floor_version <= current_format_version"
            )
        if writer_compat_epoch < 1:
            raise ValueError("writer_compat_epoch must be >= 1")

        self.current_format_version = int(current_format_version)
        self.rollback_floor_version = floor
        self.writer_compat_epoch = int(writer_compat_epoch)

        self._envelopes: dict[str, VersionedStateEnvelope] = {}
        self._downgrade_converters: dict[
            tuple[int, int], Callable[[dict[str, Any]], dict[str, Any]]
        ] = {}
        self._conversion_needed_markers: list[dict[str, Any]] = []
        self._quarantined_keys: set[str] = set()

    @property
    def conversion_needed_markers(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._conversion_needed_markers)

    @property
    def quarantined_keys(self) -> frozenset[str]:
        return frozenset(self._quarantined_keys)

    def get_envelope(self, artifact_key: str) -> VersionedStateEnvelope | None:
        return self._envelopes.get(artifact_key)

    def register_downgrade_converter(
        self,
        from_version: int,
        to_version: int,
        converter_fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        """Register deterministic downgrade converter ``v_new -> v_old`` for dual-write & rollback."""
        if from_version <= to_version or to_version < 1:
            raise ValueError("Downgrade converter requires from_version > to_version >= 1")
        self._downgrade_converters[(int(from_version), int(to_version))] = converter_fn

    def advance_rollback_floor(
        self,
        new_rollback_floor_version: int,
        *,
        new_current_format_version: int | None = None,
        bump_epoch: bool = True,
    ) -> None:
        """Advance compatibility window floor once old reader builds have drained."""
        target_cur = (
            self.current_format_version
            if new_current_format_version is None
            else int(new_current_format_version)
        )
        floor = int(new_rollback_floor_version)
        if floor < 1 or floor > target_cur:
            raise ValueError("Invalid rollback_floor_version for target current_format_version")
        self.current_format_version = target_cur
        self.rollback_floor_version = floor
        if bump_epoch:
            self.writer_compat_epoch += 1

    def validate_and_wrap_write(
        self,
        artifact_key: str,
        payload: Mapping[str, Any],
        *,
        format_version: int | None = None,
        min_readable_version: int | None = None,
        writer_compat_epoch: int | None = None,
        compat_fallback_payload: Mapping[str, Any] | None = None,
        strict: bool = False,
        now: datetime | None = None,
    ) -> WriteFenceVerdict:
        """Fence a state write against down-level clobbers and irreversible one-way upgrades."""
        key = str(artifact_key).strip()
        if not key:
            raise ValueError("artifact_key must be non-empty")

        w_ver = self.current_format_version if format_version is None else int(format_version)
        w_min_read = w_ver if min_readable_version is None else int(min_readable_version)
        w_epoch = (
            self.writer_compat_epoch if writer_compat_epoch is None else int(writer_compat_epoch)
        )
        ref_now = now or datetime.now(UTC)

        # 1. Block down-level / stale-epoch writer from overwriting newer existing state
        existing = self._envelopes.get(key)
        if existing is not None:
            if w_epoch < existing.writer_compat_epoch or w_ver < existing.min_readable_version:
                verdict = WriteFenceVerdict(
                    allowed=False,
                    status=WRITE_BLOCKED_DOWNLEVEL,
                    artifact_key=key,
                    reason=(
                        f"downlevel_writer(v={w_ver},epoch={w_epoch})_cannot_overwrite"
                        f"(existing_v={existing.format_version},min_read={existing.min_readable_version},"
                        f"epoch={existing.writer_compat_epoch})"
                    ),
                )
                if strict:
                    raise IncompatibleFormatWriteError(verdict)
                return verdict

        payload_copy = dict(payload)
        fb_copy = dict(compat_fallback_payload) if compat_fallback_payload is not None else None
        eff_min_read = w_min_read
        marker: str | None = None
        write_status = WRITE_ALLOWED

        # 2. Enforce rollback compatibility floor so v+1 writes never orphan rollback builds
        if eff_min_read > self.rollback_floor_version:
            if fb_copy is not None:
                eff_min_read = self.rollback_floor_version
                marker = f"dual_write_fallback_v{self.rollback_floor_version}"
                write_status = WRITE_ALLOWED_DUAL_WRITE
            else:
                conv = self._downgrade_converters.get((w_ver, self.rollback_floor_version))
                if conv is not None:
                    fb_copy = dict(conv(payload_copy))
                    eff_min_read = self.rollback_floor_version
                    marker = f"auto_downgraded_fallback_v{self.rollback_floor_version}"
                    write_status = WRITE_ALLOWED_DUAL_WRITE
                else:
                    self._conversion_needed_markers.append(
                        {
                            "artifact_key": key,
                            "attempted_format_version": w_ver,
                            "attempted_min_readable_version": w_min_read,
                            "required_rollback_floor_version": self.rollback_floor_version,
                            "writer_compat_epoch": w_epoch,
                            "recorded_at": ref_now.isoformat(),
                        }
                    )
                    verdict = WriteFenceVerdict(
                        allowed=False,
                        status=WRITE_BLOCKED_ONE_WAY,
                        artifact_key=key,
                        reason=(
                            f"min_readable_version={w_min_read}_exceeds_rollback_floor="
                            f"{self.rollback_floor_version}_without_dual_write_or_converter"
                        ),
                    )
                    if strict:
                        raise IncompatibleFormatWriteError(verdict)
                    return verdict
        elif fb_copy is not None:
            marker = f"dual_write_fallback_v{eff_min_read}"
            write_status = WRITE_ALLOWED_DUAL_WRITE

        env = VersionedStateEnvelope(
            artifact_key=key,
            format_version=w_ver,
            min_readable_version=eff_min_read,
            writer_compat_epoch=w_epoch,
            payload=payload_copy,
            compat_fallback_payload=fb_copy,
            conversion_marker=marker,
            created_at=ref_now,
        )
        self._envelopes[key] = env
        self._quarantined_keys.discard(key)
        return WriteFenceVerdict(
            allowed=True,
            status=write_status,
            artifact_key=key,
            reason="fenced_ok",
            envelope=env,
        )

    def read_envelope(
        self,
        envelope_or_key: VersionedStateEnvelope | Mapping[str, Any] | str,
        *,
        reader_version: int | None = None,
    ) -> FormatReadOutcome:
        """Validate format compatibility at read time with dual-read and safe-rollback fallback."""
        r_ver = self.current_format_version if reader_version is None else int(reader_version)
        if isinstance(envelope_or_key, str):
            stored = self._envelopes.get(envelope_or_key)
            if stored is None:
                raise KeyError(f"Unknown fenced state artifact_key={envelope_or_key!r}")
            env = stored
        elif isinstance(envelope_or_key, VersionedStateEnvelope):
            env = envelope_or_key
        else:
            env = VersionedStateEnvelope.from_dict(envelope_or_key)

        # Native read: reader understands writer's format_version
        if r_ver >= env.format_version:
            return FormatReadOutcome(
                readable=True,
                status=READ_NATIVE,
                reader_version=r_ver,
                envelope=env,
                resolved_payload=dict(env.payload),
            )

        # Rolled-back / older reader within min_readable_version compatibility window
        if r_ver >= env.min_readable_version:
            if env.compat_fallback_payload is not None:
                return FormatReadOutcome(
                    readable=True,
                    status=READ_COMPAT_FALLBACK,
                    reader_version=r_ver,
                    envelope=env,
                    resolved_payload=dict(env.compat_fallback_payload),
                    used_compat_fallback=True,
                )
            conv = self._downgrade_converters.get((env.format_version, r_ver))
            if conv is not None:
                return FormatReadOutcome(
                    readable=True,
                    status=READ_DOWNGRADE_CONVERTED,
                    reader_version=r_ver,
                    envelope=env,
                    resolved_payload=dict(conv(dict(env.payload))),
                    used_converter=True,
                )
            return FormatReadOutcome(
                readable=True,
                status=READ_BACKWARD_COMPATIBLE,
                reader_version=r_ver,
                envelope=env,
                resolved_payload=dict(env.payload),
            )

        # Reader is below min_readable_version: try explicit downgrade converter else quarantine
        conv_out = self._downgrade_converters.get((env.format_version, r_ver))
        if conv_out is not None:
            return FormatReadOutcome(
                readable=True,
                status=READ_DOWNGRADE_CONVERTED,
                reader_version=r_ver,
                envelope=env,
                resolved_payload=dict(conv_out(dict(env.payload))),
                used_converter=True,
            )

        self._quarantined_keys.add(env.artifact_key)
        self._conversion_needed_markers.append(
            {
                "artifact_key": env.artifact_key,
                "reader_version": r_ver,
                "envelope_format_version": env.format_version,
                "envelope_min_readable_version": env.min_readable_version,
                "reason": "reader_below_min_readable_version",
            }
        )
        return FormatReadOutcome(
            readable=False,
            status=READ_QUARANTINED_INCOMPATIBLE,
            reader_version=r_ver,
            envelope=env,
            resolved_payload=None,
            conversion_needed=True,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "current_format_version": self.current_format_version,
            "rollback_floor_version": self.rollback_floor_version,
            "writer_compat_epoch": self.writer_compat_epoch,
            "tracked_envelopes": len(self._envelopes),
            "conversion_needed_count": len(self._conversion_needed_markers),
            "quarantined_count": len(self._quarantined_keys),
        }
