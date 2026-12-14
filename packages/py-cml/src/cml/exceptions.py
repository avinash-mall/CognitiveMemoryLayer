"""Exception hierarchy for cognitive-memory-layer."""

from __future__ import annotations

from typing import Any

from cml.failure_codes import (
    FAILURE_TAXONOMY_VERSION,
    FailureCodeRollup,
    OpFailureCode,
    classify_failure_code,
)


class CMLError(Exception):
    """Base exception for all CML errors.

    Attributes:
        message: Human-readable error description.
        status_code: HTTP status code (if from HTTP response).
        response_body: Raw server response dict (if available).
        request_id: Server request ID for support debugging.
        suggestion: Actionable suggestion for the developer.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: dict[str, Any] | None = None,
        request_id: str | None = None,
        suggestion: str | None = None,
        failure_code: OpFailureCode | str | None = None,
        operation: str | None = None,
    ) -> None:
        full_message = message
        if suggestion:
            full_message += f"\n  Suggestion: {suggestion}"
        if request_id:
            full_message += f"\n  Request ID: {request_id}"
        super().__init__(full_message)
        self.message = message
        self.status_code = status_code
        self.response_body = response_body
        self.request_id = request_id
        self.suggestion = suggestion
        self._failure_code = failure_code
        self.operation = operation

    @property
    def failure_code(self) -> OpFailureCode:
        """Structured machine-parsable `OpFailureCode` for this exception."""
        return classify_failure_code(self, operation=self.operation)

    @property
    def failure_cluster(self) -> str:
        """High-level diagnostic root-cause cluster."""
        return self.failure_code.cluster

    @property
    def is_retryable(self) -> bool:
        """True if transient backoff-and-retry is safe for this failure code."""
        return self.failure_code.is_retryable

    @property
    def retry_advisory(self) -> str:
        """Machine-readable retry guidance token."""
        return self.failure_code.retry_advisory

    def to_diagnostic_dict(self) -> dict[str, Any]:
        """Structured diagnostic payload for crons, rollups, and telemetry logs."""
        return {
            "failure_code": self.failure_code.value,
            "failure_name": self.failure_code.name,
            "failure_cluster": self.failure_cluster,
            "taxonomy_version": FAILURE_TAXONOMY_VERSION,
            "is_retryable": self.is_retryable,
            "retry_advisory": self.retry_advisory,
            "status_code": self.status_code,
            "operation": self.operation,
            "request_id": self.request_id,
            "message": self.message,
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(message={self.message!r}, status_code={self.status_code})"
        )


class AuthenticationError(CMLError):
    """Raised when authentication fails (401)."""

    pass


class AuthorizationError(CMLError):
    """Raised when authorization fails (403)."""

    pass


class NotFoundError(CMLError):
    """Raised when a resource is not found (404)."""

    pass


class ValidationError(CMLError, ValueError):
    """Raised when request validation fails (client-side or HTTP 422)."""

    pass


class RateLimitError(CMLError):
    """Raised when rate limit is exceeded (429)."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        status_code: int | None = None,
        response_body: dict[str, Any] | None = None,
        request_id: str | None = None,
        suggestion: str | None = None,
        failure_code: OpFailureCode | str | None = None,
        operation: str | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            response_body=response_body,
            request_id=request_id,
            suggestion=suggestion,
            failure_code=failure_code,
            operation=operation,
        )
        self.retry_after = retry_after


class ServerError(CMLError):
    """Raised when the server returns 5xx error."""

    pass


class CMLConnectionError(CMLError):
    """Raised when unable to connect to the CML server.

    Note: This is the CML SDK exception, not Python's builtin ConnectionError.
    Use CMLConnectionError (or the ConnectionError alias) when catching CML errors.
    """

    pass


class CMLTimeoutError(CMLError):
    """Raised when a request times out.

    Note: This is the CML SDK exception, not Python's builtin TimeoutError.
    Use CMLTimeoutError (or the TimeoutError alias) when catching CML errors.
    """

    pass


# Backward-compatible aliases (avoid shadowing builtins in new code)
ConnectionError = CMLConnectionError
TimeoutError = CMLTimeoutError


__all__ = [
    "FAILURE_TAXONOMY_VERSION",
    "AuthenticationError",
    "AuthorizationError",
    "CMLConnectionError",
    "CMLError",
    "CMLTimeoutError",
    "ConnectionError",
    "FailureCodeRollup",
    "NotFoundError",
    "OpFailureCode",
    "RateLimitError",
    "ServerError",
    "TimeoutError",
    "ValidationError",
    "classify_failure_code",
]
