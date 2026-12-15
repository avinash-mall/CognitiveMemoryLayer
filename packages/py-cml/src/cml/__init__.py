"""CognitiveMemoryLayer Python SDK."""

from cml._version import __version__
from cml.async_client import AsyncCognitiveMemoryLayer, AsyncNamespacedClient
from cml.client import CognitiveMemoryLayer, NamespacedClient
from cml.config import CMLConfig
from cml.embedded import EmbeddedCognitiveMemoryLayer
from cml.embedded_config import EmbeddedConfig
from cml.exceptions import (
    AuthenticationError,
    AuthorizationError,
    CMLConnectionError,
    CMLError,
    CMLTimeoutError,
    ConnectionError,
    NotFoundError,
    RateLimitError,
    ServerError,
    TimeoutError,
    ValidationError,
)
from cml.failure_codes import (
    FailureCodeRollup,
    OpFailureCode,
    classify_failure_code,
)
from cml.integrations import AsyncCMLIntrinsicClient, CMLIntrinsicClient, CMLOpenAIHelper
from cml.models import (
    DMNOutreachAckRequest,
    DMNOutreachAckResponse,
    DMNOutreachItem,
    DMNOutreachListResponse,
    DMNRunRequest,
    DMNRunResponse,
    DMNStatusResponse,
    DMNSynthesizedInsight,
    FeedbackResponse,
    ForgetResponse,
    HealthResponse,
    IntrinsicCalibrateRequest,
    IntrinsicCalibrateResponse,
    IntrinsicGenerateRequest,
    IntrinsicGenerateResponse,
    LayerSteeringDelta,
    LogitDeltaItem,
    MemoryItem,
    MemorySource,
    MemoryStatus,
    MemoryType,
    OperationType,
    ReadResponse,
    ResourceProbeSnapshot,
    SessionContextResponse,
    SessionResponse,
    SimulateResponse,
    StatsResponse,
    SteeringVerificationArmResult,
    SteeringVerificationRequest,
    SteeringVerificationResponse,
    SubconsciousRecallItem,
    TurnResponse,
    UpdateResponse,
    WindowConsolidateResponse,
    WriteBatchResponse,
    WriteBatchTurn,
    WriteResponse,
)
from cml.utils.logging import configure_logging


def __getattr__(name: str):
    if name == "FAILURE_TAXONOMY_VERSION":
        from cml.failure_codes import FAILURE_TAXONOMY_VERSION

        return FAILURE_TAXONOMY_VERSION
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AsyncCMLIntrinsicClient",
    "AsyncCognitiveMemoryLayer",
    "AsyncNamespacedClient",
    "AuthenticationError",
    "AuthorizationError",
    "CMLConfig",
    "CMLConnectionError",
    "CMLError",
    "CMLIntrinsicClient",
    "CMLOpenAIHelper",
    "CMLTimeoutError",
    "CognitiveMemoryLayer",
    "ConnectionError",
    "DMNOutreachAckRequest",
    "DMNOutreachAckResponse",
    "DMNOutreachItem",
    "DMNOutreachListResponse",
    "DMNRunRequest",
    "DMNRunResponse",
    "DMNStatusResponse",
    "DMNSynthesizedInsight",
    "EmbeddedCognitiveMemoryLayer",
    "EmbeddedConfig",
    "FailureCodeRollup",
    "FeedbackResponse",
    "ForgetResponse",
    "HealthResponse",
    "IntrinsicCalibrateRequest",
    "IntrinsicCalibrateResponse",
    "IntrinsicGenerateRequest",
    "IntrinsicGenerateResponse",
    "LayerSteeringDelta",
    "LogitDeltaItem",
    "MemoryItem",
    "MemorySource",
    "MemoryStatus",
    "MemoryType",
    "NamespacedClient",
    "NotFoundError",
    "OpFailureCode",
    "OperationType",
    "RateLimitError",
    "ReadResponse",
    "ResourceProbeSnapshot",
    "ServerError",
    "SessionContextResponse",
    "SessionResponse",
    "SimulateResponse",
    "StatsResponse",
    "SteeringVerificationArmResult",
    "SteeringVerificationRequest",
    "SteeringVerificationResponse",
    "SubconsciousRecallItem",
    "TimeoutError",
    "TurnResponse",
    "UpdateResponse",
    "ValidationError",
    "WindowConsolidateResponse",
    "WriteBatchResponse",
    "WriteBatchTurn",
    "WriteResponse",
    "__version__",
    "classify_failure_code",
    "configure_logging",
]
