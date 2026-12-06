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
from cml.integrations import AsyncCMLIntrinsicClient, CMLIntrinsicClient, CMLOpenAIHelper
from cml.models import (
    FeedbackResponse,
    HealthResponse,
    MemorySource,
    MemoryStatus,
    MemoryType,
    OperationType,
    ReadResponse,
    SimulateResponse,
    TurnResponse,
    WindowConsolidateResponse,
    WriteBatchResponse,
    WriteBatchTurn,
    WriteResponse,
)
from cml.utils.logging import configure_logging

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
    "EmbeddedCognitiveMemoryLayer",
    "EmbeddedConfig",
    "FeedbackResponse",
    "HealthResponse",
    "MemorySource",
    "MemoryStatus",
    "MemoryType",
    "NamespacedClient",
    "NotFoundError",
    "OperationType",
    "RateLimitError",
    "ReadResponse",
    "ServerError",
    "SimulateResponse",
    "TimeoutError",
    "TurnResponse",
    "ValidationError",
    "WindowConsolidateResponse",
    "WriteBatchResponse",
    "WriteBatchTurn",
    "WriteResponse",
    "__version__",
    "configure_logging",
]
