"""Internal request models for constructing API payloads."""

from __future__ import annotations

from cml_contracts.models import (
    BulkActionRequest,
    ConfigUpdateRequest,
    CreateSessionRequest,
    DashboardConsolidateRequest,
    DashboardFeedbackRequest,
    DashboardForgetRequest,
    DashboardForgettingPreviewRequest,
    DashboardReconsolidateRequest,
    DashboardRetrievalRequest,
    DashboardSimulateRequest,
    DashboardWindowConsolidateRequest,
    DashboardWriteSimulationRequest,
    DMNEffectorKind,
    DMNOutreachAckRequest,
    DMNRunRequest,
    FeedbackRequest,
    ForgetRequest,
    IntrinsicCalibrateRequest,
    IntrinsicGenerateRequest,
    ProcessTurnRequest,
    ReadMemoryRequest,
    SimulateRequest,
    SteeringVerificationRequest,
    UpdateMemoryRequest,
    WindowConsolidateRequest,
    WriteBatchRequest,
    WriteBatchTurn,
    WriteMemoryRequest,
)

__all__ = [
    "BulkActionRequest",
    "ConfigUpdateRequest",
    "CreateSessionRequest",
    "DMNEffectorKind",
    "DMNOutreachAckRequest",
    "DMNRunRequest",
    "DashboardConsolidateRequest",
    "DashboardFeedbackRequest",
    "DashboardForgetRequest",
    "DashboardForgettingPreviewRequest",
    "DashboardReconsolidateRequest",
    "DashboardRetrievalRequest",
    "DashboardSimulateRequest",
    "DashboardWindowConsolidateRequest",
    "DashboardWriteSimulationRequest",
    "FeedbackRequest",
    "ForgetRequest",
    "IntrinsicCalibrateRequest",
    "IntrinsicGenerateRequest",
    "ReadRequest",
    "SimulateRequest",
    "SteeringVerificationRequest",
    "TurnRequest",
    "UpdateRequest",
    "WindowConsolidateRequest",
    "WriteBatchRequest",
    "WriteBatchTurn",
    "WriteRequest",
]

# Renamed SDK twins of the canonical server contracts, unified in
# ``cml_contracts.models``. Kept as importable aliases so the public
# ``cml.models`` surface is unchanged.
WriteRequest = WriteMemoryRequest
TurnRequest = ProcessTurnRequest
UpdateRequest = UpdateMemoryRequest
ReadRequest = ReadMemoryRequest
