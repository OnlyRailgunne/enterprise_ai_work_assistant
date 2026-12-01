from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

ApprovalType = Literal["approval_required"]
ChatStatus = Literal["completed", "approval_required", "failed"]
ApprovalOperationStatus = Literal["completed", "processing", "error"]
ApprovalDbStatus = Literal[
    "pending",
    "processing",
    "approved",
    "sent",
    "rejected",
    "failed",
    "expired",
]
EmailOutcomeStatus = Literal["sent", "failed", "rejected", "cancelled", "unknown"]


class ChatRequest(BaseModel):
    session_id: str
    message: str
    request_id: UUID | None = None


class ApprovalRequest(BaseModel):
    session_id: str | None = None
    approval_id: UUID | None = None
    approved: bool

    @model_validator(mode="after")
    def require_approval_target(self):
        if self.approval_id is None and not self.session_id:
            raise ValueError("session_id or approval_id is required")
        return self


class ApprovalInfo(BaseModel):
    approval_id: str
    type: str
    state: ApprovalDbStatus | None = None
    draft_id: str | None = None
    subject: str | None = None
    recipients: list[Any] | None = None
    expires_at: str | None = None
    message: str | None = None
    reason: str | None = None
    request_id: str | None = None
    action: str | None = None
    task_id: str | None = None
    task_version: int | None = None
    task: dict[str, Any] | None = None
    changes: dict[str, Any] | None = None


class TaskOperationInfo(BaseModel):
    type: Literal["task_operation"] = "task_operation"
    status: Literal["completed", "failed"]
    action: Literal["create", "update", "complete", "cancel", "restore"]
    request_id: str | None = None
    operation_id: str | None = None
    task: dict[str, Any] | None = None
    version: int | None = None
    changes: dict[str, Any] = Field(default_factory=dict)
    idempotent_replay: bool = False
    error_code: str | None = None
    message: str | None = None


class EmailOutcome(BaseModel):
    status: EmailOutcomeStatus
    reason: str | None = None
    source: Literal["structured", "legacy"] = "structured"


class ChatResponse(BaseModel):
    session_id: str
    status: ChatStatus
    approval: ApprovalInfo | None = None
    email_outcome: EmailOutcome | None = None
    task_operation: TaskOperationInfo | None = None
    response: str | None = None
    failure_reason: str | None = None


class ApprovalResponse(BaseModel):
    session_id: str
    status: ApprovalOperationStatus
    approved: bool | None = None
    approval: ApprovalInfo | None = None
    email_outcome: EmailOutcome | None = None
    task_operation: TaskOperationInfo | None = None
    response: str | None = None
    message: str | None = None
    failure_reason: str | None = None


class ApprovalRecoveryResponse(BaseModel):
    session_id: str
    approval: ApprovalInfo | None = None