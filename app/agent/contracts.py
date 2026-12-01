"""
Cross-boundary business contracts (P1) for the multi-agent runtime.

This module defines the DATA CONTRACTS that cross the boundary between the
Coordinator and the SubAgents, and the boundary between one SubAgent and the
next.

Following the project principles:
- Principle 3: what crosses a boundary is a *contract*, never internal state.
- Principle 9: each SubAgent defines its business output contract first.

The contracts here are intentionally small and explicit. They are the single
source of truth used by:
- the SubAgent system prompts (the LLM is told to emit exactly this shape),
- the validator functions below (the runtime verifies the emitted shape),
- the Coordinator (which consumes validated results).

These are structured as TypedDicts so the shape is documented at the type
level and stable across all consumers.
"""

from typing import TypedDict
from uuid import UUID


# ---------------------------------------------------------------------------
# SubAgent status constants (P2: three explicit completion states)
# ---------------------------------------------------------------------------

AGENT_STATUS_COMPLETED = "completed"
AGENT_STATUS_AWAITING_HUMAN = "awaiting_human_approval"
AGENT_STATUS_FAILED = "failed"


# ---------------------------------------------------------------------------
# Business output contracts
# ---------------------------------------------------------------------------


class WorkPlan(TypedDict):
    """
    Structured planning output produced by the Planning Agent.

    Fields:
        project_id: enterprise project identifier.
        project_name: human readable enterprise project name.
        meeting_title: generated title for the planned meeting.
        participants: employee_id values of the planned participants.
        reason: reason for the planned meeting.
    """

    project_id: str
    project_name: str
    meeting_title: str
    participants: list[str]
    reason: str


class EmailDraft(TypedDict):
    """
    Structured communication output produced by the Communication Agent.

    Fields:
        recipients: list of recipient addresses for the email.
        subject: email subject line.
        content: full email body.
    """

    recipients: list[str]
    subject: str
    content: str


class EmailSendResult(TypedDict):
    """
    Structured email operation outcome produced by the Email Agent.

    Fields:
        status: either "sent" or "cancelled".
        draft_id: identifier of the email draft that was acted upon.
        reason: human readable explanation of the outcome.
    """

    status: str
    draft_id: str
    reason: str


class PlanFailure(TypedDict):
    """
    Structured failure payload returned by the Planning Agent when the
    planning goal cannot be completed with the available information.

    Fields:
        error: human readable reason the plan could not be produced.
    """

    error: str


class ProjectInfo(TypedDict):
    """Structured read-only project information returned by the Coordinator."""

    project_id: str
    name: str
    description: str | None
    status: str
    created_at: str
    updated_at: str


class TaskInfo(TypedDict):
    """Structured task data returned by read-only task queries."""

    id: str
    title: str
    description: str | None
    status: str
    priority: str
    employee_id: str | None
    project_id: str | None
    due_date: str | None
    created_at: str | None
    updated_at: str | None


class TaskList(TypedDict):
    """Structured result for a project-scoped task list query."""

    project_id: str
    status: str | None
    tasks: list[TaskInfo]


class TaskOperationResult(TypedDict, total=False):
    """Structured outcome of one task write request."""

    type: str
    status: str
    action: str
    request_id: str | None
    operation_id: str | None
    task: TaskInfo | None
    version: int | None
    changes: dict[str, object]
    idempotent_replay: bool
    error_code: str | None
    message: str


class TaskApprovalPayload(TypedDict):
    """Immutable task operation snapshot shown to and executed for approval."""

    type: str
    action: str
    request_id: str
    session_id: str
    requester_id: str
    task_id: str
    expected_version: int
    changes: dict[str, object]
    task_before: TaskInfo
    diff: dict[str, dict[str, object]]


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------


def validate_project_info(data: dict) -> tuple[bool, str]:
    """Validate a successful project_info payload without inventing fields."""
    if not isinstance(data, dict):
        return False, "ProjectInfo must be a JSON object."

    if "error" in data:
        return False, str(data["error"])

    required_fields = ["project_id", "name", "status"]
    missing_fields = [field for field in required_fields if not data.get(field)]
    if missing_fields:
        return (
            False,
            "ProjectInfo is missing required fields: "
            + ", ".join(missing_fields),
        )

    if not isinstance(data["project_id"], str):
        return False, "ProjectInfo project_id must be a string."
    if not isinstance(data["name"], str):
        return False, "ProjectInfo name must be a string."
    if not isinstance(data["status"], str):
        return False, "ProjectInfo status must be a string."

    return True, ""


def validate_task_info(data: object) -> tuple[bool, str]:
    """Validate a task record without filling missing or invalid fields."""
    if not isinstance(data, dict):
        return False, "TaskInfo must be a JSON object."

    if "error" in data:
        return False, str(data["error"])

    required_strings = ("id", "title", "status", "priority")
    for field in required_strings:
        value = data.get(field)
        if not isinstance(value, str) or not value.strip():
            return False, f"TaskInfo field '{field}' must be a non-empty string."

    nullable_strings = (
        "description",
        "employee_id",
        "project_id",
        "due_date",
        "created_at",
        "updated_at",
    )
    for field in nullable_strings:
        if field not in data:
            return False, f"TaskInfo is missing required field '{field}'."
        value = data[field]
        if value is not None and not isinstance(value, str):
            return False, f"TaskInfo field '{field}' must be a string or null."

    return True, ""


def validate_task_list(data: object) -> tuple[bool, str]:
    """Validate a project-scoped TaskList, including every returned task."""
    if not isinstance(data, dict):
        return False, "TaskList must be a JSON object."

    project_id = data.get("project_id")
    if not isinstance(project_id, str) or not project_id.strip():
        return False, "TaskList project_id must be a non-empty string."

    status = data.get("status")
    if status is not None and (
        not isinstance(status, str) or not status.strip()
    ):
        return False, "TaskList status must be a non-empty string or null."

    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        return False, "TaskList tasks must be a list."

    for index, task in enumerate(tasks):
        valid, reason = validate_task_info(task)
        if not valid:
            return False, f"TaskList item {index}: {reason}"

    return True, ""


def validate_task_operation_result(data: object) -> tuple[bool, str]:
    """Validate the API-facing task write result without inferring success."""
    if not isinstance(data, dict) or data.get("type") != "task_operation":
        return False, "TaskOperationResult must have type 'task_operation'."
    if data.get("status") not in {"completed", "failed"}:
        return False, "TaskOperationResult status is invalid."
    if data.get("action") not in {
        "create",
        "update",
        "complete",
        "cancel",
        "restore",
    }:
        return False, "TaskOperationResult action is invalid."
    if data.get("request_id") is not None and not isinstance(
        data["request_id"], str
    ):
        return False, "TaskOperationResult request_id must be a string or null."
    if "idempotent_replay" in data and not isinstance(
        data["idempotent_replay"], bool
    ):
        return False, "TaskOperationResult idempotent_replay must be a boolean."

    if data["status"] == "completed":
        if not isinstance(data.get("request_id"), str):
            return False, "A completed task operation requires request_id."
        if not isinstance(data.get("operation_id"), str):
            return False, "A completed task operation requires operation_id."
        valid, reason = validate_task_info(data.get("task"))
        if not valid:
            return False, f"TaskOperationResult task: {reason}"
        version = data.get("version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            return False, "A completed task operation requires a positive version."
    elif (
        not isinstance(data.get("error_code"), str)
        or not isinstance(data.get("message"), str)
    ):
        return False, "A failed task operation requires an error and message."

    return True, ""


def validate_task_approval_payload(data: object) -> tuple[bool, str]:
    """Validate the immutable snapshot persisted for a task approval."""
    if not isinstance(data, dict) or data.get("type") != "task_operation":
        return False, "Task approval payload must have type 'task_operation'."
    if data.get("action") != "update":
        return False, "Only task updates may use this approval payload."

    for field in ("request_id", "session_id", "task_id"):
        value = data.get(field)
        if not isinstance(value, str):
            return False, f"Task approval field '{field}' must be a UUID."
        try:
            UUID(value)
        except ValueError:
            return False, f"Task approval field '{field}' must be a UUID."

    requester_id = data.get("requester_id")
    if not isinstance(requester_id, str) or not requester_id.strip():
        return False, "Task approval requester_id must be a non-empty string."

    expected_version = data.get("expected_version")
    if (
        not isinstance(expected_version, int)
        or isinstance(expected_version, bool)
        or expected_version < 1
    ):
        return False, "Task approval expected_version must be a positive integer."

    changes = data.get("changes")
    if not isinstance(changes, dict) or not changes:
        return False, "Task approval changes must be a non-empty object."

    task_before = data.get("task_before")
    valid, reason = validate_task_info(task_before)
    if not valid:
        return False, f"Task approval task_before: {reason}"
    if not isinstance(task_before, dict):
        return False, "Task approval task_before must be an object."
    if task_before.get("id") != str(UUID(data["task_id"])):
        return False, "Task approval task_before id does not match task_id."

    if not isinstance(data.get("diff"), dict):
        return False, "Task approval diff must be an object."
    return True, ""


def validate_work_plan(data: dict) -> tuple[bool, str]:
    """
    Validate a WorkPlan payload.

    A payload is valid when every required field is present and non-empty,
    and when "participants" is a non-empty list of strings.

    A payload containing an "error" field is treated as an explicit
    planning failure and reported as valid with the error text preserved.

    Args:
        data: Raw dictionary to validate as a WorkPlan.

    Returns:
        A tuple of (is_valid, reason). When valid, reason is an empty
        string. When invalid, reason describes the first problem found.
    """
    if not isinstance(data, dict):
        return False, "WorkPlan must be a JSON object."

    if "error" in data:
        return True, str(data["error"])

    required_fields = [
        "project_id",
        "project_name",
        "meeting_title",
        "participants",
        "reason",
    ]

    missing_fields = [
        field
        for field in required_fields
        if not data.get(field)
    ]

    if missing_fields:
        return (
            False,
            "WorkPlan is missing required fields: "
            + ", ".join(missing_fields),
        )

    participants = data["participants"]

    if not isinstance(participants, list):
        return False, "WorkPlan participants must be a list."

    if not participants:
        return False, "WorkPlan participants cannot be empty."

    return True, ""


def validate_email_draft(data: dict) -> tuple[bool, str]:
    """
    Validate an EmailDraft payload.

    A payload is valid when "recipients", "subject", and "content" are all
    present, and when "recipients" is a non-empty list.

    Args:
        data: Raw dictionary to validate as an EmailDraft.

    Returns:
        A tuple of (is_valid, reason). When valid, reason is an empty
        string. When invalid, reason describes the first problem found.
    """
    if not isinstance(data, dict):
        return False, "EmailDraft must be a JSON object."

    if "error" in data:
        return False, str(data["error"])

    required_fields = [
        "recipients",
        "subject",
        "content",
    ]

    missing_fields = [
        field
        for field in required_fields
        if not data.get(field)
    ]

    if missing_fields:
        return (
            False,
            "EmailDraft is missing required fields: "
            + ", ".join(missing_fields),
        )

    recipients = data["recipients"]

    if not isinstance(recipients, list):
        return False, "EmailDraft recipients must be a list."

    if not recipients:
        return False, "EmailDraft recipients cannot be empty."

    return True, ""


def validate_email_send_result(data: dict) -> tuple[bool, str]:
    """
    Validate an EmailSendResult payload.

    A payload is valid when "status" is one of the allowed values
    ("sent" or "cancelled") and when "draft_id" is a non-empty string.

    Args:
        data: Raw dictionary to validate as an EmailSendResult.

    Returns:
        A tuple of (is_valid, reason). When valid, reason is an empty
        string. When invalid, reason describes the first problem found.
    """
    if not isinstance(data, dict):
        return False, "EmailSendResult must be a JSON object."

    if "error" in data:
        return False, str(data["error"])

    status = data.get("status")

    if status not in ("sent", "cancelled"):
        return (
            False,
            "EmailSendResult status must be one of: sent, cancelled.",
        )

    draft_id = data.get("draft_id")

    if not isinstance(draft_id, str) or not draft_id:
        return False, "EmailSendResult draft_id must be a non-empty string."

    return True, ""