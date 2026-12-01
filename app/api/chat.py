import json
import logging
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.agent.service import resume_agent, run_agent
from app.agent.contracts import (
    validate_task_info,
    validate_task_approval_payload,
    validate_task_operation_result,
)
from app.api.actor import task_approver_context, task_requester_context
from app.api.schemas import (
    ApprovalResponse,
    ApprovalRequest,
    ApprovalRecoveryResponse,
    ChatResponse,
    ChatRequest,
)
from app.db import (
    TaskPersistenceError,
    claim_hitl_approval,
    claim_task_approval,
    create_task_hitl_approval,
    create_hitl_approval,
    create_session,
    expire_task_approval,
    fail_task_approval,
    get_hitl_approval,
    get_task_operation_by_approval,
    get_active_approval_for_session,
    mark_task_approval_recovery_required,
    recover_stale_processing_approval,
    recover_stale_processing_approvals,
    reject_task_approval,
    save_message,
    session_exists,
    transition_hitl_approval,
)
from app.task_service import TaskOperationError
from app.tools.task import get_task_with_version, update_task

logger = logging.getLogger(__name__)


router = APIRouter()

_APPROVAL_DB_STATES = {
    "pending",
    "processing",
    "approved",
    "sent",
    "rejected",
    "failed",
    "expired",
}
_EMAIL_OUTCOME_STRUCTURAL_STATES = {"sent", "cancelled"}
_LEGACY_EMAIL_OUTCOME_STATES = {
    "sent",
    "failed",
    "rejected",
    "cancelled",
    "unknown",
}


def _clean_text(value: Any, *, max_length: int = 500) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:max_length]


def _approval_type(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "approval_required"


def _approval_state(value: Any) -> str | None:
    if isinstance(value, str) and value in _APPROVAL_DB_STATES:
        return value
    return None


def _email_outcome_status(value: Any) -> str:
    if isinstance(value, str) and value in _LEGACY_EMAIL_OUTCOME_STATES:
        return value
    return "unknown"


def _email_outcome(result: dict | Any, approved: bool) -> dict:
    """Expose the same conservative mapping as HITL transitions to clients.

    Structured graph output remains primary. Text markers only remain a
    legacy fallback when no structured ``email_status`` is present.
    """
    if isinstance(result, dict) and result.get("email_status"):
        status = _email_outcome_status(result.get("email_status"))
        reason = _clean_text(result.get("email_reason"))
        if status == "sent":
            reason = None
        return {"status": status, "reason": reason, "source": "structured"}

    status, reason = _map_email_outcome(result, approved)
    status = _email_outcome_status(status)
    return {
        "status": status,
        "reason": _clean_text(reason),
        "source": "legacy",
    }


def _approval_info(
    row: dict | Any,
    payload: dict | Any | None = None,
    *,
    state: str | None = None,
) -> dict | None:
    if not isinstance(row, dict):
        return None
    approval_id = row.get("approval_id")
    if approval_id is None:
        return None
    payload_data = payload if isinstance(payload, dict) else {}
    payload_state = (
        payload_data.get("state") or payload_data.get("approval_state")
    )
    return {
        "approval_id": str(approval_id),
        "type": _approval_type(
            row.get("type") or payload_data.get("type") or "approval_required"
        ),
        "state": _approval_state(
            state or row.get("status") or payload_state
        ),
        "draft_id": _clean_text(row.get("draft_id") or payload_data.get("draft_id")),
        "subject": _clean_text(payload_data.get("subject")),
        "recipients": payload_data.get("recipients"),
        "expires_at": str(row["expires_at"]) if row.get("expires_at") else None,
        "message": _clean_text(row.get("message") or payload_data.get("message")),
        "reason": _clean_text(row.get("reason") or payload_data.get("reason")),
        "request_id": (
            str(row["request_id"])
            if row.get("request_id")
            else _clean_text(payload_data.get("request_id"))
        ),
        "action": _clean_text(payload_data.get("action")),
        "task_id": _clean_text(payload_data.get("task_id")),
        "task_version": payload_data.get("expected_version"),
        "task": payload_data.get("task_before"),
        "changes": payload_data.get("diff"),
    }


def _public_failure_reason(exc: Exception, *, fallback: str) -> str:
    logger.exception("API failure: %s", fallback)
    return fallback


# ==================================================================
# Email-outcome mapping (Phase 2)
#
# Resume 路径内部 langgraph -> resume_email_agent -> _approve_and_send ->
# validate_email_send_result 已经把实际的体感语义（完成的 / 取消的 /
# 失败的）精炼到了一个字符串里，但那字符串不能被 API 直接拿到。
# 且 `resume_agent` 仅返回 `{"result": "..."}`，持有一个 dict 化的
# AgentResult 或 string。 为了不**在未经确认的情况下**宣称 "邮件已发"，
# 把 resume 的表层字符串映射为 HITL 表的一个确定状态。
#
# 规则——保守：未能确认成功时，宁可记 `failed`（不 `sent`）：
#   1. approved=False —— 必 rejected（不论 text）。
#   2. approved  +  bad/failed marker  —— failed + reason。
#   3. approved  +  positive marker  —— sent。
#   4. 以上都栈不中 —— failed + "cannot confirm send outcome"（保护
#      用户不被 stuck at pending/processing 且不失 幂等）。
# ==================================================================
_POSITIVE_OUTCOME_MARKERS = (
    "邮件发送已完成",
    "邮件已发送",
    "email sent",
    "send success",
    "sent to",
)
_NEGATIVE_OUTCOME_MARKERS = (
    "发送失败",
    "email send failed",
    "send failure",
    "send failed",
    "mcp returned an error",
    "mcp reported failure",
    "send timeout",
    "approve failed",
    "draft already in state",
)


def _map_email_outcome(result: dict, approved: bool) -> tuple[str, str | None]:
    """Given the raw `resume_agent` dict output, map to ``(status, reason)``.

    Never declare ``sent`` unless the resume output carries an explicit
    success marker. Ambiguous output becomes ``failed`` so the approval
    row is move-out of ``processing`` and the caller can re-create a
    new approval (which is the documented safe recovery path).
    """
    if not approved:
        return ("rejected", None)

    raw = result.get("result", "")
    if not isinstance(raw, str):
        raw = str(raw) if raw is not None else ""
    lower = raw.lower()

    for marker in _NEGATIVE_OUTCOME_MARKERS:
        if marker.lower() in lower:
            return (
                "failed",
                f"Send reported failure: {raw[:200]!r}",
            )
    for marker in _POSITIVE_OUTCOME_MARKERS:
        if marker.lower() in lower:
            return ("sent", None)

    # No matching marker: we cannot externally confirm the email went
    # out.  This branch is intentionally conservative — it records a
    # (non-fatal) failure reason so the approval row leaves `processing`.
    return (
        "failed",
        "Cannot confirm send outcome; treated as unconfirmed.",
    )


def _resolve_email_outcome(
    result: dict | Any, approved: bool
) -> tuple[str, str | None]:
    """Map the resume output to ``(outcome_status, outcome_reason)``.

    Option A — structured-first with legacy text-marker fallback:

    1. When ``result`` is a dict carrying a non-empty ``email_status``
       (produced by ``_end_node`` in service.py from the structured
       email AgentResult data), use that directly:

           * ``"sent"``        → ``("sent", None)``
           * ``"cancelled"``   → ``("failed", reason)``
           * other / unknown   → ``("failed", "Unrecognized ...")``

       This removes the fragile coupling between ``_format_final_result``
       display text and ``_map_email_outcome`` text markers.

    2. When ``email_status`` is absent (legacy checkpoints, or when the
       graph returns something that is not a plain dict), fall back to
       the existing text-marker / approved-flag logic in
       ``_map_email_outcome``.  This preserves the explicit
       ``approved=False → rejected`` short-circuit.
    """
    if not isinstance(result, dict):
        return _map_email_outcome({}, approved)

    email_status = result.get("email_status")

    if not email_status:
        # No structured signal — use the text-marker / approved-flag logic.
        return _map_email_outcome(result, approved)

    if email_status == "sent":
        return ("sent", None)

    if email_status == "cancelled":
        reason = result.get("email_reason")
        return (
            "failed",
            str(reason) if reason else "Send cancelled.",
        )

    # Present but not one of the known values: do NOT reinterpret the
    # display string as authoritative.  Treat as a safe failure so the
    # approval row leaves ``processing``.
    logger.warning(
        "Unrecognized email_status %r from resume; treating as failure",
        email_status,
    )
    return ("failed", f"Unrecognized email_status: {email_status!r}")


# Case B stale-recovery threshold — kept consistent with
# ``recover_stale_processing_approvals`` (db.py) default.  This is NOT a
# proof the previous worker is dead; it is only the lower bound on how
# long an execution may *legitimately* take before we consider the row
# a candidate for a guarded reset.  The actual reset is still protected
# by the execution_token CAS and the draft-state check below.
STALE_PROCESSING_THRESHOLD_MINUTES = 5


def _draft_status_for_recovery(draft_id) -> str | None:
    """Look up ``email_drafts.status`` for the recovery decision.

    Returns the status string, or ``None`` when the id is not a valid
    UUID / the row is missing / the lookup fails.  Callers treat
    ``None`` (and any value other than exactly ``'sent'``) as "not
    confirmed sent", so an already-sent draft can never be reset to a
    sendable state.
    """
    try:
        from app.db import get_connection, _is_valid_uuid

        if not _is_valid_uuid(draft_id):
            return None
        with get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT status FROM email_drafts WHERE id = %s", (draft_id,)
            )
            row = cursor.fetchone()
        return row[0] if row else None
    except Exception as exc:  # noqa: BLE001 - recovery must not 500
        logger.warning(
            "Draft status lookup failed for recovery (draft_id=%s): %s",
            draft_id,
            exc,
        )
        return None


def _is_stale_processing(active: dict) -> bool:
    """True when a ``processing`` row's ``claimed_at`` is older than the
    stale threshold.

    ``active['claimed_at']`` comes back from the DB as an aware
    ``datetime``.  A row without a ``claimed_at`` (shouldn't happen for a
    ``processing`` row, but be defensive) is treated as NOT stale — we do
    not reset rows whose claim time we cannot verify.
    """
    claimed_at = active.get("claimed_at")
    if claimed_at is None:
        return False
    try:
        from datetime import datetime, timezone

        if claimed_at.tzinfo is None:
            claimed_at = claimed_at.replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - claimed_at
        return age.total_seconds() >= (
            STALE_PROCESSING_THRESHOLD_MINUTES * 60
        )
    except Exception:  # noqa: BLE001 - never reset on an odd timestamp
        return False


def _extract_failure_reason(result: dict) -> str | None:
    """Pick the most specific safe failure reason from the graph result.

    Read order:
      1. ``next_action.reason`` — the canonical place where
         ``normalize_goal`` (goal.py) and other coordinator branches
         attach the failure text into CoordinatorState
         (``next_action`` is last-write-wins in LangGraph, so the
         normalize-node's failure reason survives ``_coordinator_node``
         because coordinator preserves it — see ``coordinator_agent``
         terminal-branch in ``app/agent/coordinator.py``).
      2. top-level ``reason`` — legacy slot; some older hand-built result
         dicts may still carry it.
      3. None → caller falls back to the generic phrase.

    Intentionally does NOT read a top-level ``failure_reason``: that key
    is not part of the CoordinatorState schema and is only a
    presentation-level field the endpoint itself writes into the
    response.
    """
    if not isinstance(result, dict):
        return None

    next_action = result.get("next_action")
    if isinstance(next_action, dict):
        reason = next_action.get("reason")
        if isinstance(reason, str) and reason.strip():
            return _clean_text(reason)

    legacy = result.get("reason")
    if isinstance(legacy, str) and legacy.strip():
        return _clean_text(legacy)

    return None


def _task_operation_from_db(
    row: dict,
    operation: dict,
    *,
    idempotent_replay: bool = False,
) -> dict | None:
        payload = row.get("payload")
        if not isinstance(payload, dict) or not isinstance(operation, dict):
            return None
        raw_operation_id = operation.get("operation_id")
        raw_request_id = operation.get("request_id")
        if not isinstance(raw_operation_id, str) or not isinstance(
            raw_request_id, str
        ):
            return None
        operation_id = raw_operation_id
        request_id = raw_request_id
        if (
            payload.get("request_id") != request_id
            or str(row.get("request_id")) != request_id
        ):
            return None
        result = operation.get("result")
        if not isinstance(result, dict):
            return None
        if result.get("operation_id") != operation_id:
            return None
        task = result.get("task")
        valid, _ = validate_task_info(task)
        if not valid:
            return None
        output = {
            "type": "task_operation",
            "status": "completed",
            "action": payload.get("action"),
            "request_id": request_id,
            "operation_id": operation_id,
            "task": task,
            "version": result.get("version"),
            "changes": payload.get("diff", {}),
            "idempotent_replay": idempotent_replay,
        }
        valid, _ = validate_task_operation_result(output)
        return output if valid else None


def _task_approval_response(
        row: dict,
        *,
        state: str | None = None,
        status: str = "completed",
        approved: bool | None = None,
        message: str | None = None,
        task_operation: dict | None = None,
        failure_reason: str | None = None,
) -> dict:
        payload = row.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        return {
            "session_id": str(row.get("session_id") or ""),
            "status": status,
            "approved": approved,
            "approval": _approval_info(row, payload, state=state),
            "task_operation": task_operation,
            "response": message,
            "message": message if status == "error" else None,
            "failure_reason": failure_reason,
        }


def _handle_task_approval(request: ApprovalRequest, row: dict) -> dict:
        approval_id = row["approval_id"]
        session_id = str(row.get("session_id") or "")
        if request.session_id and request.session_id != session_id:
            return _task_approval_response(
                row,
                status="error",
                message="Approval does not belong to the supplied session.",
                failure_reason="approval_session_mismatch",
            )

        payload = row.get("payload")
        if not isinstance(payload, dict) or payload.get("type") != "task_operation":
            return _task_approval_response(
                row,
                status="error",
                message="The approval payload is invalid.",
                failure_reason="invalid_task_approval",
            )
        valid_payload, _ = validate_task_approval_payload(payload)
        if not valid_payload:
            return _task_approval_response(
                row,
                state=row.get("status"),
                status="error",
                message="The stored task approval snapshot is invalid.",
                failure_reason="invalid_task_approval_snapshot",
            )

        approver = task_approver_context()
        if not isinstance(approver, dict):
            return _task_approval_response(
                row,
                state=row.get("status"),
                status="error",
                message="Task approvals are disabled without a trusted approver.",
                failure_reason="authorization_unavailable",
            )
        approver_id = approver.get("actor_id")
        if (
            not isinstance(approver_id, str)
            or "platform_admin" not in approver.get("roles", [])
        ):
            return _task_approval_response(
                row,
                state=row.get("status"),
                status="error",
                message="The current actor is not authorized to approve tasks.",
                failure_reason="forbidden",
            )
        requester_id = row.get("requested_by")
        if not isinstance(requester_id, str) or requester_id == approver_id:
            return _task_approval_response(
                row,
                state=row.get("status"),
                status="error",
                message="The requester cannot approve their own task change.",
                failure_reason="self_approval_forbidden",
            )
        if (
            payload.get("session_id") != session_id
            or payload.get("requester_id") != requester_id
            or str(row.get("request_id")) != payload.get("request_id")
        ):
            return _task_approval_response(
                row,
                state=row.get("status"),
                status="error",
                message="The approval snapshot does not match its stored owner.",
                failure_reason="approval_snapshot_mismatch",
            )

        current_status = row.get("status")
        try:
            operation = get_task_operation_by_approval(approval_id)
        except Exception as exc:
            logger.exception("Could not read the task approval operation.")
            return _task_approval_response(
                row,
                state=current_status,
                status="error",
                message="Task approval state could not be verified.",
                failure_reason=f"approval_read_failed:{type(exc).__name__}",
            )
        if current_status == "approved":
            task_operation = (
                _task_operation_from_db(
                    row,
                    operation,
                    idempotent_replay=True,
                )
                if operation
                else None
            )
            if task_operation is None:
                return _task_approval_response(
                    row,
                    state="approved",
                    status="error",
                    message=(
                        "Approval is approved but its task operation record "
                        "is missing; operator review is required."
                    ),
                    failure_reason="approved_operation_missing",
                )
            return _task_approval_response(
                row,
                state="approved",
                approved=True,
                task_operation=task_operation,
                message="Task change approved and applied.",
            )

        if operation is not None:
            token = row.get("execution_token")
            if current_status == "processing" and token is not None:
                try:
                    mark_task_approval_recovery_required(
                        approval_id,
                        execution_token=token,
                        failure_reason=(
                            "Operation exists while approval is processing."
                        ),
                    )
                except Exception:
                    logger.exception(
                        "Could not mark ambiguous task approval for recovery."
                    )
            return _task_approval_response(
                row,
                state=current_status,
                status="processing",
                message="Approval outcome is ambiguous; automatic replay was withheld.",
                failure_reason="operation_approval_state_mismatch",
            )

        if current_status in {"rejected", "failed", "expired"}:
            return _task_approval_response(
                row,
                state=current_status,
                status="completed" if current_status == "rejected" else "error",
                approved=False if current_status == "rejected" else None,
                message=(
                    "Task change was rejected."
                    if current_status == "rejected"
                    else row.get("failure_reason") or f"Approval is {current_status}."
                ),
                failure_reason=row.get("failure_reason"),
            )

        if current_status not in {"pending", "processing"}:
            return _task_approval_response(
                row,
                state=current_status,
                status="error",
                message="The task approval has an unsupported state.",
                failure_reason="invalid_approval_state",
            )

        if not request.approved:
            if current_status == "processing":
                return _task_approval_response(
                    row,
                    state="processing",
                    status="processing",
                    message="This approval is already being processed.",
                )
            rejected = reject_task_approval(
                approval_id,
                approver_id=approver_id,
            )
            latest = rejected or get_hitl_approval(approval_id) or row
            if rejected is None and latest.get("status") == "pending":
                latest = (
                    expire_task_approval(approval_id)
                    or get_hitl_approval(approval_id)
                    or latest
                )
            if latest.get("status") == "approved":
                operation = get_task_operation_by_approval(approval_id)
                completed = (
                    _task_operation_from_db(
                        latest,
                        operation,
                        idempotent_replay=True,
                    )
                    if operation
                    else None
                )
                if completed is not None:
                    return _task_approval_response(
                        latest,
                        state="approved",
                        approved=True,
                        task_operation=completed,
                        message="Task change approved and applied.",
                    )
            final_state = latest.get("status")
            return _task_approval_response(
                latest,
                state=final_state,
                status="completed" if final_state == "rejected" else "error",
                approved=False if final_state == "rejected" else None,
                message=(
                    "Task change was rejected."
                    if final_state == "rejected"
                    else (
                        "This task approval has expired."
                        if final_state == "expired"
                        else f"Approval is {final_state or 'unavailable'}."
                    )
                ),
                failure_reason=(
                    "approval_expired" if final_state == "expired" else None
                ),
            )

        task_id = payload.get("task_id")
        request_id = payload.get("request_id")
        expected_version = payload.get("expected_version")
        changes = payload.get("changes")
        if (
            payload.get("action") != "update"
            or not isinstance(task_id, str)
            or not isinstance(request_id, str)
            or not isinstance(expected_version, int)
            or isinstance(expected_version, bool)
            or not isinstance(changes, dict)
            or not changes
            or payload.get("session_id") != session_id
            or payload.get("requester_id") != requester_id
        ):
            return _task_approval_response(
                row,
                state=current_status,
                status="error",
                message="The stored task approval snapshot is invalid.",
                failure_reason="invalid_task_approval_snapshot",
            )
        try:
            UUID(task_id)
            UUID(request_id)
        except ValueError:
            return _task_approval_response(
                row,
                state=current_status,
                status="error",
                message="The stored task approval identifiers are invalid.",
                failure_reason="invalid_task_approval_snapshot",
            )

        if current_status == "processing" and not _is_stale_processing(row):
            return _task_approval_response(
                row,
                state="processing",
                status="processing",
                message="This approval is already being processed.",
            )

        if current_status == "processing":
            token = row.get("execution_token")
            expired = (
                expire_task_approval(approval_id, execution_token=token)
                if token is not None
                else None
            )
            if expired is not None:
                return _task_approval_response(
                    expired,
                    state="expired",
                    status="error",
                    message="This task approval has expired.",
                    failure_reason="approval_expired",
                )

        try:
            task_snapshot = get_task_with_version(task_id)
        except Exception as exc:
            logger.exception("Could not verify task approval snapshot.")
            return _task_approval_response(
                row,
                state=current_status,
                status="error",
                message="Task state could not be verified; approval was not executed.",
                failure_reason=f"task_read_failed:{type(exc).__name__}",
            )
        if not isinstance(task_snapshot, dict) or task_snapshot.get("error"):
            return _task_approval_response(
                row,
                state=current_status,
                status="error",
                message="The task no longer exists; approval was not executed.",
                failure_reason="task_not_found",
            )
        if task_snapshot.get("version") != expected_version:
            token = row.get("execution_token")
            if current_status == "pending":
                claimed_for_failure = claim_task_approval(approval_id)
                token = (
                    claimed_for_failure.get("execution_token")
                    if claimed_for_failure
                    else None
                )
            if token is not None:
                failed = fail_task_approval(
                    approval_id,
                    execution_token=token,
                    approver_id=approver_id,
                    failure_reason="Task version changed while approval was pending.",
                )
                latest = failed or get_hitl_approval(approval_id) or row
            else:
                latest = get_hitl_approval(approval_id) or row
            if latest.get("status") == "approved":
                operation = get_task_operation_by_approval(approval_id)
                completed = (
                    _task_operation_from_db(
                        latest,
                        operation,
                        idempotent_replay=True,
                    )
                    if operation
                    else None
                )
                if completed is not None:
                    return _task_approval_response(
                        latest,
                        state="approved",
                        approved=True,
                        task_operation=completed,
                        message="Task change approved and applied.",
                    )
            return _task_approval_response(
                latest,
                state=latest.get("status"),
                status="error",
                message="The task changed after approval was requested; refresh and retry.",
                failure_reason="version_conflict",
            )

        try:
            claimed = claim_task_approval(
                approval_id,
                allow_stale_recovery=current_status == "processing",
            )
        except Exception as exc:
            logger.exception("Could not claim task approval.")
            return _task_approval_response(
                row,
                status="processing",
                message=(
                    "Approval claim outcome is uncertain; automatic replay "
                    "was withheld."
                ),
                failure_reason=f"claim_outcome_uncertain:{type(exc).__name__}",
            )
        if claimed is None:
            latest = get_hitl_approval(approval_id) or row
            if latest.get("status") == "pending":
                expired = expire_task_approval(approval_id)
                if expired is not None:
                    return _task_approval_response(
                        expired,
                        state="expired",
                        status="error",
                        message="This task approval has expired.",
                        failure_reason="approval_expired",
                    )
            if latest.get("status") == "approved":
                operation = get_task_operation_by_approval(approval_id)
                completed = (
                    _task_operation_from_db(
                        latest,
                        operation,
                        idempotent_replay=True,
                    )
                    if operation
                    else None
                )
                if completed is not None:
                    return _task_approval_response(
                        latest,
                        state="approved",
                        approved=True,
                        task_operation=completed,
                        message="Task change approved and applied.",
                    )
            return _task_approval_response(
                latest,
                state=latest.get("status"),
                status="processing",
                message="This approval is being processed or requires a recovery check.",
            )

        execution_token = claimed.get("execution_token")
        try:
            result = update_task(
                task_id=task_id,
                changes=changes,
                expected_version=expected_version,
                request_id=request_id,
                actor_id=requester_id,
                session_id=session_id,
                approval_id=str(approval_id),
                execution_token=execution_token,
                approver_id=approver_id,
            )
        except TaskOperationError as exc:
            if exc.code == "approval_fenced":
                expired = expire_task_approval(
                    approval_id,
                    execution_token=execution_token,
                )
                if expired is not None:
                    return _task_approval_response(
                        expired,
                        state="expired",
                        status="error",
                        approved=True,
                        message="This task approval has expired.",
                        failure_reason="approval_expired",
                    )
            try:
                failed = fail_task_approval(
                    approval_id,
                    execution_token=execution_token,
                    approver_id=approver_id,
                    failure_reason=str(exc),
                )
                latest = failed or get_hitl_approval(approval_id) or claimed
            except Exception:
                logger.exception(
                    "Could not persist the task approval failure state."
                )
                failed = None
                latest = None
                operation = None
                try:
                    latest = get_hitl_approval(approval_id)
                    operation = get_task_operation_by_approval(approval_id)
                except Exception:
                    logger.exception(
                        "Could not inspect task approval after failure."
                    )
                if latest and latest.get("status") == "approved" and operation:
                    completed = _task_operation_from_db(
                        latest,
                        operation,
                        idempotent_replay=True,
                    )
                    if completed is not None:
                        return _task_approval_response(
                            latest,
                            state="approved",
                            approved=True,
                            task_operation=completed,
                            message="Task change approved and applied.",
                        )
                if latest and latest.get("status") in {
                    "rejected",
                    "expired",
                    "failed",
                }:
                    final_state = latest["status"]
                    return _task_approval_response(
                        latest,
                        state=final_state,
                        status="completed" if final_state == "rejected" else "error",
                        approved=False if final_state == "rejected" else None,
                        message=f"Task approval is {final_state}.",
                        failure_reason=latest.get("failure_reason"),
                    )
                try:
                    mark_task_approval_recovery_required(
                        approval_id,
                        execution_token=execution_token,
                        failure_reason=(
                            "Could not persist a definitive task approval "
                            "failure state."
                        ),
                    )
                except Exception:
                    logger.exception(
                        "Could not mark task approval %s for recovery.",
                        approval_id,
                    )
                latest = latest or claimed
                return _task_approval_response(
                    latest,
                    state="processing",
                    status="processing",
                    approved=True,
                    message=(
                        "Execution outcome is uncertain; automatic replay "
                        "was withheld."
                    ),
                    failure_reason="recovery_required",
                )
            if failed is None:
                try:
                    operation = get_task_operation_by_approval(approval_id)
                except Exception:
                    logger.exception(
                        "Could not inspect task operation after a failed claim."
                    )
                    operation = None
                if latest.get("status") == "approved" and operation:
                    completed = _task_operation_from_db(
                        latest,
                        operation,
                        idempotent_replay=True,
                    )
                    if completed is not None:
                        return _task_approval_response(
                            latest,
                            state="approved",
                            approved=True,
                            task_operation=completed,
                            message="Task change approved and applied.",
                        )
                if latest.get("status") == "processing":
                    try:
                        mark_task_approval_recovery_required(
                            approval_id,
                            execution_token=execution_token,
                            failure_reason=(
                                "Task operation failed after its execution "
                                "token was no longer current."
                            ),
                        )
                    except Exception:
                        logger.exception(
                            "Could not mark task approval %s for recovery.",
                            approval_id,
                        )
                    try:
                        latest = get_hitl_approval(approval_id) or latest
                    except Exception:
                        logger.exception(
                            "Could not read the task approval recovery state."
                        )
                    return _task_approval_response(
                        latest,
                        state="processing",
                        status="processing",
                        approved=True,
                        message=(
                            "Execution outcome is uncertain; automatic "
                            "replay was withheld."
                        ),
                        failure_reason="recovery_required",
                    )
                if latest.get("status") in {"rejected", "expired", "failed"}:
                    final_state = latest["status"]
                    return _task_approval_response(
                        latest,
                        state=final_state,
                        status="completed" if final_state == "rejected" else "error",
                        approved=False if final_state == "rejected" else None,
                        message=f"Task approval is {final_state}.",
                        failure_reason=latest.get("failure_reason"),
                    )
                return _task_approval_response(
                    latest,
                    state=latest.get("status"),
                    status="error",
                    approved=True,
                    message=(
                        "Task approval changed while processing; its final "
                        "state could not be confirmed."
                    ),
                    failure_reason="approval_state_changed",
                )
            failure_result = {
                "type": "task_operation",
                "status": "failed",
                "action": "update",
                "request_id": request_id,
                "operation_id": None,
                "task": None,
                "version": None,
                "changes": payload.get("diff", {}),
                "error_code": exc.code,
                "message": str(exc),
            }
            return _task_approval_response(
                latest,
                state=latest.get("status"),
                status="error",
                approved=True,
                message=str(exc),
                task_operation=failure_result,
                failure_reason=exc.code,
            )
        except Exception as exc:
            logger.exception("Approved task operation failed unexpectedly.")
            try:
                latest = get_hitl_approval(approval_id)
                operation = get_task_operation_by_approval(approval_id)
            except Exception:
                latest = None
                operation = None
            if latest and latest.get("status") == "approved" and operation:
                completed = _task_operation_from_db(
                    latest,
                    operation,
                    idempotent_replay=True,
                )
                if completed is not None:
                    return _task_approval_response(
                        latest,
                        state="approved",
                        approved=True,
                        task_operation=completed,
                        message="Task change approved and applied.",
                    )
            try:
                mark_task_approval_recovery_required(
                    approval_id,
                    execution_token=execution_token,
                    failure_reason=f"Execution outcome requires recovery: {type(exc).__name__}.",
                )
            except Exception:
                logger.exception(
                    "Could not mark task approval %s for recovery.",
                    approval_id,
                )
            try:
                latest = get_hitl_approval(approval_id) or claimed
            except Exception:
                logger.exception(
                    "Could not read task approval after unexpected failure."
                )
                latest = claimed
            return _task_approval_response(
                latest,
                state="processing",
                status="processing",
                approved=True,
                message="Execution outcome is uncertain; automatic replay was withheld.",
                failure_reason="recovery_required",
            )

        try:
            latest = get_hitl_approval(approval_id)
            operation = get_task_operation_by_approval(approval_id)
        except Exception:
            logger.exception(
                "Could not verify the committed task approval response."
            )
            latest = None
            operation = None
        task_operation = (
            _task_operation_from_db(latest, operation)
            if latest and operation
            else None
        )
        if (
            latest is None
            and operation is None
            and isinstance(result, dict)
        ):
            task_operation = {
                "type": "task_operation",
                "status": "completed",
                "action": "update",
                "request_id": request_id,
                "operation_id": result.get("operation_id"),
                "task": result.get("task"),
                "version": result.get("version"),
                "changes": payload.get("diff", {}),
            }
            valid, _ = validate_task_operation_result(task_operation)
            if not valid:
                task_operation = None
        if latest is None and task_operation is not None:
            latest = dict(claimed)
            latest["status"] = "approved"
            latest["decided_by"] = approver_id
        if (
            latest is None
            or latest.get("status") != "approved"
            or task_operation is None
        ):
            try:
                mark_task_approval_recovery_required(
                    approval_id,
                    execution_token=execution_token,
                    failure_reason="Post-commit verification did not find an approved result.",
                )
            except Exception:
                logger.exception(
                    "Could not mark task approval %s for recovery.",
                    approval_id,
                )
            try:
                latest = get_hitl_approval(approval_id) or claimed
            except Exception:
                latest = claimed
            return _task_approval_response(
                latest,
                state="processing",
                status="processing",
                approved=True,
                message="Approval result requires a recovery check.",
                failure_reason="recovery_required",
            )
        return _task_approval_response(
            latest,
            state="approved",
            approved=True,
            task_operation=task_operation,
            message="Task change approved and applied.",
        )

@router.post(
    "/chat",
    response_model=ChatResponse,
    response_model_exclude_unset=True,
)
def chat(request: ChatRequest):
    if not session_exists(request.session_id):
        create_session(request.session_id)

    save_message(
        request.session_id,
        "user",
        request.message,
    )

    thread_id = str(request.session_id)

    requester = task_requester_context()
    agent_options: dict[str, Any] = {}
    if request.request_id is not None:
        agent_options["request_id"] = str(request.request_id)
        if requester is not None:
            agent_options["actor_context"] = requester
    result = run_agent(
        user_request=request.message,
        thread_id=thread_id,
        **agent_options,
    )

    if "__interrupt__" in result:
        interrupt_info = result["__interrupt__"][0]
        approval_data = interrupt_info.value

        # Persist the HITL approval into PostgreSQL.  The interrupt
        # payload becomes the durable `payload` column; the row's
        # status starts as `pending`.  No in-process dict is touched.
        row = create_hitl_approval(
            session_id=request.session_id,
            payload=approval_data,
            draft_id=approval_data.get("draft_id") or None,
        )

        return {
            "session_id": request.session_id,
            "status": "approval_required",
            "response": approval_data.get("message"),
            "approval": _approval_info(
                row,
                approval_data,
            ),
        }

    normalized_result = result.get("result") if isinstance(result, dict) else None
    if (
        isinstance(normalized_result, dict)
        and normalized_result.get("type") == "approval_required"
        and isinstance(normalized_result.get("approval"), dict)
    ):
        approval_payload = normalized_result["approval"]
        valid_payload, _ = validate_task_approval_payload(approval_payload)
        if (
            not valid_payload
            or requester is None
            or approval_payload.get("session_id") != thread_id
            or approval_payload.get("requester_id") != requester.get("actor_id")
        ):
            message = "Task approval request did not match the trusted request context."
            save_message(request.session_id, "assistant", message)
            operation_result = {
                "type": "task_operation",
                "status": "failed",
                "action": "update",
                "request_id": request.request_id and str(request.request_id),
                "operation_id": None,
                "task": None,
                "version": None,
                "changes": {},
                "error_code": "invalid_approval_snapshot",
                "message": message,
            }
            return {
                "session_id": request.session_id,
                "status": "failed",
                "task_operation": operation_result,
                "response": message,
                "failure_reason": "invalid_approval_snapshot",
            }
        try:
            row = create_task_hitl_approval(
                session_id=request.session_id,
                request_id=approval_payload.get("request_id"),
                requester_id=approval_payload.get("requester_id"),
                payload=approval_payload,
            )
        except (TaskPersistenceError, ValueError) as exc:
            logger.warning("Could not persist task approval request: %s", exc)
            message = "Task approval request could not be persisted."
            operation_result = {
                "type": "task_operation",
                "status": "failed",
                "action": approval_payload.get("action", "update"),
                "request_id": approval_payload.get("request_id"),
                "operation_id": None,
                "task": None,
                "version": None,
                "changes": {},
                "error_code": getattr(exc, "code", "approval_persistence_failed"),
                "message": message,
            }
            save_message(request.session_id, "assistant", message)
            return {
                "session_id": request.session_id,
                "status": "failed",
                "task_operation": operation_result,
                "response": message,
                "failure_reason": operation_result["error_code"],
            }
        message = _clean_text(approval_payload.get("message")) or (
            "Task changes require approval."
        )
        save_message(request.session_id, "assistant", message)
        return {
            "session_id": request.session_id,
            "status": "approval_required",
            "response": message,
            "approval": _approval_info(row, approval_payload),
        }

    if (
        isinstance(normalized_result, dict)
        and normalized_result.get("type") == "task_operation"
    ):
        valid, reason = validate_task_operation_result(normalized_result)
        if not valid:
            logger.error("Coordinator returned invalid task result: %s", reason)
            message = "Task operation returned an invalid result."
            save_message(request.session_id, "assistant", message)
            return {
                "session_id": request.session_id,
                "status": "failed",
                "task_operation": None,
                "response": message,
                "failure_reason": "invalid_task_operation_result",
            }
        task_status = normalized_result["status"]
        message = normalized_result.get("message")
        if not isinstance(message, str) or not message.strip():
            message = (
                "Task operation completed."
                if task_status == "completed"
                else "Task operation failed."
            )
        save_message(request.session_id, "assistant", message)
        return {
            "session_id": request.session_id,
            "status": "completed" if task_status == "completed" else "failed",
            "task_operation": normalized_result,
            "response": message,
            "failure_reason": (
                normalized_result.get("error_code")
                if task_status == "failed"
                else None
            ),
        }

    response = result.get("result", "")

    # Defensive: run_agent / _end_node may return a non-str result
    # (e.g. AgentResult dict when the graph ends with a delegate agent, not
    # respond).  Force to str before save_message; psycopg text column rejects dict.
    if isinstance(response, dict):
        try:
            response = json.dumps(response, ensure_ascii=False, default=str)
        except Exception:
            response = str(response)

    status = "completed"
    failure_reason: str | None = None
    if isinstance(result, dict) and result.get("email_status"):
        outcome = _email_outcome(result, approved=False)
        if outcome["status"] != "sent":
            status = "failed"
            failure_reason = _clean_text(outcome.get("reason"))
    elif isinstance(result, dict) and result.get("status") == "failed":
        status = "failed"
        failure_reason = _extract_failure_reason(result)

    if not response or not isinstance(response, str):
        response = "任务已完成。" if status == "completed" else "任务未完成，请稍后重试。"

    save_message(
        request.session_id,
        "assistant",
        response,
    )

    payload: dict = {
        "session_id": request.session_id,
        "status": status,
        "response": response,
    }
    if status == "completed" and isinstance(result, dict) and result.get("email_status"):
        payload["email_outcome"] = _email_outcome(result, approved=False)
    if status == "failed":
        payload["failure_reason"] = failure_reason or "Execution failed."
        if isinstance(result, dict) and result.get("email_status"):
            payload["email_outcome"] = _email_outcome(result, approved=False)

    return payload


@router.get(
    "/approval",
    response_model=ApprovalRecoveryResponse,
)
def recover_current_approval(session_id: UUID):
    session_id_text = str(session_id)
    if not session_exists(session_id_text):
        raise HTTPException(status_code=404, detail="Session was not found.")

    try:
        row = get_active_approval_for_session(session_id_text)
    except Exception as exc:
        logger.exception("Could not retrieve active approval for session.")
        raise HTTPException(
            status_code=503,
            detail="Approval state is temporarily unavailable.",
        ) from exc

    if row is None:
        return {"session_id": session_id_text, "approval": None}

    payload = row.get("payload")
    if not isinstance(payload, dict) or payload.get("type") != "task_operation":
        return {"session_id": session_id_text, "approval": None}

    requester = task_requester_context()
    approver = task_approver_context()
    requester_id = row.get("requested_by")
    requester_can_read = (
        isinstance(requester, dict)
        and requester.get("actor_id") == requester_id
    )
    approver_can_read = (
        isinstance(approver, dict)
        and isinstance(approver.get("actor_id"), str)
        and approver.get("actor_id") != requester_id
        and isinstance(approver.get("roles"), list)
        and "platform_admin" in approver["roles"]
    )
    if not requester_can_read and not approver_can_read:
        raise HTTPException(
            status_code=403,
            detail="Task approval access is unavailable for this actor.",
        )

    if row.get("status") == "pending":
        try:
            expired = expire_task_approval(row["approval_id"])
        except Exception as exc:
            logger.exception("Could not check task approval expiry.")
            raise HTTPException(
                status_code=503,
                detail="Approval state is temporarily unavailable.",
            ) from exc
        if expired is not None:
            row = expired
        else:
            try:
                row = get_hitl_approval(row["approval_id"]) or row
            except Exception as exc:
                logger.exception("Could not refresh task approval state.")
                raise HTTPException(
                    status_code=503,
                    detail="Approval state is temporarily unavailable.",
                ) from exc

    return {
        "session_id": session_id_text,
        "approval": _approval_info(row, payload, state=row.get("status")),
    }


@router.post(
    "/approval",
    response_model=ApprovalResponse,
    response_model_exclude_unset=True,
)
def approval(request: ApprovalRequest):
    if request.approval_id is not None:
        selected = get_hitl_approval(request.approval_id)
        if selected is None:
            return {
                "session_id": request.session_id or "",
                "status": "error",
                "approved": None,
                "approval": None,
                "message": "Approval was not found.",
                "failure_reason": "approval_not_found",
            }
        payload = selected.get("payload")
        if isinstance(payload, dict) and payload.get("type") == "task_operation":
            return _handle_task_approval(request, selected)
        if (
            request.session_id
            and str(selected.get("session_id")) != request.session_id
        ):
            return {
                "session_id": request.session_id,
                "status": "error",
                "approved": None,
                "approval": None,
                "message": "Approval does not belong to the supplied session.",
                "failure_reason": "approval_session_mismatch",
            }
        request_session_id = str(selected.get("session_id"))
        requested_approval_id = str(request.approval_id)
    else:
        request_session_id = request.session_id or ""
        requested_approval_id = None

    thread_id = request_session_id

    # ---- 1. Find the session's single active (pending|processing) row.
    # None means either: the session never interrupted (no approval),
    # or the approval already reached a terminal state.  Both collapse
    # to the document-level contract: "没有等待审批的请求。".
    active = get_active_approval_for_session(thread_id)
    if (
        requested_approval_id is not None
        and (
            active is None
            or str(active.get("approval_id")) != requested_approval_id
        )
    ):
        active = None
    if active is None:
        return {
            "session_id": request_session_id,
            "status": "error",
            "approved": None,
            "approval": None,
            "email_outcome": None,
            "message": "没有等待审批的请求。",
            "failure_reason": "no_active_approval",
        }

    aid = active["approval_id"]
    cur_status = active["status"]

    # ---- 2. Claim (CAS pending -> processing).  If another worker
    # already claimed (row changed to processing w/ a different token)
    # or is currently in a transition we cannot proceed, we surface
    # a non-fatal "processing" response and DO NOT re-resume.
    if cur_status == "pending":
        claimed = claim_hitl_approval(aid)
        if claimed is None:
            # Lost the CAS race (or the row was externally expired).
            return {
                "session_id": request_session_id,
                "status": "processing",
                "approved": None,
                "response": "该审批正在处理中。",
                "approval": _approval_info(active, state="processing"),
                "email_outcome": None,
            }
        execution_token = claimed["execution_token"]
        active["status"] = "processing"
    else:
        # The row is in `processing`.  Two sub-cases:

        #  (a) FRESH — claimed_at within the stale threshold.  A peer
        #      worker may still be mid-execution; we must NOT touch it.
        #      Return the "processing" guard and do not re-resume.

        #  (b) STALE — claimed_at older than the threshold AND the
        #      execution_token is still the one stored on the row (no
        #      concurrent re-claim happened since).  We may attempt a
        #      guarded recovery:

        #      - If the draft is ALREADY 'sent', the original send
        #        almost certainly completed off-path before the worker
        #        died.  Recover to 'sent' via the deterministic
        #        recover_stale_processing_approvals sweep (token + stale
        #        CAS).  Never re-send, never reset to a sendable state.

        #      - Otherwise (draft still 'approved' / 'draft' / missing),
        #        the crash happened in the approve→send window (Case B).
        #        Reset the row to 'pending' with a FRESH execution_token
        #        so the next /approval can re-claim through the normal
        #        path.  The reset is safe because:
        #          * it only fires when claimed_at is stale (a fresh
        #            execution is never reset);
        #          * a concurrent re-claim that happened after our read
        #            would change the token or the status, so the
        #            single-row CAS no-ops;
        #          * the email send gate (_approve_and_send) blocks a
        #            second send when the draft is not in 'draft'
        #            state, so even a late original worker cannot double-
        #            send.
        #
        #      If neither guard clears the row, fall back to the
        #      "processing" guard (non-fatal, user just retries).
        if _is_stale_processing(active):
            draft_st = _draft_status_for_recovery(active.get("draft_id"))
            if draft_st == "sent":
                diagnostics = recover_stale_processing_approvals(
                    STALE_PROCESSING_THRESHOLD_MINUTES
                )
                _applied = False
                for item in diagnostics:
                    if str(item.get("approval_id")) == str(aid):
                        _applied = bool(item.get("recovered"))
                        break
                if _applied:
                    return {
                        "session_id": request_session_id,
                        "status": "completed",
                        "approved": None,
                        "response": "邮件已发送，状态已恢复。",
                        "approval": _approval_info(active, state="sent"),
                        "email_outcome": {
                            "status": "sent",
                            "reason": None,
                            "source": "structured",
                        },
                    }
                # Draft is sent but the deterministic reset did not apply
                # (token already changed / concurrent transition) → the
                # row is no longer ours to decide.  Fall through to guard.
                return {
                    "session_id": request_session_id,
                    "status": "processing",
                    "approved": None,
                    "response": "该审批正在处理中。",
                    "approval": _approval_info(active, state="processing"),
                    "email_outcome": None,
                }
            # draft is NOT confirmed sent → recover Case B via reset.
            reset = recover_stale_processing_approval(
                aid, STALE_PROCESSING_THRESHOLD_MINUTES
            )
            if reset is not None:
                # The row is now `pending` with a fresh token.  We do NOT
                # claim + resume in this same request: a re-send here
                # would race the window in which the original worker is
                # actually dead but only *appears* to be so.  Returning
                # here means the user retries /approval, which re-claims
                # the (now pending) row through the fully-tested normal
                # path.  The processing guard below is therefore NOT
                # returned — the row has left `processing`.
                return {
                    "session_id": request_session_id,
                    "status": "completed",
                    "approved": None,
                    "response": "审批已重置为待处理，请重新提交审批。",
                    "approval": _approval_info(active, state="pending"),
                }
            # Reset CAS no-op (concurrent transition / not actually
            # stale) → row is being handled elsewhere.
        # We came in while a peer worker still holds the row in
        # `processing`.  Do not re-claim under concurrent processing —
        # that would double-execute the email send.
        return {
            "session_id": request_session_id,
            "status": "processing",
            "approved": None,
            "response": "该审批正在处理中。",
            "approval": _approval_info(active, state="processing"),
            "email_outcome": None,
        }

    # ---- 3. Resume the langgraph flow.  Guard the exception-to-failed
    # transition so the row never silently stalls in `processing`.
    try:
        result = resume_agent(
            approval=request.approved,
            thread_id=thread_id,
        )
    except Exception as exc:
        internal_failure_reason = (
            f"resume_agent raised: {type(exc).__name__}: {exc}"
        )
        logger.exception(
            "resume_agent failed for approval_id=%s", aid
        )
        try:
            transition_hitl_approval(
                aid,
                "processing",
                "failed",
                execution_token=execution_token,
                failure_reason=internal_failure_reason,
            )
        except Exception as db_err:
            logger.exception(
                "Failed to transition approval %s to failed: %s",
                aid,
                db_err,
            )
        public_message = "Resume failed. The approval has been marked failed."
        return {
            "session_id": request_session_id,
            "status": "error",
            "approved": request.approved,
            "approval": _approval_info(active, state="failed"),
            "email_outcome": None,
            "response": public_message,
            "message": public_message,
            "failure_reason": "resume_failed",
        }

    # ---- 4. Defensive: an unexpected second interrupt after resume
    # indicates the graph state is not pre-final.  Mark failed (the
    # original pending state is preserved; a new re-approval cycle
    # requires an upstream /chat) and do NOT claim again.
    if isinstance(result, dict) and "__interrupt__" in result:
        try:
            transition_hitl_approval(
                aid,
                "processing",
                "failed",
                execution_token=execution_token,
                failure_reason="Unexpected second interrupt after resume.",
            )
        except Exception as db_err:
            logger.exception(
                "Failed to transition approval %s to failed: %s",
                aid,
                db_err,
            )
        return {
            "session_id": request_session_id,
            "status": "error",
            "approved": request.approved,
            "approval": _approval_info(active, state="failed"),
            "email_outcome": _email_outcome({}, request.approved),
            "message": "Unexpected interrupt after resume; please retry.",
            "failure_reason": "unexpected_interrupt_after_resume",
        }

    # ---- 5. Map the resume output to a hitl state.  Option A: use the
    # structured email_status/email_reason (set by _end_node from the
    # email AgentResult) when available; fall back to the existing
    # text-marker / approved-flag logic for legacy checkpoints.
    outcome_status, outcome_reason = _resolve_email_outcome(
        result,
        request.approved,
    )
    try:
        transition_hitl_approval(
            aid,
            "processing",
            outcome_status,
            execution_token=execution_token,
            failure_reason=outcome_reason if outcome_status == "failed" else None,
        )
    except Exception as db_err:
        # This branch means either an illegal transition edge (already
        # read as ValueError upstream) OR a DB write fault.  Do NOT
        # 500 the API — report the user-facing default.  The DB row
        # remains in `processing` (the only case is an edge the
        # allowed-list did not accept, which should not cood occur;
        # we log loudly so operators can remediate).
        logger.exception(
            "Failed to transition approval %s to %s: %s",
            aid,
            outcome_status,
            db_err,
        )

    response = result.get("result", "") if isinstance(result, dict) else result

    # Defensive: response may be a dict (AgentResult); psycopg text
    # column rejects it.  Reuse the same shape guard as /chat.
    if isinstance(response, dict):
        try:
            response = json.dumps(response, ensure_ascii=False, default=str)
        except Exception:
            response = str(response)

    if not response:
        if outcome_status == "sent":
            response = "邮件发送已完成。"
        elif outcome_status == "rejected":
            response = "邮件发送已取消。"
        else:
            response = outcome_reason or "邮件发送未完成，请稍后重试。"

    save_message(
        request_session_id,
        "assistant",
        response,
    )

    email_outcome = _email_outcome(
        result if isinstance(result, dict) else {},
        request.approved,
    )
    if outcome_status == "sent":
        email_outcome = {"status": "sent", "reason": None, "source": "structured"}
    elif outcome_status == "rejected":
        email_outcome = {
            "status": "rejected",
            "reason": _clean_text(outcome_reason),
            "source": email_outcome.get("source", "structured"),
        }
    elif outcome_status == "failed":
        email_outcome = {
            "status": "failed",
            "reason": _clean_text(outcome_reason),
            "source": email_outcome.get("source", "structured"),
        }

    return {
        "session_id": request_session_id,
        "status": "completed",
        "approved": request.approved,
        "approval": _approval_info(active, state=outcome_status),
        "email_outcome": email_outcome,
        "response": response,
        "message": None,
        "failure_reason": (
            _clean_text(outcome_reason) if outcome_status == "failed" else None
        ),
    }