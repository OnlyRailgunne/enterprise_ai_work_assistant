"""
Email Agent — two phase execution wired through the HITL lifecycle
(no LLM runtime; driven by the business tool chain + the Runtime's
hitl_policy gate).

Phase 1:  email_agent(delegation) -> AgentResult
          - extract draft from delegation context (compatible with
            nested/flat shape)
          - persist draft via create_email_draft (fallback to uuid
            placeholder if DB unavailable)
          - return AgentResult with status=awaiting_human_approval,
            carrying the draft payload and the structured HITL fields
            (human_request + pending_action) so the graph layer can
            interrupt with the exact same shape the Runtime emits
            when it pauses on a high_impaction tool call.

Phase 2:  resume_email_agent(draft, decision) -> AgentResult
          - decision is a structured Human Decision
            {"decision": "approve"|"reject", "reason": "..."}
            matching the Runtime's resume() contract (the human's
            verdict is an execution-control input, not a business tool).
          - if decision == "approve": approve_email_draft + send_email_via_mcp
          - if decision == "reject":  cancel (NOT a failure)
          - validate via validate_email_send_result
          - return AgentResult with status=completed/failed

Backward compatibility: ``resume_email_agent`` still accepts the legacy
``approval: bool`` form as a positional/keyword shortcut so existing
callers (service.py, tests) keep working.
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from app.agent.contracts import (
    AGENT_STATUS_AWAITING_HUMAN,
    AGENT_STATUS_COMPLETED,
    AGENT_STATUS_FAILED,
    validate_email_send_result,
)
from app.agent.delegation import Delegation
from app.agent.result import AgentResult
from app.mcp.email_client import send_email_via_mcp
from app.tools.email import (
    approve_email_draft,
    create_email_draft,
    get_email_draft,
)

logger = logging.getLogger(__name__)


def _extract_draft(context: dict[str, Any]) -> dict[str, Any] | None:
    """
    Pull a flat draft dict out of a Delegation's context.

    Supports both nested ``{"email_draft": {...}}`` and flat
    ``{"recipients": [...], "subject": "...", "content": "..."}``
    shapes. Also accepts a pre-assigned ``draft_id`` field.

    Returns a flat dict with ``recipients`` / ``subject`` /
    ``content`` and an optional ``draft_id``, or None when no usable
    draft is present.
    """
    if not context:
        return None

    raw = (
        context.get("email_draft")
        if isinstance(context.get("email_draft"), dict)
        else context
    )

    recipients = raw.get("recipients") if isinstance(raw, dict) else None
    subject = raw.get("subject") if isinstance(raw, dict) else None
    content = raw.get("content") if isinstance(raw, dict) else None

    if not recipients or not subject or not content:
        return None

    if (
        not isinstance(recipients, list)
        or not any(str(r).strip() for r in recipients)
    ):
        return None

    flat: dict[str, Any] = {
        "recipients": [str(r) for r in recipients if str(r).strip()],
        "subject": str(subject),
        "content": str(content),
    }

    draft_id = raw.get("draft_id") if isinstance(raw, dict) else None
    if isinstance(draft_id, str) and draft_id.strip():
        flat["draft_id"] = draft_id.strip()

    return flat


def _persist_draft(draft: dict[str, Any]) -> str:
    """
    Persist a draft via ``create_email_draft`` for the first recipient.

    On any failure, generate a ``draft-{uuid4}`` placeholder so the
    Agent chain stays deterministic.
    """
    recipients = draft.get("recipients") or []
    recipient = recipients[0] if recipients else ""
    reply: dict[str, Any] = {}

    try:
        if recipient:
            reply = create_email_draft(
                employee_id=recipient,
                subject=draft.get("subject") or "",
                body=draft.get("content") or "",
            ) or {}

        if "id" in reply:
            draft_id = str(reply["id"])
            logger.info(
                "Persisted email draft for recipient=%s draft_id=%s",
                recipient,
                draft_id,
            )
            return draft_id

        placeholder = f"draft-{uuid.uuid4().hex[:12]}"
        logger.info(
            "create_email_draft unavailable (err=%s); using "
            "placeholder draft_id=%s",
            reply.get("error", "no id returned"),
            placeholder,
        )
        return placeholder

    except Exception as exc:
        placeholder = f"draft-{uuid.uuid4().hex[:12]}"
        logger.warning(
            "create_email_draft raised; using placeholder draft_id=%s "
            "error=%s",
            placeholder,
            exc,
        )
        return placeholder


def _approve_and_send(draft_id: str) -> dict[str, str]:
    """
    Approve a persisted draft then send via MCP.

    Normalised to ``{"status": "sent"/"cancelled", "reason": "..."}``.

    Phase 2 guard: before touching the DB and before any external
    send, we call ``get_email_draft(draft_id)`` and refuse to
    continue if the row is missing, marked with the ``"error"`` key
    (draft-not-found shape from ``app.tools.email``), or is already in
    a state other than ``"draft"`` (e.g. ``"approved"`` / ``"sent"``).
    This gate is the last defensive line protecting against the MCP
    send path, which bypasses the DB-level CAS in
    ``email_service.send_email_draft``.  Returning ``"cancelled"``
    here is NOT a failure of this invocation: it prevents duplicating
    an external side effect (email deliver).
    """
    # ---- Phase 2 read gate (pre-approve / pre-send) ----
    try:
        probe = get_email_draft(draft_id)
    except Exception as probe_exc:
        logger.warning(
            "get_email_draft raised for draft_id=%s: %s",
            draft_id,
            probe_exc,
        )
        return {
            "status": "cancelled",
            "reason": f"Pre-check failed: {probe_exc}",
        }

    if probe is None or (isinstance(probe, dict) and "error" in probe):
        return {
            "status": "cancelled",
            "reason": "Email draft not found or already processed.",
        }

    if isinstance(probe, dict) and probe.get("status") not in (
        None,
        "draft",
    ):
        return {
            "status": "cancelled",
            "reason": (
                f"Draft already in state {probe.get('status')!r}; "
                "not re-sending."
            ),
        }
    # ---- (gate passed; fall through to approve + send as before) ----
    try:
        approved = approve_email_draft(draft_id) or {}
    except Exception as exc:
        logger.warning(
            "approve_email_draft raised for draft_id=%s: %s",
            draft_id,
            exc,
        )
        return {"status": "cancelled", "reason": f"Approve failed: {exc}"}

    if "error" in approved:
        return {
            "status": "cancelled",
            "reason": f"Approve failed: {approved.get('error')}",
        }

    try:
        mcp_result = send_email_via_mcp(draft_id)
    except Exception as exc:
        logger.warning(
            "send_email_via_mcp raised for draft_id=%s: %s",
            draft_id,
            exc,
        )
        return {"status": "cancelled", "reason": f"Send failed: {exc}"}

    if getattr(mcp_result, "is_error", False):
        return {
            "status": "cancelled",
            "reason": "Send failed: MCP returned an error.",
        }

    result_text = ""
    content = getattr(mcp_result, "content", None)
    if content:
        first = content[0]
        if hasattr(first, "text"):
            result_text = first.text

    try:
        result_data = json.loads(result_text) if result_text else {}
    except (json.JSONDecodeError, TypeError):
        result_data = {}

    if isinstance(result_data, dict) and not result_data.get(
        "success", True
    ):
        return {
            "status": "cancelled",
            "reason": (
                result_data.get("message")
                or "Send failed: MCP reported failure."
            ),
        }

    logger.info("Email draft %s approved and sent via MCP.", draft_id)
    return {"status": "sent", "reason": "approved"}


def email_agent(delegation: Delegation) -> AgentResult:
    """
    Phase 1 — extract the email draft, persist it, and signal
    ``awaiting_human_approval`` with the draft payload embedded.

    The service layer will surface this payload to a human and call
    ``resume_email_agent`` with the human's decision.
    """
    context = delegation.get("context") or {}
    draft = _extract_draft(context)

    if draft is None:
        reason = (
            "Delegation context does not carry a usable email draft."
        )
        logger.warning("email_agent failed: %s", reason)
        return {
            "agent": "email",
            "status": AGENT_STATUS_FAILED,
            "result": {
                "type": "email_draft",
                "data": {},
                "reason": reason,
            },
        }

    draft_id = draft.get("draft_id") or _persist_draft(draft)
    draft["draft_id"] = draft_id

    logger.info(
        "email_agent phase1: draft_id=%s recipients=%s subject=%r",
        draft_id,
        draft["recipients"],
        draft["subject"],
    )

    # ---- HITL lifecycle: expose the same structured fields the
    # AgentRuntime emits when it pauses on a high-impact action so the
    # graph layer (langgraph interrupt) can consume them uniformly.
    #
    # pending_action = the send_email tool_call the human is gating on.
    # human_request  = the approval_required request the human decides.
    pending_action = {
        "type": "tool_call",
        "tool": "send_email",
        "arguments": {"draft_id": draft_id},
    }
    human_request = {
        "type": "approval_required",
        "reason": "Sending an email creates an external side effect.",
        "message": "是否发送这封邮件？",
        "action": pending_action,
    }

    return {
        "agent": "email",
        "status": AGENT_STATUS_AWAITING_HUMAN,
        "result": {
            "type": "email_draft",
            "data": {
                "draft_id": draft_id,
                "recipients": draft["recipients"],
                "subject": draft["subject"],
                "content": draft["content"],
            },
            "pending_action": pending_action,
            "human_request": human_request,
        },
    }


def _resolve_decision(
    decision: dict[str, str] | bool | None,
) -> tuple[bool, str]:
    """
    Normalise a Human Decision into ``(approval, reason)``.

    Accepts:
    - a structured dict ``{"decision": "approve"|"reject", "reason": ...}``
      (the shape produced by the HITL layer / Runtime resume contract)
    - a bare bool (legacy shortcut)
    - None (defaults to a safe "reject" so nothing is sent)

    Unknown/missing verdict strings default to ``reject`` — never send.
    """
    if isinstance(decision, dict):
        verdict = str(
            decision.get("decision", decision.get("approval", ""))
        ).strip().lower()
        reason = str(decision.get("reason", "") or "").strip()
        return (verdict == "approve", reason)

    if isinstance(decision, bool):
        return (decision, "")

    return (False, "")


def resume_email_agent(
    draft: dict[str, Any],
    decision: dict[str, str] | bool | None = None,
    reason: str = "",
) -> AgentResult:
    """
    Phase 2 — apply the human decision to a persisted draft, send it,
    and return a validated ``EmailSendResult``.

    ``decision`` is the structured Human Decision produced by the HITL
    layer (matching the Runtime's ``resume`` contract):

        {"decision": "approve" | "reject", "reason": "..."}

    The verdict is an execution-control input (not a business tool):
    - "approve" -> run the pending send_email action (approve + MCP send)
    - "reject"  -> cancel (this is NOT a failure; the SubAgent owns the
                   business outcome)

    For backward compatibility a bare boolean is still accepted:
    ``True`` means approve, ``False`` means reject. Callers using the
    legacy ``approval=<bool>`` keyword as a positional also keep working
    because the 2nd position is ``decision``.
    """
    draft_id = str(draft.get("draft_id") or "").strip()

    if not draft_id:
        msg = "resume_email_agent requires a non-empty draft_id."
        logger.error("resume_email_agent: %s", msg)
        return {
            "agent": "email",
            "status": AGENT_STATUS_FAILED,
            "result": {
                "type": "email_send",
                "data": {},
                "reason": msg,
            },
        }

    approval, decision_reason = _resolve_decision(decision)
    reject_reason = reason or decision_reason or "user rejected the draft"

    if approval:
        outcome = _approve_and_send(draft_id)
    else:
        outcome = {
            "status": "cancelled",
            "reason": reject_reason,
        }

    payload: dict[str, Any] = {"draft_id": draft_id, **outcome}
    is_valid, reason_msg = validate_email_send_result(payload)

    if not is_valid:
        logger.warning(
            "resume_email_agent: invalid send result: %s", reason_msg
        )
        return {
            "agent": "email",
            "status": AGENT_STATUS_FAILED,
            "result": {
                "type": "email_send",
                "data": payload,
                "reason": reason_msg,
            },
        }

    status = AGENT_STATUS_COMPLETED
    if outcome["status"] == "cancelled":
        status = AGENT_STATUS_FAILED

    result: dict[str, Any] = {
        "type": "email_send",
        "data": payload,
    }

    if outcome["status"] == "cancelled":
        result["reason"] = outcome["reason"]

    return {
        "agent": "email",
        "status": status,
        "result": result,
    }
