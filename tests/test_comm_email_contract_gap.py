"""
Regression tests for the Communication → Email draft contract gap.

Before fix: _handle_agent_results() in coordinator.py wrapped the
communication AgentResult only as context["previous_result"] (a nested
dict), which _extract_draft() in email_agent.py cannot discover
(it looks for context["email_draft"] or flat context keys).

After fix: _handle_agent_results() also exposes the draft data as
context["email_draft"] when the previous_result type is "email_draft",
allowing _extract_draft() to find it.
"""
from __future__ import annotations

import uuid
from unittest.mock import patch

import pytest

# ============================================================================
# Direct reproduction: coordinator._handle_agent_results
# → _extract_draft
# ============================================================================


def test_handle_agent_results_email_context_incompatible_with_extract_draft():
    """
    Reproduce the contract mismatch by calling the REAL coordinator
    function with a realistic Communication AgentResult, then feeding
    the produced delegation context to the REAL _extract_draft.

    Plan: ["communication", "email"], current_step=0 (comm just
    finished at index 0).

    Expected (defect): _extract_draft returns None.
    Expected (fixed):  _extract_draft returns a valid draft dict.
    """
    from app.agent.coordinator import _handle_agent_results
    from app.agent.email_agent import _extract_draft

    # Realistic Communication AgentResult (per the contract in
    # communication_agent.py _build_agent_result).
    comm_result = {
        "agent": "communication",
        "status": "completed",
        "result": {
            "type": "email_draft",
            "data": {
                "recipients": ["E001"],
                "subject": "Friday Sync",
                "content": "Hi, please join the Friday integration call.",
            },
        },
    }

    # State as the Coordinator would see it when communication has
    # just finished and email is next.
    state = {
        "plan": ["communication", "email"],
        "current_step": 0,  # communication is at index 0, just finished
        "agent_results": {
            "communication": comm_result,
        },
        "goal": "Send email to E001 about the Friday integration call.",
        "context": {
            "constraints": [],
            "entities": {"employee_id": "E001"},
        },
    }

    # Call the REAL coordinator function.
    output = _handle_agent_results(state)

    assert output is not None, (
        "_handle_agent_results returned None for plan=['communication','email'] "
        "with current_step=0 — unexpected."
    )

    # Verify the plan advanced to delegate email.
    assert output.get("current_step") == 1, (
        f"Expected current_step=1 (email), got: {output.get('current_step')}"
    )
    next_action = output.get("next_action", {})
    delegation = next_action.get("delegation", {})
    assert delegation.get("agent") == "email", (
        f"Expected next agent='email', got: {delegation.get('agent')}"
    )

    # What ACTUALLY ends up in the email agent's delegation context:
    email_ctx = delegation.get("context", {})

    print("--- ACTUAL delegaton context passed to email agent ---")
    for k, v in email_ctx.items():
        if k == "previous_result":
            print(f"  {k}: {type(v).__name__} = {repr(v)[:200]}")
        else:
            print(f"  {k}: {repr(v)[:120]}")

    # Now feed this context to the REAL _extract_draft.
    extracted = _extract_draft(email_ctx)

    # This assertion verifies the FIX: _extract_draft should now find
    # the draft via context["email_draft"] (set by coordinator when
    # previous_result has type == "email_draft").
    assert extracted is not None, (
        "After fix, _extract_draft should find the draft via "
        "context['email_draft'] set by _handle_agent_results. "
        "If this fails, the coordinator fix is missing or broken."
    )
    assert extracted.get("recipients") == ["E001"], (
        f"Extracted draft has wrong recipients: {extracted}"
    )
    assert extracted.get("subject") == "Friday Sync", (
        f"Extracted draft has wrong subject: {extracted}"
    )
    assert "Friday" in (extracted.get("content") or ""), (
        f"Extracted draft content missing: {extracted}"
    )


# ============================================================================
# Bonus: verify the wrapped context DOES contain the data (it's just buried)
# ============================================================================


def test_wrapped_context_contains_draft_data_but_extract_draft_cannot_reach_it():
    """
    Prove the data is present in the delegation context (under
    previous_result.data) but _extract_draft doesn't look there.
    """
    from app.agent.coordinator import _handle_agent_results
    from app.agent.email_agent import _extract_draft

    comm_result = {
        "agent": "communication",
        "status": "completed",
        "result": {
            "type": "email_draft",
            "data": {
                "recipients": ["E001"],
                "subject": "Test Subject",
                "content": "Test Content",
            },
        },
    }

    state = {
        "plan": ["communication", "email"],
        "current_step": 0,
        "agent_results": {"communication": comm_result},
        "goal": "Send email to E001.",
        "context": {},
    }

    output = _handle_agent_results(state)
    assert output is not None

    delegation = output["next_action"]["delegation"]
    email_ctx = delegation["context"]

    # The draft data IS present under previous_result.data
    assert "previous_result" in email_ctx, (
        "Expected previous_result to be in the email delegation context"
    )
    prev_result = email_ctx["previous_result"]
    assert isinstance(prev_result, dict), (
        f"previous_result should be a dict, got: {type(prev_result)}"
    )
    assert prev_result.get("type") == "email_draft", (
        f"previous_result.type should be 'email_draft', got: {prev_result.get('type')}"
    )
    draft_data = prev_result.get("data", {})
    assert "recipients" in draft_data, "previous_result.data has no recipients"
    assert "subject" in draft_data, "previous_result.data has no subject"
    assert "content" in draft_data, "previous_result.data has no content"

    # After fix, _extract_draft CAN now find it via context["email_draft"]
    extracted = _extract_draft(email_ctx)
    assert extracted is not None, (
        "After the fix, _extract_draft should find the draft via "
        "context['email_draft'] set by _handle_agent_results."
    )
    assert extracted["recipients"] == ["E001"]
    assert extracted["subject"] == "Test Subject"
    assert extracted["content"] == "Test Content"