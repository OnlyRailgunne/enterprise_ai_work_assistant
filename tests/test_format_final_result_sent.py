"""Regression test for Finding #2: ``_format_final_result`` must
produce the stable positive marker ``"邮件发送已完成。"`` when the
email agent reports the SUCCESSFUL send via the STRUCTURED field
``result.data.status == "sent"``.

The test exercises the REAL function (no mocks) with the EXACT
AgentResult shape that ``_await_human_node`` -> ``resume_email_agent``
produces after a successful ``_approve_and_send``.  No mock returning
the hardcoded string is used — this rules out the accidental-pass that
the pre-fix behaviour exhibited (the marker only "worked" because the
mock in test_hitl_phase2_chat_api.py returned a different string).
"""
from app.agent.service import _format_final_result


def _email_agent_result(data_status: str, top_reason: str | None = None):
    """Build the exact AgentResult dict the graph stores after the
    email node finishes (mirrors app/agent/email_agent.py::
    ``resume_email_agent`` return contract)."""
    inner: dict = {
        "type": "email_send",
        "data": {
            "draft_id": "1234",
            "status": data_status,
            "reason": "approved" if data_status == "sent" else "",
        },
    }
    if top_reason is not None:
        # ``resume_email_agent`` adds a top-level "reason" only on
        # the cancelled path (email_agent.py L433-434).
        inner["reason"] = top_reason
    return {
        "email": {
            "agent": "email",
            "status": "completed" if data_status == "sent" else "failed",
            "result": inner,
        }
    }


def test_email_sent_produces_success_marker():
    """A data.status='sent' result MUST produce the marker.  This is
    the exact shape that (pre-fix) silently fell through to
    ``"任务已完成。"`` and caused the HITL row to be recorded as
    ``failed`` despite the email actually going out."""
    text = _format_final_result(_email_agent_result("sent"))
    assert text == "邮件发送已完成。", f"got: {text!r}"


def test_email_cancelled_preserves_reason_branch():
    """On cancel, ``resume_email_agent`` puts ``reason`` at the inner
    top level; ``_format_final_result`` must still surface it via the
    ``[{status}] {reason}`` path (not the sent marker)."""
    text = _format_final_result(
        _email_agent_result("cancelled", top_reason="user rejected the draft")
    )
    assert "user rejected the draft" in text, f"got: {text!r}"
    assert "[" in text, f"expected '[status] reason' shape: {text!r}"
    assert text != "邮件发送已完成。", f"cancelled must not be sent: {text!r}"


def test_email_approved_midflight_does_not_trigger_sent():
    """A crash between approve and send leaves data.status='approved'.
    This MUST NOT be reported as sent (unconfirmed outcome)."""
    text = _format_final_result(_email_agent_result("approved"))
    assert text != "邮件发送已完成。", f"false positive: {text!r}"


def test_non_email_uses_reason_branch_unchanged():
    """communication / planning must keep the existing
    ``[{status}] {reason}`` formatting (Finding #2 fix is email-only)."""
    results = {
        "communication": {
            "agent": "communication",
            "status": "completed",
            "result": {"type": "message", "data": {}, "reason": "reached out"},
        }
    }
    text = _format_final_result(results)
    assert text == "[completed] reached out", f"got: {text!r}"


def test_no_agents_falls_back_to_default():
    """Empty / non-matching agent_results still fall back to the
    historical default message."""
    assert _format_final_result({}) == "任务已完成。"
    assert _format_final_result(
        {"other": {"result": {"reason": "x"}, "status": "completed"}}
    ) == "任务已完成。"
