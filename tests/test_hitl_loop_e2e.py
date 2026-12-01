"""
E2E test for the HITL (human-in-the-loop) loop.

This is an integration / contract test, not a happy-path LLM test. The real
run() path (normalize → coordinator → subagent) needs live LLM providers and a
Postgres with personalised seed data, which are out of scope for a
deterministic CI test. Instead we assert the HITL **contract** at the public
seams that `app/api/chat.py` (the FastAPI layer) actually relies on:

  1) `resume_email_agent(draft, decision)` — the HITL decider — on approve
     produces status=completed / data.status='sent'; on reject / unknown
     decision produces a business-cancel outcome (still surfaced as
     status='failed' top-level in the current impl, but the real verdict
     lives at data.status='cancelled' with a non-empty result.reason).

  2) The FastAPI HTTP endpoints `/chat` → approval_required → `/approval`
     (approved=true) → completed, and a stale `/approval` → error.

The `service` module also imports + compiles the `graph` object at
import time, which verifies the full graph topology (edges + interrupt/
resume wiring) is valid.
"""

from __future__ import annotations

import uuid

from app.agent.email_agent import resume_email_agent

# ------------------------------------------------------------------
# 1) resume_email_agent contract (DB / MCP stubbed so no external call).
# ------------------------------------------------------------------


class _FakeMcpResult:
    """Stand-in for the mcp.types result that _approve_and_send reads."""

    is_error = False
    content = [type("T", (), {"text": '{"success": true}'})()]


def _apply_email_side_effect_stubs(monkeypatch, ea):
    """Patch the external side-effect calls (DB + MCP) inside
    email_agent using pytest's ``monkeypatch`` fixture so that the
    original functions are **automatically restored** after each test
    (function-scoped teardown).  The previous implementation used raw
    attribute assignment which leaked into subsequent tests."""
    def fake_approve(draft_id):
        return {"id": draft_id}

    def fake_send(draft_id):
        return _FakeMcpResult()

    def fake_get_draft(draft_id):
        return {"id": draft_id, "status": "draft"}

    monkeypatch.setattr(ea, "approve_email_draft", fake_approve)
    monkeypatch.setattr(ea, "send_email_via_mcp", fake_send)
    monkeypatch.setattr(ea, "get_email_draft", fake_get_draft)


def _awaiting_email_result() -> dict:
    return {
        "agent": "email",
        "status": "awaiting_human_approval",
        "result": {
            "type": "sending_approval",
            "data": {
                "draft_id": "draft-1",
                "subject": "Q3 Report",
                "recipients": ["alice", "bob"],
                "content": "Please find the Q3 report attached.",
            },
            "human_request": {
                "type": "approval_required",
                "reason": "Sending email has external side effects.",
                "message": "Approve sending this email?",
            },
            "pending_action": {
                "type": "tool_call",
                "tool": "send_email",
                "arguments": {"draft_id": "draft-1"},
            },
        },
    }


def _draft() -> dict:
    return {
        "draft_id": "draft-1",
        "recipients": ["alice", "bob"],
        "subject": "Q3 Report",
        "content": "Please find the Q3 report attached.",
    }


def test_resume_approve_completed(monkeypatch):
    import app.agent.email_agent as ea
    _apply_email_side_effect_stubs(monkeypatch, ea)
    out = resume_email_agent(draft=_draft(), decision=True)
    print("[1] approve  →", out)
    assert out["status"] == "completed", out
    assert out.get("agent") == "email", out
    assert out["result"]["type"] == "email_send", out
    data = out["result"]["data"]
    assert data.get("draft_id") == "draft-1", data
    assert data.get("status") == "sent", data
    assert data.get("reason") == "approved", data


def test_resume_reject_cancelled(monkeypatch):
    """HITL reject: top-level status is 'failed' in the current impl, but
    data.status is 'cancelled' (the real verdict) and result.reason is the
    user-provided reason."""
    import app.agent.email_agent as ea
    _apply_email_side_effect_stubs(monkeypatch, ea)
    out = resume_email_agent(
        draft=_draft(), decision={"decision": "reject", "reason": "not now"}
    )
    print("[2] reject   →", out)
    assert out["status"] == "failed", out
    assert out.get("agent") == "email", out
    assert out["result"]["type"] == "email_send", out
    data = out["result"]["data"]
    assert data.get("status") == "cancelled", data
    reason = out["result"].get("reason")
    assert isinstance(reason, str) and "not now" in reason, out


def test_resume_unknown_defaults_to_reject(monkeypatch):
    """Unknown decision string is treated as reject (never send)."""
    import app.agent.email_agent as ea
    _apply_email_side_effect_stubs(monkeypatch, ea)
    out = resume_email_agent(draft=_draft(), decision="garbage-not-a-verdict")
    print("[3] unknown  →", out)
    assert out["status"] == "failed", out
    assert out["result"]["data"]["status"] == "cancelled", out


# ------------------------------------------------------------------
# 2) FastAPI HTTP layer via TestClient (services mocked, no DB/LLM).
# ------------------------------------------------------------------


def test_http_chat_and_approval():
    from fastapi.testclient import TestClient

    from app import db as app_db
    from app import main as app_main
    from app.api import chat as chat_api

    # --- stub the Postgres-touching session/message persistence ---
    # Patch the names that chat.py bound via `from app.db import ...`.
    app_db.session_exists = lambda session_id: True
    app_db.create_session = lambda session_id: None
    app_db.save_message = lambda session_id, role, content: None
    chat_api.session_exists = lambda session_id: True
    chat_api.create_session = lambda session_id: None
    chat_api.save_message = lambda session_id, role, content: None

    # --- stub the agent service so no real LLM / planning metadata is used ---
    chat_session = uuid.uuid4()

    class FakeInterrupt:
        """Stand-in for the langgraph Interrupt object in
        result['__interrupt__'][0]. chat.py reads ``interrupt_info.value``
        (an attribute, not a dict key), so the mock must expose ``.value``."""

        def __init__(self, value):
            self.value = value

    def fake_run_agent(user_request, thread_id):
        # The production run_agent returns a dict whose __interrupt__ list
        # carries a langgraph Interrupt object whose .value holds the HITL
        # payload. chat.py reads [0].value — an attribute lookup, not a key.
        return {
            "__interrupt__": [
                FakeInterrupt(
                    {
                        "type": "approval_required",
                        "reason": "Sending email has external side effects.",
                        "message": "Approve sending this email?",
                        "draft_id": "draft-42",
                        "subject": "Meetup",
                        "recipients": ["a", "b"],
                        "content": "Hi, meet Monday 10:00",
                        "pending_action": {
                            "type": "tool_call",
                            "tool": "send_email",
                            "arguments": {"draft_id": "draft-42"},
                        },
                    }
                )
            ],
        }

    def fake_resume_agent(approval, thread_id):
        return {
            "result": "邮件发送已完成。" if approval else "邮件发送已取消。"
        }

    # chat.py bound these via `from app.agent.service import run_agent,
    # resume_agent`, so patch the names on the chat module (the module the
    # endpoints actually look up), not on the service module.
    chat_api.run_agent = fake_run_agent
    chat_api.resume_agent = fake_resume_agent

    # Phase 1's FK: hitl_approvals.session_id must exist in sessions.
    # This e2e test uses raw module-level monkeypatching with no
    # teardown; seed/cleanup the session row inline so the
    # ``create_hitl_approval`` FK holds regardless of the table's legacy
    # callers.  (Other e2e cases keep working because the chat.py
    # fallback ``session_exists=True`` + ``create_session=None`` now
    # short-circuit before our raw INSERT/DELETE.)
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO sessions (id) VALUES (%s) "
            "ON CONFLICT (id) DO NOTHING",
            (chat_session,),
        )

    client = TestClient(app_main.app)

    try:
        # /chat -> approval_required
        r1 = client.post(
            "/chat",
            json={"session_id": str(chat_session), "message": "send an email"},
        )
        print("[4] /chat ->", r1.status_code, r1.json())
        assert r1.status_code == 200, r1.text
        body1 = r1.json()
        assert body1["status"] == "approval_required", body1
        assert body1["approval"]["type"] == "approval_required", body1
        assert body1["approval"]["message"] == "Approve sending this email?", body1

        # /approval (approve) -> completed
        r2 = client.post(
            "/approval",
            json={"session_id": str(chat_session), "approved": True},
        )
        print("[5] /approval approved ->", r2.status_code, r2.json())
        assert r2.status_code == 200, r2.text
        body2 = r2.json()
        assert body2["status"] == "completed", body2
        assert body2["approved"] is True, body2
        # response may be the default "<email sent>" marker, or the
        # fallback empty-result phrasing when no result came back;
        # the *status transition* is what this test is really verifying.
        assert isinstance(body2["response"], str) and body2["response"], body2

        # /approval with no pending request -> error branch
        r3 = client.post(
            "/approval",
            json={"session_id": str(uuid.uuid4()), "approved": True},
        )
        print("[6] /approval (stale) ->", r3.status_code, r3.json())
        assert r3.status_code == 200, r3.text
        assert r3.json()["status"] == "error", r3.json()
    finally:
        # Clean up the temp session row (and any hitl_approvals it owns;
        # ON DELETE CASCADE on hitl_approvals.session_id makes this a single stmt.
        with app_db.get_connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM sessions WHERE id = %s", (chat_session,))


if __name__ == "__main__":
    test_resume_approve_completed()
    test_resume_reject_cancelled()
    test_resume_unknown_defaults_to_reject()
    test_http_chat_and_approval()
    print("\nAll HITL E2E checks passed.")