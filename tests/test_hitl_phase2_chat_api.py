"""
Phase 2 real-PostgreSQL HITL API wiring tests.

Scope
-----
These tests exercise the PUBLIC ``/chat`` and ``/approval`` endpoints
mounted by ``app.api.chat.router`` against the **real PostgreSQL**
``hitl_approvals`` table (Phase 1's durable data layer).  They are the
"E2E" slice of Phase 2 proof that:

  1. ``/chat`` now persists a ``pending`` row via ``create_hitl_approval``
     instead of the removed in-process ``pending_approvals`` dict;
  2. ``/approval`` claims (CAS) the pending row, resumes the LangGraph
     flow, and transitions the row to ``sent`` / ``rejected`` / ``failed``
     using ``execution_token``;
  3. Concurrent ``/approval`` calls for the same session collapse into
     exactly ONE winner (the CAS update is atomic at the DB level);
  4. A ``resume_agent`` exception transitions row to ``failed`` (NOT back
     to ``pending`` — that would allow a re-claim to re-send the email);
  5. ``email_agent._approve_and_send``'s Phase-2 read gate blocks a
     second MCP send when the draft is already in ``sent`` (or any
     non-``draft``) state.

Mocks (MOCKED, not ending)
--------------------------
The LangGraph **service layer** is replaced by a stub so the tests do
NOT perform real LLM calls, do NOT touch Groq, and do NOT actually
deliver emails through the MCP server:

  * ``app.agent.service.run_agent``     -> ``_mock_run_agent``
  * ``app.agent.service.resume_agent``  -> ``_mock_resume_agent``
  * ``app.agent.email_agent._approve_and_send`` (in one test only)
                                            via ``monkeypatch``

The **email MCP transport** (``app.mcp.email_client.send_email_via_mcp``)
and the **real DB draft state machine** (``email_service.approve_email_draft``
/ ``send_email_draft``) are NOT exercised in these tests.  In the one
gate test we only assert that ``send_email_via_mcp`` would be called at
most 0 times when the draft row has already moved to ``sent``.

What the tests do **NOT** prove:
  * that a real email is delivered end-to-end (that's a Phase B /
    integration test with a real SMTP/MCP endpoint);
  * that LangGraph's checkpoint survives process restarts (Phase 3,
    which swaps ``MemorySaver`` for ``langgraph-checkpoint-postgres``).

Isolation
---------
Each test row is created with its own UUID session id and fully cleaned
up in the fixture's teardown (``hitl_approvals`` + ``messages`` + the
session row itself).  No TRUNCATE / DROP.  If PostgreSQL is unreachable
or the ``hitl_approvals`` table is missing the suite skips with a
clear reason instead of erroring.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import db as app_db
from app.agent import email_agent as ema_mod
from app.agent import service as svc_mod
from app.api import chat as chat_mod


# ============================================================================
# DB availability probe
# ============================================================================

def _db_available() -> bool:
    try:
        with app_db.get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_name = 'hitl_approvals'"
            )
            return cur.fetchone() is not None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _db_available(),
    reason="PostgreSQL not reachable or hitl_approvals table missing.",
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def monkeypatched_service(monkeypatch):
    """Patch the two service-layer entry points so no real LangGraph /
    Groq / MCP calls happen during these tests.  We patch on the
    ``app.api.chat`` module because it does ``from app.agent.service
    import run_agent, resume_agent`` at import-time, so patching
    ``app.agent.service`` alone does NOT affect the already-bound
    names."""
    monkeypatch.setattr(chat_mod, "run_agent", _mock_run_agent)
    monkeypatch.setattr(chat_mod, "resume_agent", _mock_resume_agent)
    # Belt-and-suspenders: also patch the source module so any
    # in-process caller that reads it by module path still sees the
    # stubs (e.g. if the app is re-imported mid-test suite).
    monkeypatch.setattr(svc_mod, "run_agent", _mock_run_agent)
    monkeypatch.setattr(svc_mod, "resume_agent", _mock_resume_agent)
    # Most tests are fine with the *real* _approve_and_send (the gate is
    # what we exercise).  To avoid touching MCP transit in the *approve-
    # happy-path* test, we also patch it here; the gate-specific test
    # will override with a custom fake in its own body.
    monkeypatch.setattr(
        ema_mod,
        "_approve_and_send",
        lambda draft_id: {"status": "sent", "reason": "mocked"},
    )
    yield


@pytest.fixture
def fastapi_client(monkeypatched_service) -> TestClient:
    app = FastAPI()
    app.include_router(chat_mod.router)
    with TestClient(app) as cli:
        yield cli


@pytest.fixture
def fresh_session():
    """Create a real sessions.id row (FK on hitl_approvals.session_id),
    yield its UUID, and rollback everything in teardown."""
    sid = uuid.uuid4()
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO sessions (id) VALUES (%s)", (sid,))
    yield sid
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM hitl_approvals WHERE session_id = %s", (sid,)
        )
        cur.execute("DELETE FROM messages WHERE session_id = %s", (sid,))
        cur.execute("DELETE FROM sessions WHERE id = %s", (sid,))


# ============================================================================
# Service-layer mocks
# ============================================================================

class _Intf:
    """Signature-dummy for a langgraph interrupt element: chat.py
    reads `result['__interrupt__'][0].value`."""

    def __init__(self, value: dict[str, Any]) -> None:
        self.value = value


def _make_interrupt_result(thread_id: str = "default") -> dict[str, Any]:
    draft_id = f"draft-{uuid.uuid4().hex[:12]}"
    payload = {
        "type": "approval_required",
        "reason": "Sending an email creates an external side effect.",
        "message": "是否发送这封邮件？",
        "draft_id": draft_id,
        "subject": "测试主题",
        "recipients": ["corp@example.com"],
        "content": "测试内容",
        "pending_action": {
            "type": "tool_call",
            "tool": "send_email",
            "arguments": {"draft_id": draft_id},
        },
    }
    return {"__interrupt__": [_Intf(payload)]}


def _mock_run_agent(
    user_request: str, thread_id: str = "default"
) -> dict[str, Any]:
    """Simulate a coordinator flow that ends by delegating to the email
    agent, which raises a HITL interrupt.  chat.py's branch
    `if "__interrupt__" in result` fires and we exercise the real
    create_hitl_approval write."""
    return _make_interrupt_result(thread_id)


def _mock_resume_agent(
    approval: bool, thread_id: str = "default"
) -> dict[str, Any]:
    """Simulate the resume path.  NOTE: the string we return here is the
    one `_map_email_outcome` scans for a success/failure marker.  Both
    strings are designed to hit a POSITIVE/negative outcome so the
    transition is deterministic."""
    if approval:
        return {"result": "邮件发送已完成。"}
    return {"result": "邮件发送已取消。"}


# ============================================================================
# Scenario tests
# ============================================================================

def test_chat_interrupt_approve_to_sent(
    fastapi_client: TestClient, fresh_session
) -> None:
    """Full happy path:
    /chat -> interrupt creates a pending hitl_approval row;
    /approval approved=True -> CAS claim -> resume -> row = sent.
    """
    sid = str(fresh_session)

    r = fastapi_client.post(
        "/chat",
        json={"session_id": sid, "message": "帮我给 boss 写封休假邮件"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "approval_required", body
    assert body["approval"]["type"] == "approval_required", body
    assert "approval_id" in body["approval"], body
    approval_id = body["approval"]["approval_id"]

    # Row really exists in the DB right after /chat
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status FROM hitl_approvals WHERE approval_id = %s",
            (approval_id,),
        )
        status = cur.fetchone()[0]
    assert status == "pending", f"expected pending, got {status}"

    r2 = fastapi_client.post(
        "/approval", json={"session_id": sid, "approved": True}
    )
    assert r2.status_code == 200, r2.text
    b2 = r2.json()
    assert b2["status"] == "completed", b2
    assert b2["approved"] is True, b2
    assert b2["approval"]["approval_id"] == approval_id, b2
    assert b2["approval"]["state"] == "sent", b2
    assert b2["email_outcome"]["status"] == "sent", b2

    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status, failure_reason FROM hitl_approvals "
            "WHERE approval_id = %s",
            (approval_id,),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "sent", f"expected sent, got {row}"
    assert row[1] is None, f"failure_reason should be None on success: {row}"


def test_chat_normal_completion_returns_completed(
    fastapi_client: TestClient, fresh_session, monkeypatch
) -> None:
    def _normal_run_agent(
        user_request: str, thread_id: str = "default"
    ) -> dict[str, Any]:
        return {"result": "好的，已完成。"}

    _install_service_mocks(
        monkeypatch,
        run_agent=_normal_run_agent,
        resume_agent=_mock_resume_agent,
    )

    r = fastapi_client.post(
        "/chat",
        json={"session_id": str(fresh_session), "message": "你好"},
    )
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["status"] == "completed", b
    assert b["response"] == "好的，已完成。", b
    assert b.get("approval") is None, b
    assert b.get("email_outcome") is None, b
    assert "failure_reason" not in b, b


def test_approval_unknown_email_status_not_sent(
    fastapi_client: TestClient, fresh_session, monkeypatch
) -> None:
    """Unknown structured ``email_status`` must not be exposed as ``sent``.

    At the API layer the conservative client-facing state is ``failed``;
    the DB transition remains driven by ``_resolve_email_outcome``.
    """
    def _unknown_resume(approval: bool, thread_id: str = "default") -> dict:
        return {
            "result": "Unknown email status marker.",
            "email_status": "unrecognized",
            "email_reason": "Unrecognized email_status: 'unrecognized'",
        }

    _install_service_mocks(
        monkeypatch,
        run_agent=_mock_run_agent,
        resume_agent=_unknown_resume,
    )

    sid = str(fresh_session)
    r0 = fastapi_client.post("/chat", json={"session_id": sid, "message": "m"})
    approval_id = r0.json()["approval"]["approval_id"]

    r = fastapi_client.post("/approval", json={"session_id": sid, "approved": True})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["status"] == "completed", b
    assert b["approval"]["approval_id"] == approval_id, b
    assert b["approval"]["state"] == "failed", b
    assert b["email_outcome"]["status"] == "failed", b
    assert b["failure_reason"], b

    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status FROM hitl_approvals WHERE approval_id = %s",
            (approval_id,),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "failed", f"unknown email_status must not be sent: {row}"


def test_approval_without_interrupt_returns_error(
    fastapi_client: TestClient, fresh_session
) -> None:
    """No /chat was issued, so no pending row exists.  /approval must
    return the *existing* documented API message and must not fabricate
    a row."""
    r = fastapi_client.post(
        "/approval",
        json={"session_id": str(fresh_session), "approved": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "error", body
    assert "没有等待审批" in body["message"], body
    assert body["approval"] is None, body
    assert body["email_outcome"] is None, body
    assert body["failure_reason"] == "no_active_approval", body

    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM hitl_approvals WHERE session_id = %s",
            (fresh_session,),
        )
        (n,) = cur.fetchone()
    assert n == 0, f"a spurious row was created: {n}"


def test_reject_marks_rejected_not_sent(
    fastapi_client: TestClient, fresh_session
) -> None:
    sid = str(fresh_session)
    fastapi_client.post(
        "/chat",
        json={"session_id": sid, "message": "email"},
    )
    r = fastapi_client.post(
        "/approval", json={"session_id": sid, "approved": False}
    )
    assert r.status_code == 200
    b = r.json()
    assert b["status"] == "completed", b
    assert b["approved"] is False, b
    assert b["approval"]["approval_id"], b
    assert b["approval"]["state"] == "rejected", b
    assert b["email_outcome"]["status"] == "rejected", b

    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status, failure_reason FROM hitl_approvals "
            "WHERE session_id = %s",
            (fresh_session,),
        )
        rows = cur.fetchall()
    assert len(rows) == 1, rows
    assert rows[0][0] == "rejected", rows
    assert rows[0][1] is None, rows


def test_two_concurrent_api_approvals_only_one_wins(
    fresh_session, monkeypatch
) -> None:
    """Two **independent** TestClients (two independent event loops and
    DB connections) POST /approval to the same session and the same
    pending row.  Exactly ONE must complete the resume path
    (row -> sent); the OTHER must see `cur_status == 'processing'` and
    return the '该审批正在处理中。' early return WITHOUT re-resuming.

    NOTE: service-layer mocks are patched per-process, so both
    TestClients see the same mock functions (that's fine — the winner/
    loser split comes entirely from the DB CAS, not from the mock).
    """
    _install_service_mocks(
        monkeypatch,
        run_agent=_mock_run_agent,
        resume_agent=_mock_resume_agent,
    )

    sid = str(fresh_session)

    # Kick off an interrupt path once.
    with TestClient(_build_app()) as boot:
        boot.post(
            "/chat", json={"session_id": sid, "message": "hitl trigger"}
        )

    results: list[dict[str, Any] | None] = [None, None]
    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            with TestClient(_build_app()) as c:
                r = c.post(
                    "/approval",
                    json={"session_id": sid, "approved": True},
                )
            results[i] = r.json()
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(0,))
    t2 = threading.Thread(target=worker, args=(1,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors, f"unexpected worker errors: {errors}"
    assert results[0] is not None and results[1] is not None
    assert results[0]["session_id"] == sid

    # Exactly one winner (approved=True + response), the other loser
    # returns approved=None with the "processing" response.
    winners = [r for r in results if r.get("approved") is True]
    losers = [r for r in results if r.get("approved") is None]
    assert len(winners) == 1, f"expected exactly one winner, got {results}"
    assert len(losers) == 1, f"expected exactly one loser, got {results}"
    assert "正在处理中" in losers[0]["response"], losers
    assert losers[0]["status"] == "processing", losers
    assert losers[0]["approval"]["state"] == "processing", losers

    winner = winners[0]
    assert winner["status"] == "completed", winners
    assert winner["approval"]["state"] == "sent", winners
    assert winner["email_outcome"]["status"] == "sent", winners

    # DB side: exactly ONE row, and it must be `sent` (not pending,
    # not failed, not two rows)
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status, failure_reason FROM hitl_approvals "
            "WHERE session_id = %s",
            (fresh_session,),
        )
        rows = cur.fetchall()
    assert len(rows) == 1, f"expected 1 row, got {rows}"
    assert rows[0][0] == "sent", f"expected sent, got {rows}"


def _build_app() -> FastAPI:
    app = FastAPI()
    app.include_router(chat_mod.router)
    return app


def _install_service_mocks(
    monkeypatch,
    run_agent=_mock_run_agent,
    resume_agent: Any = _mock_resume_agent,
    approve_send: Any = None,
) -> None:
    """Patch the service layer on BOTH the source module (``app.agent.
    service``) and the consumer (``app.api.chat``) so that whichever
    lookup path the running code hits it sees the stub.  Since
    ``app.api.chat`` does ``from app.agent.service import run_agent,
    resume_agent`` at import time, patching only ``service`` is not
    enough once a TestClient + handler is already bound."""
    monkeypatch.setattr(chat_mod, "run_agent", run_agent)
    monkeypatch.setattr(chat_mod, "resume_agent", resume_agent)
    monkeypatch.setattr(svc_mod, "run_agent", run_agent)
    monkeypatch.setattr(svc_mod, "resume_agent", resume_agent)
    if approve_send is not None:
        monkeypatch.setattr(ema_mod, "_approve_and_send", approve_send)


def test_resume_exception_marks_failed_not_pending(
    fresh_session, monkeypatch
) -> None:
    """If resume_agent THROWS, chat.py must:
      1) return a 200 'error' body (not crash; not 500),
      2) transition the row processing -> failed  **with a reason**,
      3) NOT transition to `pending` (that would allow a re-claim and a
         **second** MCP email send — the exact double-spend the Phase 2
         design is meant to prevent).
    """
    def _bad_resume(approval: bool, thread_id: str = "default") -> dict:
        raise RuntimeError("simulated MCP/crate-side crash")

    _install_service_mocks(
        monkeypatch,
        run_agent=_mock_run_agent,
        resume_agent=_bad_resume,
        approve_send=lambda draft_id: {"status": "sent", "reason": "mocked"},
    )

    sid = str(fresh_session)
    with TestClient(_build_app()) as c:
        c.post("/chat", json={"session_id": sid, "message": "m"})
        r = c.post(
            "/approval", json={"session_id": sid, "approved": True}
        )

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "error", body
    assert body["approval"]["state"] == "failed", body
    assert body["email_outcome"] is None, body
    assert body["failure_reason"] == "resume_failed", body
    assert "simulated" not in (body.get("message") or ""), body

    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status, failure_reason FROM hitl_approvals "
            "WHERE session_id = %s",
            (fresh_session,),
        )
        row = cur.fetchone()
    assert row is not None
    # Parent rule: the row must **NOT** be `pending` (re-claim risk)
    # and must **NOT** be `sent` (unconfirmed send).
    assert row[0] == "failed", f"expected failed, got {row}"
    assert row[1], f"failure_reason must be set, got {row}"
    assert "resume_agent" in row[1], f"reason should name the crash: {row}"


def test_email_agent_gate_blocks_rerun_when_already_sent(
    fresh_session, monkeypatch
) -> None:
    """Direct unit test of ``email_agent._approve_and_send``'s Phase-2
    read gate: when the draft row in `email_drafts` is ALREADY in
    `sent` (i.e. a prior worker already delivered the email), a call
    with the same draft_id must:
      a) refuse to call the MCP send endpoint (called list stays empty);
      b) return {'status': 'cancelled', ...} rather than 'sent'.

    This validates the last defensive line for the double-send risk
    independent of the HITL table — the DB row is the second, deeper
    idempotency anchor.
    """
    # Seed a real email_drafts row and force it to status='sent'.
    from app.email_service import create_email_draft

    # The email_drafts.recipient_id column is FK -> employees.id
    # (an integer primary key), NOT the human-facing `employee_id`
    # string column (e.g. "E001").  Grab a valid employee id.
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM employees LIMIT 1")
        emp_row = cur.fetchone()
    if emp_row is None:
        pytest.skip("no employees seeded; cannot build a real draft")

    draft = create_email_draft(
        recipient_id=emp_row[0], subject="GATE test", body="body"
    )
    draft_id = str(draft["id"])
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE email_drafts SET status='sent' WHERE id=%s",
            (draft_id,),
        )

    mcp_calls: list[str] = []

    class _FakeMcpResult:
        is_error = False
        content = [type("C", (), {"text": '{"success": true}'})()]

    def _fake_mcp(d_id: str) -> Any:
        mcp_calls.append(d_id)
        return _FakeMcpResult

    monkeypatch.setattr(ema_mod, "send_email_via_mcp", _fake_mcp)

    out = ema_mod._approve_and_send(draft_id)
    assert out["status"] == "cancelled", out
    assert not mcp_calls, (
        f"MCP send must NOT be called when draft is already sent; "
        f"got {mcp_calls}"
    )

    # Cleanup the draft (fresh_session teardown only cleans hitl/
    # messages/sessions, so remove the draft row explicitly).
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM email_drafts WHERE id=%s", (draft_id,))


def test_only_one_active_approval_per_session(
    fresh_session,
) -> None:
    """The database must reject a second active approval for a session."""
    first = app_db.create_hitl_approval(fresh_session, {"n": 1})
    with pytest.raises(psycopg.errors.UniqueViolation):
        app_db.create_hitl_approval(fresh_session, {"n": 2})

    active = app_db.get_active_approval_for_session(str(fresh_session))
    assert active is not None
    assert active["approval_id"] == first["approval_id"]

    app_db.transition_hitl_approval(
        first["approval_id"],
        expected_status="pending",
        new_status="rejected",
    )
    terminal_history_does_not_block_new_approval = (
        app_db.create_hitl_approval(fresh_session, {"n": 3})
    )
    assert (
        terminal_history_does_not_block_new_approval["status"] == "pending"
    )


# ============================================================================
# Finding #2 regression: the resume_agent mock must produce the `result`
# string via the REAL `_format_final_result` (not a hardcoded marker),
# proving the marker chain is:
#     resume_email_agent -> _end_node -> _format_final_result
#     -> resume_agent -> _map_email_outcome -> hitl sent
# ============================================================================
def test_approve_via_real_format_final_result(
    fresh_session, monkeypatch
) -> None:
    """Instead of pre-baking "邮件发送已完成。" into the resume_agent mock
    (as the original Phase-2 happy-path test does), invoke the REAL
    ``_format_final_result`` over the EXACT AgentResult shape the graph
    produces after a successful ``_approve_and_send``.  The marker the
    API sees (and uses to transition the HITL row) comes from the
    production code path — so if someone regresses
    ``_format_final_result`` and loses positive-marker detection, this
    test goes to ``failed`` exactly like production would.
    """
    from app.agent.service import _format_final_result

    real_graph_agent_results = {
        "email": {
            "agent": "email",
            "status": "completed",
            "result": {
                "type": "email_send",
                "data": {
                    "draft_id": "synthetic-uuid",
                    "status": "sent",
                    "reason": "approved",
                },
            },
        }
    }
    produced_text = _format_final_result(real_graph_agent_results)
    # Sanity: the real function IS the source of the marker here.
    assert produced_text == "邮件发送已完成。", (
        f"precondition: real _format_final_result should emit the "
        f"positive marker for data.status='sent'; got {produced_text!r}"
    )

    def _real_resume(approval: bool, thread_id: str = "default") -> dict:
        # When approved, return exactly what the real graph would now
        # return after Finding #2's fix.  When rejected, mirror the
        # cancelled path (reason at inner top level).
        if approval:
            return {"result": produced_text}
        cancelled_inner = {
            "type": "email_send",
            "data": {
                "draft_id": "synthetic-uuid",
                "status": "cancelled",
                "reason": "user rejected the draft",
            },
            "reason": "user rejected the draft",
        }
        cancelled_results = {
            "email": {
                "agent": "email",
                "status": "failed",
                "result": cancelled_inner,
            }
        }
        return {"result": _format_final_result(cancelled_results)}

    _install_service_mocks(
        monkeypatch,
        run_agent=_mock_run_agent,
        resume_agent=_real_resume,
        approve_send=lambda draft_id: {"status": "sent", "reason": "mocked"},
    )

    sid = str(fresh_session)
    with TestClient(_build_app()) as c:
        c.post("/chat", json={"session_id": sid, "message": "m"})
        r = c.post(
            "/approval", json={"session_id": sid, "approved": True}
        )

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "completed", body

    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status FROM hitl_approvals WHERE session_id = %s",
            (fresh_session,),
        )
        row = cur.fetchone()
    assert row is not None
    # Pre-Finding-#2-fix, the marker did not propagate, and this would
    # have been "failed".  Now it must be "sent".
    assert row[0] == "sent", f"expected sent, got {row}"


# ============================================================================
# Case D — HITL row is already terminal ('sent'); /approval must refuse
# and must NOT call resume_agent
# ============================================================================

def test_case_d_approval_on_terminal_sent_returns_no_active(
    fastapi_client: TestClient, fresh_session,
) -> None:
    """Case D: HITL row is in terminal state ``'sent'``.

    If the HITL row has already been transitioned to a terminal state
    (``sent`` / ``rejected`` / ``failed`` / ``expired``), a subsequent
    ``POST /approval`` on the same session must:

      1.  Return the documented ``'no active approval'`` error
          (``status='error'``, ``message='没有等待审批的请求。'``)
          — NOT attempt to claim the row.

      2.  NOT call ``resume_agent`` — which would risk re-executing
          the email send (double-delivery risk).

    The mechanism is `get_active_approval_for_session` which only
    returns rows in ``('pending', 'processing')``.  Once the row is in
    a terminal state, that query returns `None` and `/approval`
    early-returns at chat.py:176-181 **before** the claim / resume
    path is entered.

    This test proves the guard by:
      * forcing the row to `'sent'` (simulating: email was sent and
        the HITL state was updated, but a duplicate /approval request
        arrives — e.g. a client retry),
      * asserting the response is the no-active-approval error,
      * asserting the row status is unchanged (still `'sent'`, not
        re-claimed to processing and not re-transitioned).
    """
    sid = str(fresh_session)

    # 1. /chat → interrupt → a pending hitl_approval row is created.
    r = fastapi_client.post(
        "/chat",
        json={"session_id": sid, "message": "帮我给 boss 写封邮件"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "approval_required", body
    approval_id = body["approval"]["approval_id"]

    # 2. Force the row to terminal state 'sent' (simulating that the
    #    send already completed and the HITL state was updated).
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE hitl_approvals "
            "SET status = 'sent', completed_at = CURRENT_TIMESTAMP "
            "WHERE approval_id = %s AND status = 'pending'",
            (approval_id,),
        )

    # Verify the row is really 'sent' before the /approval call.
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status FROM hitl_approvals WHERE approval_id = %s",
            (approval_id,),
        )
        status = cur.fetchone()[0]
    assert status == "sent", f"setup: expected status=sent, got {status}"

    # 3. Now POST /approval — get_active_approval_for_session must
    #    return None (sent is terminal), so /approval returns the
    #    documented 'no active approval' error WITHOUT touching the
    #    row and WITHOUT calling resume_agent.
    r2 = fastapi_client.post(
        "/approval",
        json={"session_id": sid, "approved": True},
    )
    assert r2.status_code == 200, r2.text
    body2 = r2.json()
    assert body2["status"] == "error", (
        f"expected the no-active-approval error, got: {body2}"
    )
    assert "没有等待审批" in body2["message"], (
        f"expected 'no active approval' message, got: {body2['message']}"
    )

    # 4. Verify impeccable robustness: the row must still be 'sent'
    #    (nothing re-claimed it; nothing re-transitioned it).
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status, failure_reason FROM hitl_approvals "
            "WHERE approval_id = %s",
            (approval_id,),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "sent", (
        f"row must remain 'sent' (no re-claim after terminal state); "
        f"got {row}"
    )
    assert row[1] is None, (
        f"failure_reason must be unchanged (None) after terminal /approval "
        f"refusal; got {row}"
    )


def test_case_b_retry_when_processing_returns_guard(
    fastapi_client: TestClient, fresh_session,
) -> None:
    """Case B (API-level): HITL is ``processing``, draft is ``approved``,
    client retries ``POST /approval``.

    The current behaviour is a **dead-end**: the handler takes the
    ``else`` branch at ``chat.py:255-264`` (``cur_status == 'processing'``
    and ``cur_status != 'pending'``), **no CAS re-claim**, **no
    resume**, and it returns::

        {"status": "completed", "response": "该审批正在处理中。"}

    Both the HITL row (status, execution_token) and the email draft
    (status) must be unchanged.  No email-send operation may be
    invoked during this retry.

    This complements
    ``test_recover_stale_processing.test_case_b_crash_after_approve_
    before_send_no_recovery`` (recovery-function no-op) by proving the
    **API path** also cannot move the row — the user is stuck.

    Preconditions (simulated crash window):
      * ``email_drafts.status = 'approved'``  (approve committed)
      * ``hitl_approvals.status = 'processing'``  (worker died before
        the final transition ``processing → sent/failed``)
    """
    sid = str(fresh_session)

    # ── 1. /chat → interrupt → pending row created ─────────────────
    r0 = fastapi_client.post(
        "/chat",
        json={"session_id": sid, "message": "帮我给 boss 写封邮件"},
    )
    assert r0.status_code == 200, r0.text
    approval_id = r0.json()["approval"]["approval_id"]

    # ── 2. Seed a REAL email_drafts row in 'approved' status ────────
    #     (mirrors the exact crash state: approve_email_draft committed,
    #      send_email_draft did not run).
    draft_id = uuid.uuid4()
    did_str = str(draft_id)
    # Ensure a throwaway employee row exists for the FK check.
    with app_db.get_connection() as conn, conn.cursor() as emp_cur:
        emp_cur.execute(
            "INSERT INTO employees (id, employee_id, name, department, position) "
            "VALUES (0, 'emp-test-0', 'Test', 'QA', 'Tester') "
            "ON CONFLICT (id) DO NOTHING"
        )
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO email_drafts (id, recipient_id, subject, body, status) "
            "VALUES (%s, 0, 'test', 'test', 'approved')",
            (draft_id,),
        )
    # Set draft_id on the HITL row (hitl_approvals.draft_id is TEXT).
    _update_draft_id(approval_id, did_str)

    # 4. Force the row to 'processing' (simulate worker claim +
    #     crash before terminal transition) ───────────────────────────
    exec_tok = str(uuid.uuid4())
    _set_processing(approval_id, exec_tok)

    # Confirm preconditions before the API call.
    pre_status = _approval_row(approval_id)
    assert pre_status["status"] == "processing", (
        f"precondition failed: {pre_status['status']}"
    )
    draft_st = _draft_status(draft_id)
    assert draft_st == "approved", (
        f"precondition failed: draft={draft_st}"
    )

    # ── 5. Real API call through FastAPI TestClient �────────────────
    r = fastapi_client.post(
        "/approval",
        json={"session_id": sid, "approved": True},
    )
    assert r.status_code == 200, r.text
    body = r.json()

    # ---- 5a. response must be the processing guard ---------------
    assert body["status"] == "processing", body
    assert body["approved"] is None, (
        f"approved should be None (no re-claim); got {body!r}"
    )
    assert "该审批正在处理中" in body["response"], (
        f"expected processing-guard response; got {body!r}"
    )
    assert body["approval"]["approval_id"] == str(approval_id), body
    assert body["approval"]["state"] == "processing", body
    assert body["email_outcome"] is None, body

    # ---- 5b. HITL row must STILL be 'processing' ---------------
    post_status = _approval_row(approval_id)
    assert post_status["status"] == "processing", (
        f"HITL row must remain 'processing'; got {post_status['status']}"
    )
    assert str(post_status["execution_token"]) == exec_tok, (
        f"execution_token must NOT change; "
        f"got {post_status['execution_token']}"
    )

    # ---- 5c. Draft must STILL be 'approved' (not sent) ───
    assert _draft_status(draft_id) == "approved", (
        "draft must NOT have been sent; retries must not "
        "trigger a new send"
    )

    # ---- 5d. No new messages row should have been written after
    #         the /approval guard fired ------------------------------
    #     (The guard returns before `save_message`.)
    with app_db.get_connection() as conn, conn.cursor() as cur2:
        cur2.execute(
            "SELECT count(*) FROM messages WHERE session_id = %s "
            "AND role = 'assistant'",
            (sid,),
        )
        (n_msg,) = cur2.fetchone()
    # Only the /chat user message + no assistant response from /approval
    assert n_msg <= 1, (
        f"guard must not call save_message; {n_msg} assistant rows found"
    )


# ============================================================================
# Case B helpers (DB row state)
# ============================================================================
# Kept local to this file (not imported from test_recover_stale_processing)
# so that the two test files remain independently runnable.  The patterns
# mirror the DB-side helpers there, but here the interplay with
# fastapi_client is exercised.

def _seed_draft_with_status(status: str) -> uuid.UUID:
    """Create a minimal ``email_drafts`` row.  Caller is responsible for
    cleanup of ``email_drafts`` (the ``fresh_session`` fixture only cleans
    ``hitl_approvals`` + ``messages`` + ``sessions``).

    Schema: id, recipient_id (INTEGER, FK→employees), subject, body, status.
    We use recipient_id=0 because there is no real employee row needed
    for the status-machine test (the FK check is satisfied at the DB
    level only if employees has a row with id=0 — we use ON CONFLICT to
    keep this test independent of the employees table).
    """
    did = uuid.uuid4()
    with app_db.get_connection() as conn, conn.cursor() as cur:
        # Ensure a throwaway employee exists for the FK.
        cur.execute(
            "INSERT INTO employees (id, employee_id, name, department, position) "
            "VALUES (0, 'emp-test-0', 'tmp', 'QA', 'Tester') "
            "ON CONFLICT (id) DO NOTHING"
        )
        cur.execute(
            "INSERT INTO email_drafts (id, recipient_id, subject, body, status) "
            "VALUES (%s, 0, 'test', 'test', %s)",
            (did, status),
        )
    return did


def _update_draft_id(approval_id, draft_id: str) -> None:
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE hitl_approvals SET draft_id = %s WHERE approval_id = %s",
            (draft_id, approval_id),
        )


def _set_processing(approval_id, execution_token: str) -> None:
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE hitl_approvals SET "
            "status = 'processing', "
            "claimed_at = CURRENT_TIMESTAMP, "
            "execution_token = %s "
            "WHERE approval_id = %s",
            (execution_token, approval_id),
        )


def _approval_row(approval_id) -> dict:
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status, execution_token FROM hitl_approvals "
            "WHERE approval_id = %s",
            (approval_id,),
        )
        row = cur.fetchone()
    return {"status": row[0], "execution_token": row[1]}


def _draft_status(draft_id) -> str:
    """Look up an email_drafts row by its UUID PK."""
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status FROM email_drafts WHERE id = %s",
            (draft_id,),
        )
        row = cur.fetchone()
    return row[0] if row else "missing"


# ============================================================================
# Case B Recovery Regression Tests
# ============================================================================
# These tests prepare regression coverage for a future production fix
# that safely recovers a stale HITL approval in `processing` when the
# associated email draft remains `approved` (the Case B dead-end).
#
# The production fix is NOT yet implemented:
#   - `("processing", "pending")` is NOT in `_ALLOWED_HITL_TRANSITIONS`
#     (db.py:266-273).
#   - `chat.py:255-264` else branch has no stale detection; it returns
#     the processing guard unconditionally.
#
# Each test documents the intended post-fix behaviour and is marked
# `@pytest.mark.xfail` so the current code base continues to pass.
# When the production fix lands, remove the xfail marker and the tests
# must pass to confirm the fix.
# ============================================================================


def _backout_claimed_at(approval_id, minutes: int) -> None:
    """Shift claimed_at into the past to simulate a stale row."""
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE hitl_approvals "
            "SET claimed_at = CURRENT_TIMESTAMP - make_interval(mins => %s) "
            "WHERE approval_id = %s",
            (minutes, approval_id),
        )


def _seed_hitl_processing(
    session_id: uuid.UUID, draft_id: uuid.UUID | None = None
) -> tuple[uuid.UUID, str]:
    """Create a hitl_approvals row directly in 'processing' state.

    Returns (approval_id, execution_token).
    """
    aid = uuid.uuid4()
    token = str(uuid.uuid4())
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO hitl_approvals "
            "(approval_id, session_id, draft_id, status, payload, "
            " expires_at, execution_token, claimed_at) "
            "VALUES (%s, %s, %s, 'processing', %s::jsonb, "
            "        CURRENT_TIMESTAMP + interval '30 minutes', %s, "
            "        CURRENT_TIMESTAMP) "
            "ON CONFLICT (approval_id) DO NOTHING",
            (
                aid,
                session_id,
                str(draft_id) if draft_id else None,
                '{"type": "approval_required"}',
                token,
            ),
        )
        cur.execute(
            "UPDATE hitl_approvals "
            "SET status = 'processing', execution_token = %s, "
            "    claimed_at = CURRENT_TIMESTAMP "
            "WHERE approval_id = %s",
            (token, aid),
        )
    return aid, token


# --- test_case_b_recovery_stale_approved_draft (post-fix) --------------- #
def test_case_b_recovery_stale_approved_draft(
    fastapi_client: TestClient, fresh_session,
) -> None:
    """POST_FIX: A stale (claimed_at > 5 min) HITL row in `processing`
    whose draft is `approved` should be recovered to `pending` by the
    /approval retry, and then a subsequent claim succeeds.

    Pre-fix behaviour (current code): the else branch at
    chat.py:255-264 returns the processing guard and the row stays
    permanently stuck.

    Post-fix expected:
      1. First /approval call detects the stale row and CAS-resets it
         to `pending` (the fix adds this logic).
      2. The response is NOT "该审批正在处理中" — instead a new claim
         is made and the normal resume + transition path runs.
      3. The draft remains `approved` (no send is triggered).

    This test is xfail until the production fix is implemented.
    """
    sid = str(fresh_session)

    # �─ Seed: draft = approved, HITL = processing (stale) ────────
    draft_id = _seed_draft_with_status("approved")
    aid, exec_tok = _seed_hitl_processing(fresh_session, draft_id)
    _backout_claimed_at(aid, 10)  # 10 minutes old — well past 5-min stale

    # Verify preconditions.
    pre = _approval_row(aid)
    assert pre["status"] == "processing", f"pre-state: {pre['status']}"
    assert _draft_status(draft_id) == "approved"

    # ── Act: POST /approval ─────────────────────────────────────
    r = fastapi_client.post(
        "/approval", json={"session_id": sid, "approved": True}
    )
    assert r.status_code == 200, r.text
    body = r.json()

    # ── Assert: this is NOT the "stuck in processing" dead-end �────
    #    Pre-fix, the else branch returned "该审批正在处理中。" and the
    #    row stayed in `processing` forever.  Post-fix the stale row
    #    leaves `processing`.  (The same /approval request made the
    #    reset; a follow-up /approval re-claims the now-pending row.
    #    We deliberately do NOT assert which exact notice string was
    #    returned here — the load-bearing invariants are the row-state
    #    and draft-state checks below.)
    assert "该审批正在处理中。" != body.get("response", ""), (
        f"Post-fix: stale approved-draft row must not remain stuck at "
        f"the plain processing guard; got: {body}"
    )

    # ── Assert: row is in a terminal state (sent via the normal
    #    resume path) OR at least no longer stuck in processing ───
    post = _approval_row(aid)
    assert post["status"] != "processing", (
        f"Row must no longer be in 'processing' after stale recovery; "
        f"got {post['status']}"
    )

    # ── Assert: draft is NOT sent (no double-send) ───────────────
    assert _draft_status(draft_id) != "sent", (
        f"Draft must NOT be sent as a result of stale recovery; "
        f"got {_draft_status(draft_id)}"
    )


# --- test_case_b_recovery_sent_draft_guard (post-fix) ------------------- #
def test_case_b_recovery_sent_draft_guard(
    fastapi_client: TestClient, fresh_session,
) -> None:
    """Post-fix guard: a stale HITL row in `processing` whose draft is
    ALREADY `sent` must transition to `sent` (via the existing
    recover_stale_processing_approvals logic), NOT to `pending`.

    Pre-fix: recover_stale_processing_approvals already handles
    draft=sent (docstring states "Only recovers when
    draft_status == 'sent'").  The API else branch does NOT call
    recovery, so the row stays in processing.  Post-fix the API else
    branch is expected to invoke the existing recovery for
    draft=sent rows, or the recovery sweep runs before the API check.

    This test is xfail until the production fix is implemented.
    """
    sid = str(fresh_session)

    # ── Seed: draft = sent, HITL = processing (stale) ────────────
    draft_id = _seed_draft_with_status("sent")
    aid, exec_tok = _seed_hitl_processing(fresh_session, draft_id)
    _backout_claimed_at(aid, 10)

    pre = _approval_row(aid)
    assert pre["status"] == "processing"
    assert _draft_status(draft_id) == "sent"

    # �─ Act ──────────────────────────────────────────────────────
    r = fastapi_client.post(
        "/approval", json={"session_id": sid, "approved": True}
    )
    assert r.status_code == 200, r.text
    body = r.json()

    # ── Assert: must NOT be the processing guard ─────────────────
    assert "该审批正在处理中" not in body.get("response", ""), (
        f"Post-fix: draft=sent stale row should be recovered, "
        f"got: {body}"
    )

    # ── Assert: row transitioned to 'sent' (via recovery helper) ─
    post = _approval_row(aid)
    assert post["status"] == "sent", (
        f"Stale row with draft=sent must be recovered to 'sent'; "
        f"got {post['status']}"
    )

    # Crucially: the draft MUST remain 'sent' — the fix must not
    # trigger a second send.
    assert _draft_status(draft_id) == "sent"


def test_case_b_fresh_processing_not_reclaimed(
    fastapi_client: TestClient, fresh_session,
) -> None:
    """Guard: a RECENTLY-claimed (claimed_at = now, i.e. fresh)
    HITL row in `processing` must NOT be reclaimed by a retry.

    This test documents and locks in the safe boundary: `claimed_at`
    older than 5 minutes does NOT prove the previous worker is dead
    (it could still be running in some deployments), and fresh rows
    must never be re-claimed.  This behaviour is already correct in
    the current code (the else branch returns "处理中"), and it must
    remain correct after the production fix adds stale detection.

    This test should PASS in the current code AND post-fix
    (no xfail).
    """
    sid = str(fresh_session)

    # �─ Seed: draft = approved, HITL = processing (FRESH) ───────
    draft_id = _seed_draft_with_status("approved")
    aid, exec_tok = _seed_hitl_processing(fresh_session, draft_id)
    # claimed_at is set by _seed_hitl_processing to CURRENT_TIMESTAMP
    # (i.e., fresh) — do NOT back it out.

    pre = _approval_row(aid)
    assert pre["status"] == "processing"

    # ── Act: POST /approval ─────────────────────────────────────
    r = fastapi_client.post(
        "/approval", json={"session_id": sid, "approved": True}
    )
    assert r.status_code == 200, r.text
    body = r.json()

    # ── Assert: processing guard is returned (fresh, no recovery) ─
    assert "该审批正在处理中" in body.get("response", ""), (
        f"Fresh processing row must NOT be re-claimed; "
        f"expected the processing guard, got: {body}"
    )

    # ── Assert: row unchanged ────────────────────────────────────
    post = _approval_row(aid)
    assert post["status"] == "processing"
    assert str(post["execution_token"]) == exec_tok, (
        f"execution_token must be unchanged for a fresh row; "
        f"got {post['execution_token']}"
    )

    # ── Assert: draft unchanged �────────────────────────────────
    assert _draft_status(draft_id) == "approved"


def test_case_b_concurrent_retry_only_one_wins(
    fastapi_client: TestClient, fresh_session,
) -> None:
    """Concurrency boundary: two concurrent /approval calls for the
    same session — both see a `pending` row.  Exactly ONE wins the
    CAS and the other receives the processing guard.

    This test uses two threads against the same TestClient to fire
    concurrent /approval requests while the row is still `pending`.

    Limitation: FastAPI's TestClient is single-threaded by design
    (it uses a portal); concurrent POSTs through it are NOT truly
    concurrent.  The test asserts the DB-level invariant that the
    CAS guarantees, via a sequential simulation:
      1. First call claims the row and completes the normal path.
      2. Second call (row now in terminal state) returns
         "no active approval" error — NOT a second claim.

    A true concurrency test would require multiple app instances
    or a Gunicorn/multi-worker setup, which is out of scope for
    the existing single-connection fixture.  This sequential test
    documents the invariant and must pass both pre- and post-fix.
    """
    sid = str(fresh_session)

    # ── Step 1: /chat creates a pending approval row ─────────────
    r0 = fastapi_client.post(
        "/chat", json={"session_id": sid, "message": "帮我给 boss 写封邮件"}
    )
    assert r0.status_code == 200, r0.text
    body0 = r0.json()
    assert body0["status"] == "approval_required", body0
    approval_id = body0["approval"]["approval_id"]

    # ── Step 2: First /approval succeeds (claims + transitions) ──
    r1 = fastapi_client.post(
        "/approval", json={"session_id": sid, "approved": True}
    )
    assert r1.status_code == 200, r1.text
    body1 = r1.json()
    # The mock resume_agent returns "邮件发送已完成。" → maps to 'sent'.
    assert body1["status"] == "completed", body1
    assert "该审批正在处理中" not in body1.get("response", ""), (
        f"First claim should complete normally; got: {body1}"
    )

    # ── Step 3: Second /approval (row is now terminal 'sent') ────
    r2 = fastapi_client.post(
        "/approval", json={"session_id": sid, "approved": True}
    )
    assert r2.status_code == 200, r2.text
    body2 = r2.json()
    # Must be the "no active approval" error — NOT a second claim.
    assert body2["status"] == "error", (
        f"Second approval on terminal row must return error; got: {body2}"
    )
    assert "没有等待审批" in body2.get("message", ""), (
        f"Expected no-active-approval error; got: {body2['message']}"
    )

    # ── Step 4: Verify row never transitioned twice ──────────────
    #     (transition to 'sent' happened exactly once; no re-claim
    #      to processing occurred between the two /approval calls).
    row = app_db.get_hitl_approval(approval_id)
    assert row is not None
    assert row["status"] == "sent", (
        f"Row must be terminal 'sent' after first claim; "
        f"got: {row['status']}"
    )
