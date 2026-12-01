"""
Real-PostgreSQL tests for the HITL approval data-access layer.

Why real PG (not mocks): Phase 1's core promise is that concurrent
claims via the CAS update are safe. Mock-based CAS would claim
"concurrency-safe" without evidence, which the reviewed design
explicitly refused.

Each test opens its own psycopg connection via db.get_connection(),
so parallelism semantics match production (multiple uvicorn workers
= independent connections against the same DB).

Isolation: each test creates its own session row + approval row and
deletes them in teardown. No TRUNCATE, no DROP, no shared fixtures.

If the DB is unreachable / the table is missing, the suite skips with
a reason instead of erroring.
"""

import os
import threading
import uuid

import pytest

from app import db
from app.db import (
    claim_hitl_approval,
    create_hitl_approval,
    expire_pending_hitl_approvals,
    get_connection,
    get_hitl_approval,
    transition_hitl_approval,
)


def _db_available() -> bool:
    """Non-invasive probe: can we reach the DB and does the table
    exist? Used to skip cleanly when the suite runs on a machine
    without local PG.
    """
    try:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT to_regclass('hitl_approvals') IS NOT NULL"
            )
            return bool(cur.fetchone()[0])
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _db_available(),
    reason="PostgreSQL with hitl_approvals not available",
)


@pytest.fixture
def session_id():
    """Create a real session row (satisfies the FK), yield its id,
    then clean up approval rows + the session.
    """
    sid = uuid.uuid4()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO sessions (id) VALUES (%s)", (sid,)
        )
    yield sid
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM hitl_approvals WHERE session_id = %s", (sid,)
        )
        cur.execute("DELETE FROM sessions WHERE id = %s", (sid,))


def _pending(session_id, draft_id=None):
    return create_hitl_approval(
        session_id=session_id,
        payload={"test": True, "draft_id": draft_id or "d-1"},
        draft_id=draft_id,
    )


# ------------------------------------------------------------------
# 1) Happy path
# ------------------------------------------------------------------

def test_full_lifecycle_pending_processing_sent(session_id):
    row = _pending(session_id)
    assert row["status"] == "pending"
    assert row["execution_token"] is None  # not yet claimed

    claimed = claim_hitl_approval(row["approval_id"])
    assert claimed is not None
    assert claimed["status"] == "processing"
    assert claimed["execution_token"] is not None
    assert claimed["claimed_at"] is not None

    sent = transition_hitl_approval(
        claimed["approval_id"],
        expected_status="processing",
        new_status="sent",
        execution_token=claimed["execution_token"],
    )
    assert sent is not None
    assert sent["status"] == "sent"
    assert sent["completed_at"] is not None


# ------------------------------------------------------------------
# 2) Illegal transitions are rejected BEFORE hitting the DB
# ------------------------------------------------------------------

def test_illegal_pending_to_sent_raises(session_id):
    row = _pending(session_id)
    with pytest.raises(ValueError, match="Invalid HITL transition"):
        transition_hitl_approval(row["approval_id"], "pending", "sent")
    # Row must remain pending (no DB write happened)
    assert get_hitl_approval(row["approval_id"])["status"] == "pending"


def test_processing_to_sent_requires_token(session_id):
    row = _pending(session_id)
    claimed = claim_hitl_approval(row["approval_id"])
    with pytest.raises(ValueError, match="execution_token"):
        transition_hitl_approval(
            claimed["approval_id"], "processing", "sent",
            execution_token=None,
        )
    assert get_hitl_approval(claimed["approval_id"])["status"] == "processing"


def test_terminal_statuses_have_no_outbound_transition(session_id):
    row = _pending(session_id)
    rejected = transition_hitl_approval(row["approval_id"], "pending", "rejected")
    assert rejected is not None
    assert rejected["status"] == "rejected"
    with pytest.raises(ValueError):
        transition_hitl_approval(rejected["approval_id"], "rejected", "pending")
    with pytest.raises(ValueError):
        transition_hitl_approval(rejected["approval_id"], "rejected", "processing")


# ------------------------------------------------------------------
# 3) Concurrency: multiple independent connections
# ------------------------------------------------------------------

def test_concurrent_claim_only_one_wins(session_id):
    """Two threads, two independent psycopg connections race to claim
    the SAME pending row. Exactly one succeeds; the other gets None.
    """
    row = _pending(session_id)
    aid = row["approval_id"]
    results: list = [None, None]
    errors: list = []

    def worker(idx):
        # Each worker builds its own connection inside the function,
        # matching production where separate requests use separate
        # psycopg.connect() calls.
        try:
            results[idx] = claim_hitl_approval(aid)
        except Exception as exc:  # pragma: no cover - diagnostic
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(0,))
    t2 = threading.Thread(target=worker, args=(1,))
    t1.start(); t2.start(); t1.join(); t2.join()

    assert not errors, f"unexpected errors: {errors}"
    winners = [r for r in results if r is not None]
    assert len(winners) == 1, f"expected exactly one winner, got: {results}"
    assert winners[0]["status"] == "processing"
    # The row is still exactly processing (not double-updated)
    assert get_hitl_approval(aid)["status"] == "processing"


def test_single_claim_is_not_double_processed(session_id):
    """After a successful claim, a second claim on the same row must
    return None (row no longer pending)."""
    row = _pending(session_id)
    aid = row["approval_id"]
    first = claim_hitl_approval(aid)
    assert first is not None and first["status"] == "processing"
    second = claim_hitl_approval(aid)
    assert second is None


# ------------------------------------------------------------------
# 4) Failure / soft-fail paths
# ------------------------------------------------------------------

def test_claim_missing_row_returns_none(session_id):
    assert claim_hitl_approval(uuid.uuid4()) is None


def test_transition_missing_row_returns_none(session_id):
    row = _pending(session_id)
    claimed = claim_hitl_approval(row["approval_id"])
    # Simulate row vanishing mid-flight (e.g. session deleted -> CASCADE)
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM hitl_approvals WHERE approval_id = %s",
            (row["approval_id"],),
        )
    result = transition_hitl_approval(
        row["approval_id"], "processing", "sent",
        execution_token=claimed["execution_token"],
    )
    assert result is None


def test_system_fault_is_failed_not_rejected(session_id):
    """A send transient (MCP timeout) must be recorded as `failed`
    with a reason, never conflated with the user `rejected`.
    """
    row = _pending(session_id)
    claimed = claim_hitl_approval(row["approval_id"])
    result = transition_hitl_approval(
        claimed["approval_id"], "processing", "failed",
        execution_token=claimed["execution_token"],
        failure_reason="mcp_send_timeout",
    )
    assert result is not None
    assert result["status"] == "failed"
    assert result["failure_reason"] == "mcp_send_timeout"
    assert result != "rejected"  # explicit guard against conflation


# ------------------------------------------------------------------
# 5) Expiration
# ------------------------------------------------------------------

def test_expired_pending_row_cannot_be_claimed(session_id):
    row = _pending(session_id)
    aid = row["approval_id"]
    # Force the row past its expiry
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE hitl_approvals "
            "SET expires_at = CURRENT_TIMESTAMP - INTERVAL '1 minute' "
            "WHERE approval_id = %s",
            (aid,),
        )
    assert claim_hitl_approval(aid) is None  # expires_at > now() fails
    # The sweeper then closes the loop
    expired = expire_pending_hitl_approvals()
    assert aid in list(expired)
    assert get_hitl_approval(aid)["status"] == "expired"


def test_expire_only_touches_pending_expired_rows(session_id):
    # A row already in a terminal state must NOT be re-expired
    row = _pending(session_id)
    aid = row["approval_id"]
    rejected = transition_hitl_approval(aid, "pending", "rejected")
    assert rejected["status"] == "rejected"
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE hitl_approvals "
            "SET expires_at = CURRENT_TIMESTAMP - INTERVAL '1 minute' "
            "WHERE approval_id = %s",
            (aid,),
        )
    expired = expire_pending_hitl_approvals()
    assert aid not in list(expired)
    assert get_hitl_approval(aid)["status"] == "rejected"
