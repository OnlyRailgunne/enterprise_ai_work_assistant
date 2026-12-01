"""Tests for app.db.recover_stale_processing_approvals (Finding #1).

Each test seeds real PostgreSQL rows in hitl_approvals + email_drafts,
backs out the claimed_at to make the row "stale", runs the recovery
function, and verifies the DB state matches expectations.
"""
from __future__ import annotations

import uuid
from datetime import timedelta

import pytest
import psycopg

from app import db as app_db


# ============================================================================
# DB probe
# ============================================================================

def _db_ok() -> bool:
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
    not _db_ok(), reason="PG not reachable or table missing"
)


# ============================================================================
# Helpers
# ============================================================================

def _seed_session() -> uuid.UUID:
    sid = uuid.uuid4()
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO sessions (id) VALUES (%s)", (sid,))
    return sid


def _cleanup_session(sid: uuid.UUID, extra_draft_ids: list[str] | None = None) -> None:
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM hitl_approvals WHERE session_id = %s", (sid,)
        )
        cur.execute("DELETE FROM sessions WHERE id = %s", (sid,))
        for did in (extra_draft_ids or []):
            cur.execute("DELETE FROM email_drafts WHERE id = %s", (did,))


def _seed_sent_draft() -> str:
    """Create a real email_drafts row already in 'sent' status.
    Uses recipient_id=1 (assumed to exist in test DB)."""
    draft_id = uuid.uuid4()
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO email_drafts (id, recipient_id, subject, body, status)
            VALUES (%s, 1, 'test', 'test', 'sent')
            """,
            (draft_id,),
        )
    return str(draft_id)


def _seed_draft_with_status(status: str) -> str:
    """Seed an email_drafts row in the given status (draft/approved)."""
    draft_id = uuid.uuid4()
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO email_drafts (id, recipient_id, subject, body, status) "
            "VALUES (%s, 1, 'test', 'test', %s)",
            (draft_id, status),
        )
    return str(draft_id)


def _make_stale_processing(
    session_id: uuid.UUID,
    draft_id: str | None,
    age_minutes: int = 10,
) -> dict:
    """Create a pending approval, claim it, then back out claimed_at."""
    row = app_db.create_hitl_approval(
        session_id, {"n": 1}, draft_id=draft_id
    )
    aid = row["approval_id"]
    claimed = app_db.claim_hitl_approval(aid)
    assert claimed is not None, "claim failed"
    # Back out claimed_at to simulate stale.
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE hitl_approvals SET claimed_at = "
            "CURRENT_TIMESTAMP - make_interval(mins => %s) "
            "WHERE approval_id = %s",
            (age_minutes, aid),
        )
    return claimed


def _get_hitl_status(approval_id) -> str | None:
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status FROM hitl_approvals WHERE approval_id = %s",
            (approval_id,),
        )
        row = cur.fetchone()
    return row[0] if row else None


def _get_draft_status(draft_id: str) -> str | None:
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status FROM email_drafts WHERE id = %s",
            (draft_id,),
        )
        row = cur.fetchone()
    return row[0] if row else None


def _get_exec_token(approval_id):
    with app_db.get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT execution_token FROM hitl_approvals "
            "WHERE approval_id = %s",
            (approval_id,),
        )
        row = cur.fetchone()
    return row[0] if row else None


# ============================================================================
# Tests
# ============================================================================

def test_recover_sent_draft_to_hitl_sent():
    """The happy path: draft sent → HITL transition processing→sent."""
    sid = _seed_session()
    try:
        did = _seed_sent_draft()
        stale = _make_stale_processing(sid, did)
        aid = stale["approval_id"]
        assert _get_hitl_status(aid) == "processing"

        results = app_db.recover_stale_processing_approvals(max_age_minutes=5)

        match = [r for r in results if r["approval_id"] == str(aid)]
        assert len(match) == 1
        assert match[0]["recovered"] is True
        assert _get_hitl_status(aid) == "sent"
    finally:
        _cleanup_session(sid)


def test_no_recovery_when_draft_approved():
    """draft status=approved → HITL stays processing."""
    sid = _seed_session()
    try:
        did = _seed_draft_with_status("approved")
        stale = _make_stale_processing(sid, did)
        aid = stale["approval_id"]
        assert _get_hitl_status(aid) == "processing"

        results = app_db.recover_stale_processing_approvals(max_age_minutes=5)

        match = [r for r in results if r["approval_id"] == str(aid)]
        assert len(match) == 1
        assert match[0]["recovered"] is False
        assert _get_hitl_status(aid) == "processing"
    finally:
        _cleanup_session(sid)


def test_no_recovery_when_draft_still_draft():
    """draft status=draft → HITL stays processing."""
    sid = _seed_session()
    try:
        did = _seed_draft_with_status("draft")
        stale = _make_stale_processing(sid, did)
        aid = stale["approval_id"]

        results = app_db.recover_stale_processing_approvals(max_age_minutes=5)

        match = [r for r in results if r["approval_id"] == str(aid)]
        assert len(match) == 1
        assert match[0]["recovered"] is False
        assert _get_hitl_status(aid) == "processing"
    finally:
        _cleanup_session(sid)


def test_no_recovery_when_draft_missing():
    """Valid UUID draft_id but no matching email_drafts row."""
    sid = _seed_session()
    try:
        missing_uuid = str(uuid.uuid4())
        stale = _make_stale_processing(sid, missing_uuid)
        aid = stale["approval_id"]

        results = app_db.recover_stale_processing_approvals(max_age_minutes=5)

        match = [r for r in results if r["approval_id"] == str(aid)]
        assert len(match) == 1
        assert match[0]["recovered"] is False
        assert "missing" in match[0]["reason"]
        assert _get_hitl_status(aid) == "processing"
    finally:
        _cleanup_session(sid)


def test_skip_placeholder_draft_id():
    """Placeholder draft_id (non-UUID) → no draft query, stays processing."""
    sid = _seed_session()
    try:
        placeholder = f"draft-{uuid.uuid4().hex[:12]}"
        stale = _make_stale_processing(sid, placeholder)
        aid = stale["approval_id"]

        results = app_db.recover_stale_processing_approvals(max_age_minutes=5)

        match = [r for r in results if r["approval_id"] == str(aid)]
        assert len(match) == 1
        assert match[0]["recovered"] is False
        assert "placeholder" in match[0]["reason"]
        assert _get_hitl_status(aid) == "processing"
    finally:
        _cleanup_session(sid)


def test_not_stale_yet_no_recovery():
    """Row claimed 1 minute ago (threshold 5 min) → not stale, no action."""
    sid = _seed_session()
    try:
        did = _seed_sent_draft()
        row = app_db.create_hitl_approval(sid, {"n": 1}, draft_id=did)
        aid = row["approval_id"]
        claimed = app_db.claim_hitl_approval(aid)
        assert claimed is not None

        # claimed_at is now (just seconds ago) → NOT stale at 5-min threshold
        results = app_db.recover_stale_processing_approvals(max_age_minutes=5)

        match = [r for r in results if r["approval_id"] == str(aid)]
        assert match == [], f"should NOT be stale: {match}"
        assert _get_hitl_status(aid) == "processing"
    finally:
        _cleanup_session(sid)


def test_no_recovery_when_execution_token_mismatch():
    """CAS: if execution_token is NULL (should not happen per Phase 2
    design, but tests edge), the CAS `WHERE execution_token = %s`
    with NULL will NOT match (PG: NULL = NULL is not TRUE). No update."""
    sid = _seed_session()
    try:
        did = _seed_sent_draft()
        stale = _make_stale_processing(sid, did)
        aid = stale["approval_id"]
        # Simulate a row that somehow lost its token (defensive test).
        with app_db.get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE hitl_approvals SET execution_token = NULL "
                "WHERE approval_id = %s",
                (aid,),
            )

        results = app_db.recover_stale_processing_approvals(max_age_minutes=5)

        match = [r for r in results if r["approval_id"] == str(aid)]
        assert len(match) == 1
        assert match[0]["recovered"] is False
        assert _get_hitl_status(aid) == "processing"
    finally:
        _cleanup_session(sid, extra_draft_ids=[did])


def test_recovery_is_idempotent():
    """Running recovery twice: the second run is a no-op."""
    sid = _seed_session()
    try:
        did = _seed_sent_draft()
        stale = _make_stale_processing(sid, did)
        aid = stale["approval_id"]

        results1 = app_db.recover_stale_processing_approvals(max_age_minutes=5)
        match1 = [r for r in results1 if r["approval_id"] == str(aid)]
        assert len(match1) == 1
        assert match1[0]["recovered"] is True
        assert _get_hitl_status(aid) == "sent"

        # Second run: row is now 'sent' → no stale processing match.
        results2 = app_db.recover_stale_processing_approvals(max_age_minutes=5)
        match2 = [r for r in results2 if r["approval_id"] == str(aid)]
        assert match2 == [], f"second run should find nothing: {match2}"
        assert _get_hitl_status(aid) == "sent"  # unchanged
    finally:
        _cleanup_session(sid)


def test_db_error_handling(monkeypatch):
    """Simulate a DB exception during draft lookup → diagnostic, no crash."""
    sid = _seed_session()
    try:
        did = str(uuid.uuid4())  # valid UUID, no real row exists
        stale = _make_stale_processing(sid, did)
        aid = stale["approval_id"]

        import psycopg as _psycopg
        real_connect = _psycopg.connect
        call_count = [0]

        class BrokenCursor:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def execute(self, *a, **kw):
                raise _psycopg.OperationalError("simulated DB drop")
            def fetchone(self):
                return None
            def fetchall(self):
                return []

        class BrokenConn:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def cursor(self):
                return BrokenCursor()

        def fake_connect(url=None):
            call_count[0] += 1
            if call_count[0] == 1:
                return real_connect(app_db.DATABASE_URL)
            return BrokenConn()

        monkeypatch.setattr(app_db, "get_connection", fake_connect)

        results = app_db.recover_stale_processing_approvals(
            max_age_minutes=5
        )
        match = [r for r in results if r["approval_id"] == str(aid)]
        assert len(match) == 1
        assert match[0]["recovered"] is False
        assert "DB error" in match[0]["reason"]
    finally:
        # Undo monkeypatch before real DB cleanup.
        monkeypatch.undo()
        _cleanup_session(sid)


# ============================================================================
# Case B — crash after approve_email_draft but before send_email_draft
# ============================================================================

def test_case_b_crash_after_approve_before_send_retries_to_pending():
    """Case B: ``email_drafts.status = 'approved'`` while
    ``hitl_approvals.status = 'processing'``.

    Simulates the exact crash window where ``approve_email_draft`` has
    committed (transitioning the draft row ``draft → approved``) but
    ``send_email_draft`` has NOT yet run.

    Semantics now covered:

      1.  ``recover_stale_processing_approvals()`` sees
          ``draft_status='approved'`` which is NOT ``'sent'``, so it
          must NOT mark the approval row ``sent``.  It reports the row
          without claiming a recovery.

      2.  ``recover_stale_processing_approval()`` (the single-row stale
          reset used by the API retry path) moves the stale row back to
          ``'pending'`` and rotates ``execution_token``, so a fresh
          claim can safely re-run the approval without resending.
    """
    sid = _seed_session()
    try:
        # 1. Seed draft in 'approved' state (crash happened AFTER approve).
        did = _seed_draft_with_status("approved")

        # 2. Create a pending HITL approval and claim it → processing.
        #    _make_stale_processing already backs out claimed_at by 10 min.
        stale = _make_stale_processing(sid, did, age_minutes=10)
        aid = stale["approval_id"]

        assert _get_hitl_status(aid) == "processing", (
            "setup precondition failed: expected processing"
        )

        # 3. Run the stale-processing recovery scan.
        results = app_db.recover_stale_processing_approvals(max_age_minutes=5)
        match = [r for r in results if r["approval_id"] == str(aid)]

        # 4. The row IS in the scan results (it's a stale processing row)…
        assert len(match) == 1, (
            f"expected exactly one scan hit for {aid}, got: {results}"
        )

        # 5. …but it was NOT recovered because the draft is 'approved',
        #    not 'sent'.  This is correct: the function must never flip
        #    to 'sent' without confirming the draft is actually sent.
        assert match[0]["recovered"] is False, (
            f"recover() must NOT claim a win when draft=approved: {match[0]}"
        )
        assert "approved" in match[0]["reason"], (
            f"diagnostic reason should mention 'approved'; got: {match[0]['reason']}"
        )

        # 6. The batch sent-sweep must leave the unsent row in processing,
        #    because only a single-row stale reset can verify and rotate
        #    the execution_token for the API retry path.
        assert _get_hitl_status(aid) == "processing", (
            "sent-sweep must not move unsent Case B row out of processing"
        )
        old_token = _get_exec_token(aid)

        # 7. The API stale-retry path resets the single malformed row to
        #    pending and rotates the token, while preserving the not-sent
        #    draft so a fresh claim can re-run rather than assume sent.
        reset = app_db.recover_stale_processing_approval(aid, max_age_minutes=5)
        assert reset is not None, "stale Case B row should reset to pending"
        assert reset["status"] == "pending"
        assert reset["claimed_at"] is None
        assert reset["completed_at"] is None
        new_token = _get_exec_token(aid)
        assert new_token is not None
        assert new_token != old_token, "stale reset must rotate execution_token"
        assert _get_hitl_status(aid) == "pending"
        assert _get_draft_status(did) == "approved"
    finally:
        _cleanup_session(sid)