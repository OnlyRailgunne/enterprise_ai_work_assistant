import os
import uuid
from collections.abc import Mapping
from datetime import date, datetime

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb


load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


def get_connection():
    return psycopg.connect(DATABASE_URL)


def session_exists(session_id):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT 1
                FROM sessions
                WHERE id = %s
                """,
                (session_id,),
            )

            return cursor.fetchone() is not None


def create_session(session_id):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO sessions (id)
                VALUES (%s)
                """,
                (session_id,),
            )


def save_message(session_id, role, content):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO messages (
                    id,
                    session_id,
                    role,
                    content
                )
                VALUES (%s, %s, %s, %s)
                """,
                (
                    uuid.uuid4(),
                    session_id,
                    role,
                    content,
                ),
            )


def get_messages(session_id):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT role, content
                FROM messages
                WHERE session_id = %s
                ORDER BY created_at ASC
                """,
                (session_id,),
            )

            return cursor.fetchall()


def save_document(filename, content):
    document_id = uuid.uuid4()

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO documents (
                    id,
                    filename,
                    content
                )
                VALUES (%s, %s, %s)
                """,
                (
                    document_id,
                    filename,
                    content,
                ),
            )

    return document_id


def save_chunk(document_id, content, embedding):
    chunk_id = uuid.uuid4()

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO chunks (
                    id,
                    document_id,
                    content,
                    embedding
                )
                VALUES (%s, %s, %s, %s)
                """,
                (
                    chunk_id,
                    document_id,
                    content,
                    embedding.tolist(),
                ),
            )

    return chunk_id


def search_chunks(query_embedding, limit=3):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    documents.filename,
                    chunks.content,
                    chunks.embedding <=> %s::vector AS distance
                FROM chunks
                JOIN documents
                    ON chunks.document_id = documents.id
                ORDER BY distance ASC
                LIMIT %s
                """,
                (
                    query_embedding.tolist(),
                    limit,
                ),
            )

            return cursor.fetchall()


# ==================================================================
# HITL Approvals -- durable approval state for the human-in-the-loop
# loop.
#
# Phase 1 adds ONLY the data-access layer. It is NOT yet wired into
# app/api/chat.py, app/agent/service.py, or app/agent/email_agent.py.
#
# Status machine (enforced by the SQL CHECK constraint for the value
# domain, AND by _ALLOWED_HITL_TRANSITIONS below for the state edges):
#   pending    -> processing | rejected | expired
#   processing -> sent | failed | rejected
#   sent / rejected / failed / expired  -> (terminal)
#
# Semantics (intentional, desde design review):
#   - rejected = the user explicitly declined (business outcome).
#   - failed   = a system fault (MCP send error / timeout / DB error).
#     NEVER use `rejected` for a fault.
#   - failed -> pending is NOT allowed; a retry must create a new
#     approval record (safety: avoids re-sending the same email).
# ==================================================================


def _hitl_row_to_dict(cursor, row) -> dict | None:
    """Map a psycopg row to a dict using the cursor's column names."""
    if row is None:
        return None
    columns = [col.name for col in cursor.description]
    return dict(zip(columns, row))


def create_hitl_approval(session_id, payload, draft_id=None,
                         expires_in_minutes=30) -> dict:
    """Insert one pending approval and return it as a dict."""
    if expires_in_minutes <= 0:
        raise ValueError("expires_in_minutes must be a positive number")

    approval_id = uuid.uuid4()
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO hitl_approvals (
                    approval_id, session_id, draft_id, status,
                    payload, expires_at
                )
                VALUES (
                    %s, %s, %s, 'pending', %s,
                    CURRENT_TIMESTAMP + make_interval(mins => %s)
                )
                RETURNING *
                """,
                (
                    approval_id,
                    session_id,
                    draft_id,
                    Jsonb(payload),
                    expires_in_minutes,
                ),
            )
            return _hitl_row_to_dict(cursor, cursor.fetchone())


def get_hitl_approval(approval_id) -> dict | None:
    """Return one approval by id, or None if it does not exist."""
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM hitl_approvals
                WHERE approval_id = %s
                """,
                (approval_id,),
            )
            return _hitl_row_to_dict(cursor, cursor.fetchone())


def create_task_hitl_approval(
    *,
    session_id,
    request_id,
    requester_id,
    payload,
) -> dict:
    """Persist an idempotent task approval request."""
    session_id = uuid.UUID(str(session_id))
    request_id = uuid.UUID(str(request_id))
    approval_id = uuid.uuid4()
    try:
        with get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM hitl_approvals
                WHERE request_id = %s
                """,
                (request_id,),
            )
            existing = _hitl_row_to_dict(cursor, cursor.fetchone())
            if existing is not None:
                if (
                    existing.get("session_id") != session_id
                    or existing.get("requested_by") != requester_id
                    or existing.get("payload") != payload
                ):
                    raise TaskPersistenceError(
                        "idempotency_conflict",
                        "request_id was reused for a different task approval",
                    )
                return existing

            cursor.execute(
                """
                INSERT INTO hitl_approvals (
                    approval_id, session_id, status, payload,
                    request_id, requested_by, recovery_state, expires_at
                )
                VALUES (
                    %s, %s, 'pending', %s, %s, %s, 'normal',
                    CURRENT_TIMESTAMP + INTERVAL '30 minutes'
                )
                RETURNING *
                """,
                (
                    approval_id,
                    session_id,
                    Jsonb(payload),
                    request_id,
                    requester_id,
                ),
            )
            return _hitl_row_to_dict(cursor, cursor.fetchone())
    except psycopg.errors.UniqueViolation as error:
        constraint = getattr(error.diag, "constraint_name", None)
        if constraint == "uq_hitl_approvals_request_id":
            with get_connection() as connection, connection.cursor() as cursor:
                cursor.execute(
                    "SELECT * FROM hitl_approvals WHERE request_id = %s",
                    (request_id,),
                )
                existing = _hitl_row_to_dict(cursor, cursor.fetchone())
            if (
                existing is not None
                and existing.get("session_id") == session_id
                and existing.get("requested_by") == requester_id
                and existing.get("payload") == payload
            ):
                return existing
            raise TaskPersistenceError(
                "idempotency_conflict",
                "request_id was reused for a different task approval",
            ) from error
        if constraint == "uq_hitl_approvals_one_active_per_session":
            raise TaskPersistenceError(
                "active_approval_exists",
                "This session already has an active approval.",
            ) from error
        raise


def expire_task_approval(approval_id, *, execution_token=None) -> dict | None:
    """Expire a pending approval or a recovered stale processing approval."""
    with get_connection() as connection, connection.cursor() as cursor:
        if execution_token is None:
            cursor.execute(
                """
                UPDATE hitl_approvals
                SET status = 'expired',
                    updated_at = CURRENT_TIMESTAMP,
                    completed_at = CURRENT_TIMESTAMP
                WHERE approval_id = %s
                  AND status = 'pending'
                  AND expires_at <= CURRENT_TIMESTAMP
                RETURNING *
                """,
                (approval_id,),
            )
        else:
            cursor.execute(
                """
                UPDATE hitl_approvals
                SET status = 'expired',
                    recovery_state = 'normal',
                    updated_at = CURRENT_TIMESTAMP,
                    completed_at = CURRENT_TIMESTAMP
                WHERE approval_id = %s
                  AND status = 'processing'
                  AND execution_token = %s
                  AND expires_at <= CURRENT_TIMESTAMP
                RETURNING *
                """,
                (approval_id, execution_token),
            )
        return _hitl_row_to_dict(cursor, cursor.fetchone())


def claim_task_approval(
    approval_id,
    *,
    allow_stale_recovery: bool = False,
    max_age_minutes: int = 5,
) -> dict | None:
    """Claim a task approval and fence any previous execution token."""
    execution_token = uuid.uuid4()
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE hitl_approvals
            SET status = 'processing',
                execution_token = %s,
                claimed_at = CURRENT_TIMESTAMP,
                recovery_state = 'normal',
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND expires_at > CURRENT_TIMESTAMP
              AND (
                    status = 'pending'
                    OR (
                        %s
                        AND status = 'processing'
                        AND claimed_at < CURRENT_TIMESTAMP
                            - make_interval(mins => %s)
                    )
              )
            RETURNING *
            """,
            (
                execution_token,
                approval_id,
                allow_stale_recovery,
                max_age_minutes,
            ),
        )
        return _hitl_row_to_dict(cursor, cursor.fetchone())


def reject_task_approval(approval_id, *, approver_id) -> dict | None:
    """CAS a task approval to rejected without applying its operation."""
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE hitl_approvals
            SET status = 'rejected',
                decision = 'reject',
                decided_by = %s,
                decided_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP,
                completed_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'pending'
              AND expires_at > CURRENT_TIMESTAMP
            RETURNING *
            """,
            (approver_id, approval_id),
        )
        return _hitl_row_to_dict(cursor, cursor.fetchone())


def fail_task_approval(
    approval_id,
    *,
    execution_token,
    approver_id,
    failure_reason,
) -> dict | None:
    """CAS a claimed task approval to failed after a definitive error."""
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE hitl_approvals
            SET status = 'failed',
                decision = 'approve',
                decided_by = %s,
                decided_at = CURRENT_TIMESTAMP,
                failure_reason = %s,
                recovery_state = 'normal',
                updated_at = CURRENT_TIMESTAMP,
                completed_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'processing'
              AND execution_token = %s
            RETURNING *
            """,
            (approver_id, failure_reason, approval_id, execution_token),
        )
        return _hitl_row_to_dict(cursor, cursor.fetchone())


def mark_task_approval_recovery_required(
    approval_id,
    *,
    execution_token,
    failure_reason,
) -> dict | None:
    """Keep ambiguous executions processing and require a recovery check."""
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE hitl_approvals
            SET recovery_state = 'recovery_required',
                failure_reason = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'processing'
              AND execution_token = %s
            RETURNING *
            """,
            (failure_reason, approval_id, execution_token),
        )
        return _hitl_row_to_dict(cursor, cursor.fetchone())


def get_task_operation_by_approval(approval_id) -> dict | None:
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT operation_id, request_id, result
            FROM task_operations
            WHERE approval_id = %s
            """,
            (approval_id,),
        )
        row = cursor.fetchone()
    if row is None:
        return None
    return {
        "operation_id": str(row[0]),
        "request_id": str(row[1]),
        "result": row[2],
    }


def claim_hitl_approval(approval_id) -> dict | None:
    """
    Atomically claim an unexpired pending approval
    (pending -> processing).

    Returns the claimed record (status='processing', execution_token
    set) or None if the approval does not exist, was already claimed,
    or is expired.
    """
    execution_token = uuid.uuid4()
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE hitl_approvals
                SET status = 'processing',
                    execution_token = %s,
                    claimed_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE approval_id = %s
                  AND status = 'pending'
                  AND expires_at > CURRENT_TIMESTAMP
                RETURNING *
                """,
                (execution_token, approval_id),
            )
            return _hitl_row_to_dict(cursor, cursor.fetchone())


# Whitelist of legal state edges. The SQL CHECK covers *value domain*;
# this covers *state machine*. Anything not listed here is refused
# before the DB is touched.
_ALLOWED_HITL_TRANSITIONS = {
    ("pending", "processing"),
    ("pending", "rejected"),
    ("pending", "expired"),
    ("processing", "sent"),
    ("processing", "failed"),
    ("processing", "rejected"),
    # Stale-recovery edge: a `processing` row whose execution is provably
    # safe to re-claim (draft not yet sent + token CAS + claimed_at gate)
    # may be reset to `pending` so a fresh claim can re-run it.  This is
    # used ONLY by recover_stale_processing_approval (below), which
    # performs its own token/stale/draft-state guards before the reset.
    ("processing", "pending"),
}


def transition_hitl_approval(
    approval_id,
    expected_status: str,
    new_status: str,
    execution_token=None,
    failure_reason=None,
) -> dict | None:
    """
    CAS-style transition. Succeeds only if the row is currently in
    `expected_status` AND (for `processing` edges) the provided
    execution_token matches the stored one.

    Returns the updated record, or None when the row did not match
    (already transitioned elsewhere / not found).

    Raises ValueError BEFORE touching the DB when the transition is not
    in _ALLOWED_HITL_TRANSITIONS, or a `processing` edge lacks its
    execution_token.
    """
    if (expected_status, new_status) not in _ALLOWED_HITL_TRANSITIONS:
        raise ValueError(
            f"Invalid HITL transition: {expected_status} -> {new_status}"
        )
    if expected_status == "processing" and execution_token is None:
        raise ValueError(
            "execution_token is required for processing transitions"
        )

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE hitl_approvals
                SET status = %s,
                    failure_reason = %s,
                    updated_at = CURRENT_TIMESTAMP,
                    completed_at = CURRENT_TIMESTAMP
                WHERE approval_id = %s
                  AND status = %s
                  AND (
                      %s::uuid IS NULL
                      OR execution_token = %s::uuid
                  )
                RETURNING *
                """,
                (
                    new_status,
                    failure_reason,
                    approval_id,
                    expected_status,
                    execution_token,
                    execution_token,
                ),
            )
            return _hitl_row_to_dict(cursor, cursor.fetchone())


def expire_pending_hitl_approvals() -> list:
    """
    Mark every `pending` approval whose `expires_at <= now()` as
    `expired`. Returns the list of expired approval_ids.
    """
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE hitl_approvals
                SET status = 'expired',
                    updated_at = CURRENT_TIMESTAMP,
                    completed_at = CURRENT_TIMESTAMP
                WHERE status = 'pending'
                  AND expires_at <= CURRENT_TIMESTAMP
                RETURNING approval_id
                """,
            )
            return [row[0] for row in cursor.fetchall()]


def get_active_approval_for_session(session_id) -> dict | None:
    """Return the latest approval that is still active (pending or
    processing) for a given session, or None when no active approval
    exists (all terminal / never created).

    Used by chat.py /approval to find the row to attempt a CAS claim
    on. Phase 2 (API wiring) may only act on rows in one of the two
    active statuses; terminal rows are returned to the caller as the
    "no waiting approval" case with no DB action.
    """
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT *
                FROM hitl_approvals
                WHERE session_id = %s
                  AND status IN ('pending', 'processing')
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (session_id,),
            )
            return _hitl_row_to_dict(cursor, cursor.fetchone())


# ==================================================================
# Stale processing recovery (Finding #1 — deterministic sent-only)
#
# Scans hitl_approvals rows stuck in 'processing' past a configurable
# threshold. If the corresponding email_drafts row is status='sent',
# the HITL status is safely recovered to 'sent' via CAS. All other
# draft states (approved / draft / missing / placeholder / DB error)
# produce a diagnostic entry but DO NOT modify the HITL row.
#
# CAS guarantees:
#   - Only affects rows still in 'processing' with the SAME
#     execution_token (prevents overwriting a concurrent re-claim).
#   - The stale condition (claimed_at < threshold) is re-checked at
#     UPDATE time (prevents racing a still-running execution).
#   - Idempotent: once transitioned to 'sent', subsequent sweeps find
#     no matching row (status != 'processing' no longer matches).
# ==================================================================


def _is_valid_uuid(value: str | None) -> bool:
    """True if value parses as a UUID; False for None / placeholder."""
    if not value:
        return False
    try:
        uuid.UUID(value)
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def recover_stale_processing_approvals(
    max_age_minutes: int = 5,
) -> list[dict]:
    """
    Recover stale processing approvals whose email draft is confirmed
    sent.

    Returns a list of diagnostic dicts:
        {
            "approval_id": uuid,
            "draft_id": str | None,
            "draft_status": str | None,
            "recovered": bool,       # True only when CAS succeeded
            "reason": str,
        }

    Only (processing -> sent) is performed, and ONLY when:
      1. The approval row is still 'processing'.
      2. Its claimed_at is older than max_age_minutes.
      3. execution_token matches (CAS safety).
      4. The email_drafts row for draft_id exists and status='sent'.

    No auto-resend. No auto-failed. Placeholder/invalid draft_ids
    are skipped entirely (no draft query).
    """
    results: list[dict] = []

    # Step 1: read stale processing rows.
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT approval_id, draft_id, execution_token, claimed_at
            FROM hitl_approvals
            WHERE status = 'processing'
              AND claimed_at < CURRENT_TIMESTAMP
                  - make_interval(mins => %s)
            """,
            (max_age_minutes,),
        )
        stale_rows = cur.fetchall()

    if not stale_rows:
        return results

    # Step 2: for each row, determine if safe to recover.
    with get_connection() as conn, conn.cursor() as cur:
        for approval_id, draft_id, exec_token, claimed_at in stale_rows:
            aid = str(approval_id)

            # Placeholder / non-UUID draft_id: skip entirely.
            if not _is_valid_uuid(draft_id):
                results.append({
                    "approval_id": aid,
                    "draft_id": draft_id,
                    "draft_status": None,
                    "recovered": False,
                    "reason": "placeholder or invalid draft_id; "
                              "no draft query performed",
                })
                continue

            # Query the email_drafts status.
            try:
                cur.execute(
                    "SELECT status FROM email_drafts WHERE id = %s",
                    (draft_id,),
                )
                row = cur.fetchone()
            except Exception as exc:
                results.append({
                    "approval_id": aid,
                    "draft_id": draft_id,
                    "draft_status": None,
                    "recovered": False,
                    "reason": f"DB error querying draft: {exc}",
                })
                continue

            draft_status = row[0] if row else None

            if draft_status != "sent":
                results.append({
                    "approval_id": aid,
                    "draft_id": draft_id,
                    "draft_status": draft_status or "missing",
                    "recovered": False,
                    "reason": f"draft status={draft_status or 'missing'}; "
                              "no auto-recovery (requires manual review)",
                })
                continue

            # draft_status == 'sent': attempt CAS recovery.
            cas_row = None
            try:
                cur.execute(
                    """
                    UPDATE hitl_approvals
                    SET status = 'sent',
                        updated_at = CURRENT_TIMESTAMP,
                        completed_at = CURRENT_TIMESTAMP
                    WHERE approval_id = %s
                      AND status = 'processing'
                      AND execution_token = %s
                      AND claimed_at < CURRENT_TIMESTAMP
                          - make_interval(mins => %s)
                    RETURNING approval_id
                    """,
                    (approval_id, exec_token, max_age_minutes),
                )
                cas_row = cur.fetchone()
            except Exception as exc:
                results.append({
                    "approval_id": aid,
                    "draft_id": draft_id,
                    "draft_status": "sent",
                    "recovered": False,
                    "reason": f"CAS update failed: {exc}",
                })
                continue

            if cas_row is not None:
                results.append({
                    "approval_id": aid,
                    "draft_id": draft_id,
                    "draft_status": "sent",
                    "recovered": True,
                    "reason": "draft confirmed sent; HITL recovered",
                })
            else:
                results.append({
                    "approval_id": aid,
                    "draft_id": draft_id,
                    "draft_status": "sent",
                    "recovered": False,
                    "reason": "CAS no-op (concurrent transition or "
                              "token mismatch)",
                })

    return results


def recover_stale_processing_approval(
    approval_id,
    max_age_minutes: int = 5,
) -> dict | None:
    """
    Case B recovery — single-row, `processing` -> `pending` reset.

    A row stuck in `processing` whose original execution is no longer
    guaranteed to be running (claimed_at is older than ``max_age_minutes``)
    can be safely reset to `pending` so a fresh claim can re-run it.

    Safety CAS (mirrors ``recover_stale_processing_approvals``):

      1. Row must still be ``status='processing'``.
      2. Row must be ``claimed_at`` older than ``max_age_minutes``
         (re-checked at UPDATE time so a still-running execution that
         recently re-claimed is never touched).
      3. A NEW ``execution_token`` is written.  Any later transition by
         the original (stale) worker uses its OLD token and therefore
         fails the token CAS in ``transition_hitl_approval`` — it cannot
         clobber the fresh claim (no double-send).

    Note: ``completed_at`` is intentionally NOT set (the row is not
    complete); ``expires_at`` is left untouched so a fresh claim still
    honours the original expiry window.  Returns the reset record, or
    ``None`` when no row matched (token mismatch / not stale / no longer
    in ``processing``).
    """
    new_token = uuid.uuid4()
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            UPDATE hitl_approvals
            SET status = 'pending',
                execution_token = %s,
                claimed_at = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE approval_id = %s
              AND status = 'processing'
              AND claimed_at < CURRENT_TIMESTAMP
                  - make_interval(mins => %s)
            RETURNING *
            """,
            (new_token, approval_id, max_age_minutes),
        )
        return _hitl_row_to_dict(cursor, cursor.fetchone())


class TaskPersistenceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


_TASK_PERSISTENCE_SELECT = """
    SELECT
        t.id,
        t.title,
        t.description,
        t.status,
        t.priority,
        e.employee_id,
        p.project_id,
        t.due_date,
        t.created_at,
        t.updated_at,
        t.version
    FROM tasks t
    LEFT JOIN employees e
        ON t.assignee_id = e.id
    LEFT JOIN projects p
        ON t.project_id = p.id
"""

_TASK_PERSISTENCE_COLUMNS = {
    "title": "title",
    "description": "description",
    "priority": "priority",
    "assignee_id": "assignee_id",
    "project_id": "project_id",
    "due_date": "due_date",
}


def _task_persistence_info(row):
    return {
        "id": str(row[0]),
        "title": row[1],
        "description": row[2],
        "status": row[3],
        "priority": row[4],
        "employee_id": row[5],
        "project_id": row[6],
        "due_date": row[7].isoformat() if isinstance(row[7], date) else row[7],
        "created_at": row[8].isoformat() if row[8] else None,
        "updated_at": row[9].isoformat() if row[9] else None,
    }


def get_task_with_version(task_id):
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            _TASK_PERSISTENCE_SELECT + " WHERE t.id = %s",
            (task_id,),
        )
        row = cursor.fetchone()
    if row is None:
        return None
    return {
        "task": _task_persistence_info(row),
        "version": row[10],
    }


def _task_operation_result(cursor, request_id, request_hash):
    cursor.execute(
        """
        SELECT request_hash, result
        FROM task_operations
        WHERE request_id = %s
        """,
        (request_id,),
    )
    row = cursor.fetchone()
    if row is None:
        return None
    if row[0].strip() != request_hash:
        raise TaskPersistenceError(
            "idempotency_conflict",
            "request_id was already used for a different task operation",
        )
    return {**row[1], "idempotent_replay": True}


def _task_json_safe(value):
    if isinstance(value, Mapping):
        return {key: _task_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_task_json_safe(item) for item in value]
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _insert_task_operation(
    cursor,
    *,
    operation_id,
    request_id,
    request_hash,
    task_id,
    session_id,
    actor_id,
    approval_id,
    operation_type,
    version_before,
    version_after,
    from_status,
    to_status,
    changes,
    result,
):
    cursor.execute(
        """
        INSERT INTO task_operations (
            operation_id,
            request_id,
            request_hash,
            task_id,
            session_id,
            actor_id,
            approval_id,
            operation_type,
            version_before,
            version_after,
            from_status,
            to_status,
            changes,
            result
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            operation_id,
            request_id,
            request_hash,
            task_id,
            session_id,
            actor_id,
            approval_id,
            operation_type,
            version_before,
            version_after,
            from_status,
            to_status,
            Jsonb(_task_json_safe(changes)),
            Jsonb(_task_json_safe(result)),
        ),
    )


def _task_record_for_update(cursor, task_id):
    cursor.execute(
        _TASK_PERSISTENCE_SELECT + " WHERE t.id = %s FOR UPDATE OF t",
        (task_id,),
    )
    row = cursor.fetchone()
    if row is None:
        return None
    return {
        "task": _task_persistence_info(row),
        "version": row[10],
    }


def _task_result_after_unique_conflict(request_id, request_hash, error):
    if getattr(error.diag, "constraint_name", None) != (
        "task_operations_request_id_key"
    ):
        raise error
    with get_connection() as connection, connection.cursor() as cursor:
        result = _task_operation_result(cursor, request_id, request_hash)
    if result is None:
        raise error
    return result


def persist_task_creation(
    *,
    task_id,
    title,
    description,
    priority,
    assignee_id,
    project_id,
    due_date,
    request_id,
    request_hash,
    actor_id,
    session_id,
):
    try:
        with get_connection() as connection:
            with connection.cursor() as cursor:
                replay = _task_operation_result(
                    cursor, request_id, request_hash
                )
                if replay is not None:
                    return replay

                cursor.execute(
                    "SELECT 1 FROM projects WHERE id = %s FOR KEY SHARE",
                    (project_id,),
                )
                if cursor.fetchone() is None:
                    raise TaskPersistenceError(
                        "project_not_found", "Project not found"
                    )

                if assignee_id is not None:
                    cursor.execute(
                        "SELECT 1 FROM employees WHERE id = %s FOR KEY SHARE",
                        (assignee_id,),
                    )
                    if cursor.fetchone() is None:
                        raise TaskPersistenceError(
                            "employee_not_found", "Employee not found"
                        )

                cursor.execute(
                    """
                    INSERT INTO tasks (
                        id, title, description, status, priority,
                        assignee_id, project_id, due_date, version
                    )
                    VALUES (%s, %s, %s, 'pending', %s, %s, %s, %s, 1)
                    RETURNING version
                    """,
                    (
                        task_id,
                        title,
                        description,
                        priority,
                        assignee_id,
                        project_id,
                        due_date,
                    ),
                )
                version_after = cursor.fetchone()[0]
                task_record = _task_record_for_update(cursor, task_id)
                operation_id = uuid.uuid4()
                result = {
                    "operation_id": str(operation_id),
                    "version": version_after,
                    "task": task_record["task"],
                }
                fields = (
                    "title",
                    "description",
                    "priority",
                    "employee_id",
                    "project_id",
                    "due_date",
                )
                changes = {
                    field: {"from": None, "to": task_record["task"][field]}
                    for field in fields
                }
                _insert_task_operation(
                    cursor,
                    operation_id=operation_id,
                    request_id=request_id,
                    request_hash=request_hash,
                    task_id=task_id,
                    session_id=session_id,
                    actor_id=actor_id,
                    approval_id=None,
                    operation_type="create",
                    version_before=None,
                    version_after=version_after,
                    from_status=None,
                    to_status="pending",
                    changes=changes,
                    result=result,
                )
                return result
    except psycopg.errors.UniqueViolation as error:
        return _task_result_after_unique_conflict(
            request_id, request_hash, error
        )


def persist_task_mutation(
    *,
    task_id,
    changes,
    operation_type,
    target_status,
    allowed_statuses,
    expected_version,
    request_id,
    request_hash,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
    approval_snapshot_changes=None,
):
    unknown_fields = set(changes) - set(_TASK_PERSISTENCE_COLUMNS)
    if unknown_fields:
        raise TaskPersistenceError(
            "invalid_input", "Unsupported fields in task persistence request"
        )
    if operation_type not in {"update", "complete", "cancel", "restore"}:
        raise TaskPersistenceError(
            "invalid_input", "Unsupported task operation type"
        )
    if operation_type == "update" and not changes:
        raise TaskPersistenceError(
            "invalid_input", "At least one task field must be updated"
        )
    if operation_type != "update" and (
        changes or target_status is None or not allowed_statuses
    ):
        raise TaskPersistenceError(
            "invalid_input", "Invalid task status transition request"
        )

    approval_id = uuid.UUID(str(approval_id)) if approval_id else None
    if approval_id is not None and (
        execution_token is None
        or not isinstance(approver_id, str)
        or not approver_id.strip()
    ):
        raise TaskPersistenceError(
            "invalid_approval_context",
            "Approved task writes require an execution token and approver.",
        )
    try:
        with get_connection() as connection:
            with connection.cursor() as cursor:
                replay = _task_operation_result(
                    cursor, request_id, request_hash
                )
                if replay is not None:
                    return replay

                if approval_id is not None:
                    cursor.execute(
                        """
                        SELECT status, execution_token, request_id,
                               requested_by, payload, session_id
                        FROM hitl_approvals
                        WHERE approval_id = %s
                          AND expires_at > CURRENT_TIMESTAMP
                        FOR UPDATE
                        """,
                        (approval_id,),
                    )
                    approval = cursor.fetchone()
                    if (
                        approval is None
                        or approval[0] != "processing"
                        or approval[1] != execution_token
                    ):
                        raise TaskPersistenceError(
                            "approval_fenced",
                            "The approval is no longer owned by this execution.",
                        )
                    approval_payload = approval[4]
                    if (
                        approval[2] != request_id
                        or approval[3] != actor_id
                        or approver_id == actor_id
                        or not isinstance(approval_payload, dict)
                        or approval_payload.get("action") != operation_type
                        or approval_payload.get("request_id") != str(request_id)
                        or approval_payload.get("requester_id") != actor_id
                        or approval_payload.get("task_id") != str(task_id)
                        or approval_payload.get("expected_version")
                        != expected_version
                        or approval_payload.get("changes")
                        != approval_snapshot_changes
                        or approval_payload.get("session_id")
                        != str(approval[5])
                    ):
                        raise TaskPersistenceError(
                            "approval_snapshot_mismatch",
                            "The approved task snapshot does not match the operation.",
                        )

                before = _task_record_for_update(cursor, task_id)
                if before is None:
                    raise TaskPersistenceError("not_found", "Task not found")
                if before["version"] != expected_version:
                    replay = _task_operation_result(
                        cursor, request_id, request_hash
                    )
                    if replay is not None:
                        return replay
                    raise TaskPersistenceError(
                        "version_conflict",
                        "Task changed since it was read; refresh and retry",
                    )
                old_status = before["task"]["status"]
                if allowed_statuses is not None and (
                    old_status not in allowed_statuses
                ):
                    raise TaskPersistenceError(
                        "invalid_transition",
                        f"Cannot {operation_type} a task in status '{old_status}'",
                    )

                if changes.get("project_id") is not None:
                    cursor.execute(
                        "SELECT 1 FROM projects WHERE id = %s FOR KEY SHARE",
                        (changes["project_id"],),
                    )
                    if cursor.fetchone() is None:
                        raise TaskPersistenceError(
                            "project_not_found", "Project not found"
                        )
                if changes.get("assignee_id") is not None:
                    cursor.execute(
                        "SELECT 1 FROM employees WHERE id = %s FOR KEY SHARE",
                        (changes["assignee_id"],),
                    )
                    if cursor.fetchone() is None:
                        raise TaskPersistenceError(
                            "employee_not_found", "Employee not found"
                        )

                assignments = [
                    f"{_TASK_PERSISTENCE_COLUMNS[field]} = %s"
                    for field in changes
                ]
                values = list(changes.values())
                next_status = target_status or old_status
                if target_status is not None:
                    assignments.append("status = %s")
                    values.append(target_status)
                assignments.extend(
                    ["version = version + 1", "updated_at = CURRENT_TIMESTAMP"]
                )
                values.extend([task_id, expected_version])
                query = f"""
                    UPDATE tasks
                    SET {", ".join(assignments)}
                    WHERE id = %s AND version = %s
                """
                if target_status is not None:
                    query += " AND status = %s"
                    values.append(old_status)
                query += " RETURNING version"
                cursor.execute(query, values)
                updated = cursor.fetchone()
                if updated is None:
                    raise TaskPersistenceError(
                        "version_conflict",
                        "Task changed since it was read; refresh and retry",
                    )

                after = _task_record_for_update(cursor, task_id)
                operation_id = uuid.uuid4()
                result = {
                    "operation_id": str(operation_id),
                    "version": updated[0],
                    "task": after["task"],
                }
                audit_changes = {}
                if operation_type == "update":
                    aliases = {"assignee_id": "employee_id"}
                    audit_changes = {
                        aliases.get(field, field): {
                            "from": before["task"].get(
                                aliases.get(field, field)
                            ),
                            "to": after["task"].get(
                                aliases.get(field, field)
                            ),
                        }
                        for field in changes
                    }
                _insert_task_operation(
                    cursor,
                    operation_id=operation_id,
                    request_id=request_id,
                    request_hash=request_hash,
                    task_id=task_id,
                    session_id=session_id,
                    actor_id=actor_id,
                    approval_id=approval_id,
                    operation_type=operation_type,
                    version_before=expected_version,
                    version_after=updated[0],
                    from_status=old_status,
                    to_status=next_status,
                    changes=audit_changes,
                    result=result,
                )
                if approval_id is not None:
                    cursor.execute(
                        """
                        UPDATE hitl_approvals
                        SET status = 'approved',
                            decision = 'approve',
                            decided_by = %s,
                            decided_at = CURRENT_TIMESTAMP,
                            failure_reason = NULL,
                            recovery_state = 'normal',
                            updated_at = CURRENT_TIMESTAMP,
                            completed_at = CURRENT_TIMESTAMP
                        WHERE approval_id = %s
                          AND status = 'processing'
                          AND execution_token = %s
                          AND request_id = %s
                        RETURNING approval_id
                        """,
                        (
                            approver_id,
                            approval_id,
                            execution_token,
                            request_id,
                        ),
                    )
                    if cursor.fetchone() is None:
                        raise TaskPersistenceError(
                            "approval_fenced",
                            "The approval changed before the operation committed.",
                        )
                return result
    except psycopg.errors.UniqueViolation as error:
        return _task_result_after_unique_conflict(
            request_id, request_hash, error
        )