import hashlib
import json
import uuid
from collections.abc import Mapping
from datetime import date, datetime

from app import db
from app.db import get_connection


class TaskOperationError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


_UPDATE_FIELDS = {
    "title",
    "description",
    "priority",
    "assignee_id",
    "project_id",
    "due_date",
}


def _uuid(value, field_name):
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError) as error:
        raise TaskOperationError(
            "invalid_input", f"{field_name} must be a UUID"
        ) from error


def _operation_context(request_id, actor_id, session_id):
    request_id = _uuid(request_id, "request_id")
    session_id = _uuid(session_id, "session_id")
    if not isinstance(actor_id, str) or not actor_id.strip():
        raise TaskOperationError("invalid_input", "actor_id is required")
    return request_id, actor_id.strip(), session_id


def _date_value(value, field_name):
    if isinstance(value, datetime):
        return value.date()
    if value is None or isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as error:
            raise TaskOperationError(
                "invalid_input", f"{field_name} must be an ISO date"
            ) from error
    raise TaskOperationError(
        "invalid_input", f"{field_name} must be a date or null"
    )


def _request_hash(payload, actor_id, session_id):
    encoded = json.dumps(
        {
            "payload": payload,
            "actor_id": actor_id,
            "session_id": str(session_id),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=lambda value: (
            value.isoformat()
            if isinstance(value, (date, datetime))
            else str(value)
        ),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_title(title):
    if not isinstance(title, str) or not title.strip() or len(title) > 200:
        raise TaskOperationError(
            "invalid_input", "title must contain 1 to 200 characters"
        )
    return title.strip()


def _persist(operation, **kwargs):
    try:
        return operation(**kwargs)
    except db.TaskPersistenceError as error:
        raise TaskOperationError(error.code, str(error)) from error


def create_task(
    title,
    project_id,
    *,
    request_id,
    actor_id,
    session_id,
    description=None,
    priority="medium",
    assignee_id=None,
    due_date=None,
):
    request_id, actor_id, session_id = _operation_context(
        request_id, actor_id, session_id
    )
    title = _validate_title(title)
    if not isinstance(project_id, int) or isinstance(project_id, bool):
        raise TaskOperationError(
            "invalid_input", "a valid project_id is required"
        )
    if description is not None and not isinstance(description, str):
        raise TaskOperationError(
            "invalid_input", "description must be a string or null"
        )
    if not isinstance(priority, str) or not priority.strip():
        raise TaskOperationError(
            "invalid_input", "priority must be a non-empty string"
        )
    priority = priority.strip()
    if assignee_id is not None and (
        not isinstance(assignee_id, int) or isinstance(assignee_id, bool)
    ):
        raise TaskOperationError("invalid_input", "assignee_id is invalid")
    due_date = _date_value(due_date, "due_date")

    request_payload = {
        "title": title,
        "description": description,
        "priority": priority,
        "assignee_id": assignee_id,
        "project_id": project_id,
        "due_date": due_date,
    }
    request_hash = _request_hash(request_payload, actor_id, session_id)
    return _persist(
        db.persist_task_creation,
        task_id=uuid.uuid4(),
        title=title,
        description=description,
        priority=priority,
        assignee_id=assignee_id,
        project_id=project_id,
        due_date=due_date,
        request_id=request_id,
        request_hash=request_hash,
        actor_id=actor_id,
        session_id=session_id,
    )


def get_task(task_id):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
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
                    t.updated_at
                FROM tasks t
                LEFT JOIN employees e
                    ON t.assignee_id = e.id
                LEFT JOIN projects p
                    ON t.project_id = p.id
                WHERE t.id = %s
                """,
                (task_id,),
            )

            row = cursor.fetchone()

    if row is None:
        return None

    return _task_from_row(row)


def get_task_with_version(task_id):
    task_uuid = _uuid(task_id, "task_id")
    return db.get_task_with_version(task_uuid)


def list_tasks(
    assignee_id=None,
    project_id=None,
    status=None,
):
    conditions = []
    values = []

    if assignee_id is not None:
        conditions.append("t.assignee_id = %s")
        values.append(assignee_id)

    if project_id is not None:
        conditions.append("t.project_id = %s")
        values.append(project_id)

    if status is not None:
        conditions.append("t.status = %s")
        values.append(status)

    query = """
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
            t.updated_at
        FROM tasks t
        LEFT JOIN employees e
            ON t.assignee_id = e.id
        LEFT JOIN projects p
            ON t.project_id = p.id
    """

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY t.created_at DESC"

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query, values)
            rows = cursor.fetchall()

    return [_task_from_row(row) for row in rows]


def _normalize_changes(changes):
    if not isinstance(changes, Mapping) or not changes:
        raise TaskOperationError(
            "invalid_input", "changes must contain at least one field"
        )
    if any(not isinstance(field, str) for field in changes):
        raise TaskOperationError("invalid_input", "task field names must be strings")
    unknown = set(changes) - _UPDATE_FIELDS
    if "status" in changes:
        raise TaskOperationError(
            "invalid_input", "status must use a dedicated task operation"
        )
    if unknown:
        raise TaskOperationError(
            "invalid_input",
            f"unsupported task fields: {', '.join(sorted(unknown))}",
        )

    normalized = dict(changes)
    if "title" in normalized:
        normalized["title"] = _validate_title(normalized["title"])
    if "description" in normalized and (
        normalized["description"] is not None
        and not isinstance(normalized["description"], str)
    ):
        raise TaskOperationError(
            "invalid_input", "description must be a string or null"
        )
    if "priority" in normalized and (
        not isinstance(normalized["priority"], str)
        or not normalized["priority"].strip()
    ):
        raise TaskOperationError(
            "invalid_input", "priority must be a non-empty string"
        )
    if "priority" in normalized:
        normalized["priority"] = normalized["priority"].strip()
    if "assignee_id" in normalized:
        assignee_id = normalized["assignee_id"]
        if assignee_id is not None and (
            not isinstance(assignee_id, int) or isinstance(assignee_id, bool)
        ):
            raise TaskOperationError("invalid_input", "assignee_id is invalid")
    if "project_id" in normalized:
        project_id = normalized["project_id"]
        if project_id is None:
            raise TaskOperationError(
                "invalid_input", "project_id cannot be cleared"
            )
        if not isinstance(project_id, int) or isinstance(project_id, bool):
            raise TaskOperationError("invalid_input", "project_id is invalid")
    if "due_date" in normalized:
        normalized["due_date"] = _date_value(
            normalized["due_date"], "due_date"
        )
    return normalized


def update_task(
    task_id,
    changes,
    *,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
    approval_snapshot_changes=None,
):
    task_uuid = _uuid(task_id, "task_id")
    request_id, actor_id, session_id = _operation_context(
        request_id, actor_id, session_id
    )
    if (
        not isinstance(expected_version, int)
        or isinstance(expected_version, bool)
        or expected_version < 1
    ):
        raise TaskOperationError(
            "invalid_input", "expected_version must be a positive integer"
        )
    changes = _normalize_changes(changes)
    approval_uuid = _uuid(approval_id, "approval_id") if approval_id else None
    request_payload = {
        "action": "update",
        "task_id": str(task_uuid),
        "expected_version": expected_version,
        "changes": changes,
        "approval_id": str(approval_uuid) if approval_uuid else None,
    }
    request_hash = _request_hash(request_payload, actor_id, session_id)
    return _persist(
        db.persist_task_mutation,
        task_id=task_uuid,
        changes=changes,
        operation_type="update",
        target_status=None,
        allowed_statuses=None,
        expected_version=expected_version,
        request_id=request_id,
        request_hash=request_hash,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_uuid,
        execution_token=execution_token,
        approver_id=approver_id,
        approval_snapshot_changes=approval_snapshot_changes,
    )


_TRANSITIONS = {
    "complete": {
        "allowed": {"pending", "in_progress"},
        "target": "completed",
    },
    "cancel": {
        "allowed": {"pending", "in_progress"},
        "target": "cancelled",
    },
    "restore": {
        "allowed": {"cancelled"},
        "target": "pending",
    },
}


def _transition_task(
    action,
    task_id,
    *,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
):
    task_uuid = _uuid(task_id, "task_id")
    request_id, actor_id, session_id = _operation_context(
        request_id, actor_id, session_id
    )
    if (
        not isinstance(expected_version, int)
        or isinstance(expected_version, bool)
        or expected_version < 1
    ):
        raise TaskOperationError(
            "invalid_input", "expected_version must be a positive integer"
        )
    approval_uuid = _uuid(approval_id, "approval_id") if approval_id else None
    request_payload = {
        "action": action,
        "task_id": str(task_uuid),
        "expected_version": expected_version,
        "approval_id": str(approval_uuid) if approval_uuid else None,
    }
    request_hash = _request_hash(request_payload, actor_id, session_id)
    transition = _TRANSITIONS[action]
    return _persist(
        db.persist_task_mutation,
        task_id=task_uuid,
        changes={},
        operation_type=action,
        target_status=transition["target"],
        allowed_statuses=transition["allowed"],
        expected_version=expected_version,
        request_id=request_id,
        request_hash=request_hash,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_uuid,
        execution_token=execution_token,
        approver_id=approver_id,
    )


def complete_task(
    task_id,
    *,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
):
    return _transition_task(
        "complete",
        task_id,
        expected_version=expected_version,
        request_id=request_id,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_id,
        execution_token=execution_token,
        approver_id=approver_id,
    )


def cancel_task(
    task_id,
    *,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
):
    return _transition_task(
        "cancel",
        task_id,
        expected_version=expected_version,
        request_id=request_id,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_id,
        execution_token=execution_token,
        approver_id=approver_id,
    )


def restore_task(
    task_id,
    *,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
):
    return _transition_task(
        "restore",
        task_id,
        expected_version=expected_version,
        request_id=request_id,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_id,
        execution_token=execution_token,
        approver_id=approver_id,
    )


def _task_from_row(row):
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