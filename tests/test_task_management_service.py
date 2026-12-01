import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import psycopg
from psycopg import sql
import pytest

from app.db import get_connection
from app.task_service import (
    TaskOperationError,
    cancel_task,
    complete_task,
    create_task,
    restore_task,
    update_task,
)
from app.tools import task as task_tools


def _db_available():
    try:
        with get_connection() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        return True
    except Exception:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _db_available(),
        reason="PostgreSQL is not available",
    ),
]


@pytest.fixture
def operation_context():
    session_id = uuid.uuid4()
    actor_id = "test-task-requester"
    project_code = f"TEST-{uuid.uuid4().hex}"
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO projects (project_id, name)
            VALUES (%s, 'Task Service Test Project')
            RETURNING id
            """,
            (project_code,),
        )
        project_id = cursor.fetchone()[0]
        cursor.execute(
            "INSERT INTO sessions (id) VALUES (%s)",
            (session_id,),
        )
        employee_code = f"TEST-{uuid.uuid4().hex[:14]}"
        cursor.execute(
            """
            INSERT INTO employees (employee_id, name, department, position)
            VALUES (%s, 'Task Test Employee', 'Test', 'Test')
            RETURNING id
            """,
            (employee_code,),
        )
        employee_id = cursor.fetchone()[0]

    context = {
        "session_id": session_id,
        "actor_id": actor_id,
        "project_id": project_id,
        "project_code": project_code,
        "employee_id": employee_id,
        "employee_code": employee_code,
    }
    yield context

    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT id FROM tasks WHERE id IN "
            "(SELECT task_id FROM task_operations WHERE session_id = %s)",
            (session_id,),
        )
        task_ids = [row[0] for row in cursor.fetchall()]
        cursor.execute(
            "DELETE FROM task_operations WHERE session_id = %s",
            (session_id,),
        )
        if task_ids:
            cursor.execute(
                "DELETE FROM tasks WHERE id = ANY(%s)",
                (task_ids,),
            )
        cursor.execute("DELETE FROM employees WHERE id = %s", (employee_id,))
        cursor.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
        cursor.execute("DELETE FROM projects WHERE id = %s", (project_id,))


def _create(context, *, request_id=None, **overrides):
    return create_task(
        title=overrides.pop("title", f"Task {uuid.uuid4()}"),
        project_id=context["project_id"],
        request_id=request_id or uuid.uuid4(),
        actor_id=context["actor_id"],
        session_id=context["session_id"],
        **overrides,
    )


def _operation_rows(context, task_id):
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT operation_type, version_before, version_after,
                   from_status, to_status
            FROM task_operations
            WHERE session_id = %s AND task_id = %s
            ORDER BY created_at, operation_id
            """,
            (context["session_id"], task_id),
        )
        return cursor.fetchall()


def test_create_is_idempotent_and_rejects_reused_key_with_different_payload(
    operation_context,
):
    request_id = uuid.uuid4()
    payload = {
        "title": f"Idempotent {uuid.uuid4()}",
        "description": "same request",
    }

    first = _create(operation_context, request_id=request_id, **payload)
    retry = _create(operation_context, request_id=request_id, **payload)

    assert retry["idempotent_replay"] is True
    assert {
        key: value
        for key, value in retry.items()
        if key != "idempotent_replay"
    } == first
    assert first.get("idempotent_replay", False) is False
    assert first["version"] == 1
    assert first["task"]["status"] == "pending"

    with pytest.raises(TaskOperationError, match="different task operation") as exc:
        _create(
            operation_context,
            request_id=request_id,
            title="Different payload",
        )
    assert exc.value.code == "idempotency_conflict"
    assert _operation_rows(operation_context, first["task"]["id"]) == [
        ("create", None, 1, None, "pending")
    ]


def test_concurrent_create_with_same_request_id_creates_one_task(
    operation_context,
):
    request_id = uuid.uuid4()
    title = f"Concurrent create {uuid.uuid4()}"
    barrier = Barrier(2)

    def create():
        barrier.wait()
        return _create(
            operation_context,
            request_id=request_id,
            title=title,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = [future.result() for future in (
            executor.submit(create),
            executor.submit(create),
        )]

    assert {
        key: value
        for key, value in first.items()
        if key != "idempotent_replay"
    } == {
        key: value
        for key, value in second.items()
        if key != "idempotent_replay"
    }
    assert sorted(
        result.get("idempotent_replay", False) for result in (first, second)
    ) == [False, True]
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM tasks t
            JOIN task_operations o ON o.task_id = t.id
            WHERE o.request_id = %s
            """,
            (request_id,),
        )
        assert cursor.fetchone()[0] == 1


def test_failed_operation_log_insert_rolls_back_created_task(
    operation_context,
):
    title = f"Rollback {uuid.uuid4()}"
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        create_task(
            title=title,
            project_id=operation_context["project_id"],
            request_id=uuid.uuid4(),
            actor_id=operation_context["actor_id"],
            session_id=uuid.uuid4(),
        )

    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) FROM tasks WHERE title = %s",
            (title,),
        )
        assert cursor.fetchone()[0] == 0


def test_update_supports_explicit_null_and_idempotent_retry(operation_context):
    created = _create(
        operation_context,
        description="clear me",
        assignee_id=operation_context["employee_id"],
        due_date="2026-12-01",
    )
    task_id = created["task"]["id"]
    request_id = uuid.uuid4()
    changes = {
        "description": None,
        "assignee_id": None,
        "due_date": None,
    }
    update_args = {
        "task_id": task_id,
        "changes": changes,
        "expected_version": 1,
        "request_id": request_id,
        "actor_id": operation_context["actor_id"],
        "session_id": operation_context["session_id"],
    }

    first = update_task(**update_args)
    retry = update_task(**update_args)

    assert retry["idempotent_replay"] is True
    assert {
        key: value
        for key, value in retry.items()
        if key != "idempotent_replay"
    } == first
    assert first.get("idempotent_replay", False) is False
    assert first["version"] == 2
    assert first["task"]["description"] is None
    assert first["task"]["employee_id"] is None
    assert first["task"]["due_date"] is None
    assert _operation_rows(operation_context, task_id) == [
        ("create", None, 1, None, "pending"),
        ("update", 1, 2, "pending", "pending"),
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "completed"},
        {"project_id": None},
    ],
)
def test_update_rejects_status_and_project_clear_without_writing(
    operation_context, changes
):
    created = _create(operation_context)
    with pytest.raises(TaskOperationError):
        update_task(
            created["task"]["id"],
            changes,
            expected_version=1,
            request_id=uuid.uuid4(),
            actor_id=operation_context["actor_id"],
            session_id=operation_context["session_id"],
        )
    assert _operation_rows(operation_context, created["task"]["id"]) == [
        ("create", None, 1, None, "pending")
    ]


def test_concurrent_updates_use_version_compare_and_swap(operation_context):
    created = _create(operation_context)
    task_id = created["task"]["id"]
    barrier = Barrier(2)

    def update(title):
        barrier.wait()
        try:
            return update_task(
                task_id,
                {"title": title},
                expected_version=1,
                request_id=uuid.uuid4(),
                actor_id=operation_context["actor_id"],
                session_id=operation_context["session_id"],
            )
        except TaskOperationError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = [
            future.result()
            for future in (
                executor.submit(update, "Concurrent A"),
                executor.submit(update, "Concurrent B"),
            )
        ]

    successes = [outcome for outcome in outcomes if isinstance(outcome, dict)]
    conflicts = [
        outcome
        for outcome in outcomes
        if isinstance(outcome, TaskOperationError)
    ]
    assert len(successes) == 1
    assert len(conflicts) == 1
    assert conflicts[0].code == "version_conflict"
    assert successes[0]["version"] == 2
    assert len(_operation_rows(operation_context, task_id)) == 2


def test_cancel_restore_complete_history_and_terminal_state(operation_context):
    created = _create(operation_context)
    task_id = created["task"]["id"]

    cancelled = cancel_task(
        task_id,
        expected_version=1,
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )
    restored = restore_task(
        task_id,
        expected_version=2,
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )
    completed = complete_task(
        task_id,
        expected_version=3,
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )

    assert cancelled["task"]["status"] == "cancelled"
    assert restored["task"]["status"] == "pending"
    assert completed["task"]["status"] == "completed"
    with pytest.raises(TaskOperationError) as cancel_error:
        cancel_task(
            task_id,
            expected_version=4,
            request_id=uuid.uuid4(),
            actor_id=operation_context["actor_id"],
            session_id=operation_context["session_id"],
        )
    with pytest.raises(TaskOperationError) as restore_error:
        restore_task(
            task_id,
            expected_version=4,
            request_id=uuid.uuid4(),
            actor_id=operation_context["actor_id"],
            session_id=operation_context["session_id"],
        )
    assert cancel_error.value.code == "invalid_transition"
    assert restore_error.value.code == "invalid_transition"
    assert _operation_rows(operation_context, task_id) == [
        ("create", None, 1, None, "pending"),
        ("cancel", 1, 2, "pending", "cancelled"),
        ("restore", 2, 3, "cancelled", "pending"),
        ("complete", 3, 4, "pending", "completed"),
    ]


def test_existing_in_progress_task_can_be_completed(operation_context):
    created = _create(operation_context)
    task_id = created["task"]["id"]
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            "UPDATE tasks SET status = 'in_progress' WHERE id = %s",
            (task_id,),
        )

    completed = complete_task(
        task_id,
        expected_version=1,
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )

    assert completed["task"]["status"] == "completed"
    assert _operation_rows(operation_context, task_id)[-1] == (
        "complete",
        1,
        2,
        "in_progress",
        "completed",
    )


def test_task_tool_adapters_map_business_ids_and_status_operations(
    operation_context,
):
    created = task_tools.create_task(
        title=f"Tool adapter {uuid.uuid4()}",
        project_id=operation_context["project_code"],
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )
    task_id = created["task"]["id"]
    assert created["task"]["project_id"] == operation_context["project_code"]

    updated = task_tools.update_task(
        task_id=task_id,
        changes={"employee_id": operation_context["employee_code"]},
        expected_version=1,
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )
    assert updated["task"]["employee_id"] == operation_context["employee_code"]

    cancelled = task_tools.cancel_task(
        task_id=task_id,
        expected_version=2,
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )
    restored = task_tools.restore_task(
        task_id=task_id,
        expected_version=3,
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )
    completed = task_tools.complete_task(
        task_id=task_id,
        expected_version=4,
        request_id=uuid.uuid4(),
        actor_id=operation_context["actor_id"],
        session_id=operation_context["session_id"],
    )

    assert cancelled["task"]["status"] == "cancelled"
    assert restored["task"]["status"] == "pending"
    assert completed["task"]["status"] == "completed"


def test_migration_runs_idempotently_on_fresh_schema():
    migration = (
        Path(__file__).parents[1] / "app" / "migrate_task_management.sql"
    ).read_text(encoding="utf-8")
    schema_name = f"task_migration_test_{uuid.uuid4().hex}"

    class RollbackMigrationTest(Exception):
        pass

    connection = get_connection()
    try:
        try:
            with connection.transaction():
                with connection.cursor() as cursor:
                    cursor.execute(
                        sql.SQL("CREATE SCHEMA {}").format(
                            sql.Identifier(schema_name)
                        )
                    )
                    cursor.execute(
                        sql.SQL("SET LOCAL search_path TO {}").format(
                            sql.Identifier(schema_name)
                        )
                    )
                    cursor.execute(
                        """
                        CREATE TABLE sessions (id UUID PRIMARY KEY);
                        CREATE TABLE employees (
                            id SERIAL PRIMARY KEY,
                            employee_id TEXT UNIQUE NOT NULL,
                            name TEXT NOT NULL,
                            department TEXT NOT NULL,
                            position TEXT NOT NULL
                        );
                        CREATE TABLE projects (
                            id SERIAL PRIMARY KEY,
                            project_id TEXT UNIQUE NOT NULL,
                            name TEXT NOT NULL
                        );
                        CREATE TABLE tasks (
                            id UUID PRIMARY KEY,
                            title VARCHAR(200) NOT NULL,
                            description TEXT,
                            status VARCHAR(20) NOT NULL DEFAULT 'pending',
                            priority VARCHAR(20) NOT NULL DEFAULT 'medium',
                            assignee_id INTEGER REFERENCES employees(id),
                            due_date DATE,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        );
                        CREATE TABLE hitl_approvals (
                            approval_id UUID PRIMARY KEY,
                            session_id UUID NOT NULL REFERENCES sessions(id),
                            draft_id TEXT,
                            status VARCHAR(20) NOT NULL DEFAULT 'pending'
                                CHECK (status IN (
                                    'pending', 'processing', 'sent',
                                    'rejected', 'failed', 'expired'
                                )),
                            payload JSONB NOT NULL,
                            execution_token UUID,
                            failure_reason TEXT,
                            created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                            updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                            expires_at TIMESTAMP NOT NULL DEFAULT (
                                CURRENT_TIMESTAMP + INTERVAL '30 minutes'
                            ),
                            claimed_at TIMESTAMP,
                            completed_at TIMESTAMP
                        );
                        """
                    )
                    project_migration = (
                        Path(__file__).parents[1]
                        / "app"
                        / "migrate_tasks_add_project.sql"
                    ).read_text(encoding="utf-8")
                    cursor.execute(project_migration, prepare=False)
                    session_id = uuid.uuid4()
                    task_id = uuid.uuid4()
                    cursor.execute(
                        """
                        INSERT INTO projects (project_id, name)
                        VALUES ('P001', 'Task Test Project')
                        RETURNING id
                        """
                    )
                    project_id = cursor.fetchone()[0]
                    cursor.execute(
                        "INSERT INTO sessions (id) VALUES (%s)",
                        (session_id,),
                    )
                    cursor.execute(
                        """
                        INSERT INTO tasks (id, title, project_id)
                        VALUES (%s, 'Existing task', %s)
                        """,
                        (task_id, project_id),
                    )
                    cursor.execute(
                        """
                        INSERT INTO hitl_approvals (
                            approval_id, session_id, status, payload
                        )
                        VALUES (%s, %s, 'pending', '{}'::jsonb)
                        """,
                        (uuid.uuid4(), session_id),
                    )
                    cursor.execute(migration, prepare=False)
                    cursor.execute(migration, prepare=False)
                    cursor.execute("SELECT version FROM tasks WHERE id = %s", (task_id,))
                    assert cursor.fetchone()[0] == 1
                    cursor.execute(
                        """
                        SELECT request_id, decision, requested_by, decided_by,
                               recovery_state
                        FROM hitl_approvals
                        LIMIT 0
                        """
                    )
                    cursor.execute(
                        """
                        SELECT request_id, request_hash, task_id, actor_id,
                               operation_type, result
                        FROM task_operations
                        LIMIT 0
                        """
                    )
                    cursor.execute(
                        """
                        SELECT to_regclass(
                            'uq_hitl_approvals_one_active_per_session'
                        )
                        """
                    )
                    assert cursor.fetchone()[0] is not None
                    cursor.execute(
                        """
                        INSERT INTO hitl_approvals (
                            approval_id, session_id, status, payload
                        )
                        VALUES (%s, %s, 'approved', '{}'::jsonb)
                        """,
                        (uuid.uuid4(), session_id),
                    )
                    with pytest.raises(psycopg.errors.UniqueViolation):
                        with connection.transaction():
                            cursor.execute(
                                """
                                INSERT INTO hitl_approvals (
                                    approval_id, session_id, status, payload
                                )
                                VALUES (%s, %s, 'pending', '{}'::jsonb)
                                """,
                                (uuid.uuid4(), session_id),
                            )
                    cursor.execute(
                        """
                        UPDATE hitl_approvals
                        SET status = 'rejected'
                        WHERE session_id = %s AND status = 'pending'
                        """,
                        (session_id,),
                    )
                    cursor.execute(
                        """
                        INSERT INTO hitl_approvals (
                            approval_id, session_id, status, payload
                        )
                        VALUES (%s, %s, 'pending', '{}'::jsonb)
                        """,
                        (uuid.uuid4(), session_id),
                    )
                raise RollbackMigrationTest
        except RollbackMigrationTest:
            pass
    finally:
        connection.close()
