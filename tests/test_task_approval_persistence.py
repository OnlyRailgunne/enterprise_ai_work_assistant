import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import sql

from app import db as app_db
from app.agent.coordinator import coordinator_agent
from app.api import chat as chat_api
from app.db import TaskPersistenceError
from app.task_service import TaskOperationError, create_task, update_task


pytestmark = pytest.mark.integration


def _scoped_dsn(dsn: str, schema: str) -> str:
    parts = urlsplit(dsn)
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key != "options"
    ]
    query.append(("options", f"-csearch_path={schema}"))
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
    )


def test_task_approval_snapshot_fencing_and_atomic_completion(monkeypatch):
    dsn = app_db.DATABASE_URL
    if not dsn:
        pytest.skip("DATABASE_URL is not configured.")

    schema = f"task_approval_test_{uuid.uuid4().hex}"
    try:
        with psycopg.connect(dsn) as connection, connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema))
            )
            cursor.execute(
                sql.SQL("SET LOCAL search_path TO {}").format(
                    sql.Identifier(schema)
                )
            )
            cursor.execute(
                """
                CREATE TABLE sessions (id UUID PRIMARY KEY);
                CREATE TABLE messages (
                    id UUID PRIMARY KEY,
                    session_id UUID NOT NULL REFERENCES sessions(id),
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE projects (
                    id SERIAL PRIMARY KEY,
                    project_id TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL
                );
                CREATE TABLE employees (
                    id SERIAL PRIMARY KEY,
                    employee_id TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    position TEXT NOT NULL
                );
                CREATE TABLE tasks (
                    id UUID PRIMARY KEY,
                    title VARCHAR(200) NOT NULL,
                    description TEXT,
                    status VARCHAR(20) NOT NULL DEFAULT 'pending',
                    priority VARCHAR(20) NOT NULL DEFAULT 'medium',
                    assignee_id INTEGER REFERENCES employees(id),
                    project_id INTEGER NOT NULL REFERENCES projects(id),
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
                            'pending', 'processing', 'approved', 'sent',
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
            migration = (
                Path(__file__).parents[1]
                .joinpath("app/migrate_task_management.sql")
                .read_text(encoding="utf-8")
            )
            cursor.execute(migration, prepare=False)

        monkeypatch.setattr(app_db, "DATABASE_URL", _scoped_dsn(dsn, schema))
        session_id = uuid.uuid4()
        request_id = uuid.uuid4()
        requester_id = "integration-requester"
        approver_id = "integration-approver"
        with app_db.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "INSERT INTO sessions (id) VALUES (%s)",
                (session_id,),
            )
            cursor.execute(
                "INSERT INTO projects (project_id, name) VALUES (%s, %s) RETURNING id",
                (f"P-{uuid.uuid4().hex[:8]}", "Approval test project"),
            )
            project_id = cursor.fetchone()[0]

        with app_db.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT project_id FROM projects WHERE id = %s",
                (project_id,),
            )
            project_code = cursor.fetchone()[0]

        def run_coordinator(**kwargs):
            return coordinator_agent(
                {
                    "thread_id": kwargs["thread_id"],
                    "session_id": kwargs["thread_id"],
                    "user_request": kwargs["user_request"],
                    "request_id": kwargs["request_id"],
                    "actor_context": kwargs["actor_context"],
                    "goal": "Create a task",
                    "intent": "task",
                    "context": {
                        "capability": "task.create",
                        "entities": {
                            "title": "Created through chat API",
                            "project_id": project_code,
                        },
                    },
                    "agent_results": {},
                    "status": "running",
                    "turn_id": uuid.uuid4().hex,
                }
            )

        monkeypatch.setattr(chat_api, "run_agent", run_coordinator)
        monkeypatch.setattr(
            chat_api,
            "task_requester_context",
            lambda: {
                "actor_id": requester_id,
                "roles": ["platform_admin"],
            },
        )
        api = FastAPI()
        api.include_router(chat_api.router)
        api_request_id = uuid.uuid4()
        with TestClient(api) as client:
            create_response = client.post(
                "/chat",
                json={
                    "session_id": str(session_id),
                    "message": "Create a task",
                    "request_id": str(api_request_id),
                },
            )
            assert create_response.status_code == 200, create_response.text
            create_result = create_response.json()["task_operation"]
            assert create_result["status"] == "completed"
            assert create_result["action"] == "create"
            assert create_result["task"]["title"] == "Created through chat API"
            assert create_result["idempotent_replay"] is False

            create_replay = client.post(
                "/chat",
                json={
                    "session_id": str(session_id),
                    "message": "Create a task",
                    "request_id": str(api_request_id),
                },
            )
            assert create_replay.status_code == 200, create_replay.text
            replay_result = create_replay.json()["task_operation"]
            assert replay_result["operation_id"] == create_result["operation_id"]
            assert replay_result["idempotent_replay"] is True

        with app_db.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM task_operations
                WHERE request_id = %s
                """,
                (api_request_id,),
            )
            assert cursor.fetchone()[0] == 1

        created = create_task(
            title="Before approval",
            project_id=project_id,
            request_id=uuid.uuid4(),
            actor_id=requester_id,
            session_id=session_id,
        )
        task_id = created["task"]["id"]
        approval_payload = {
            "type": "task_operation",
            "action": "update",
            "request_id": str(request_id),
            "session_id": str(session_id),
            "requester_id": requester_id,
            "task_id": task_id,
            "expected_version": created["version"],
            "changes": {"title": "After approval"},
            "task_before": created["task"],
            "diff": {
                "title": {
                    "from": "Before approval",
                    "to": "After approval",
                }
            },
        }
        approval = app_db.create_task_hitl_approval(
            session_id=session_id,
            request_id=request_id,
            requester_id=requester_id,
            payload=approval_payload,
        )
        approval_retry = app_db.create_task_hitl_approval(
            session_id=session_id,
            request_id=request_id,
            requester_id=requester_id,
            payload=approval_payload,
        )
        assert approval_retry["approval_id"] == approval["approval_id"]
        with pytest.raises(TaskPersistenceError) as active_conflict:
            app_db.create_task_hitl_approval(
                session_id=session_id,
                request_id=uuid.uuid4(),
                requester_id=requester_id,
                payload={**approval_payload, "request_id": str(uuid.uuid4())},
            )
        assert active_conflict.value.code == "active_approval_exists"
        first_claim = app_db.claim_task_approval(approval["approval_id"])
        assert first_claim is not None
        first_token = first_claim["execution_token"]

        with pytest.raises(TaskOperationError) as mismatch:
            update_task(
                task_id,
                {"title": "After approval"},
                expected_version=created["version"],
                request_id=request_id,
                actor_id=requester_id,
                session_id=session_id,
                approval_id=approval["approval_id"],
                execution_token=first_token,
                approver_id=approver_id,
                approval_snapshot_changes={"title": "Tampered"},
            )
        assert mismatch.value.code == "approval_snapshot_mismatch"

        with app_db.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE hitl_approvals
                SET claimed_at = CURRENT_TIMESTAMP - INTERVAL '10 minutes'
                WHERE approval_id = %s
                """,
                (approval["approval_id"],),
            )
        recovered_claim = app_db.claim_task_approval(
            approval["approval_id"],
            allow_stale_recovery=True,
        )
        assert recovered_claim is not None
        recovered_token = recovered_claim["execution_token"]
        assert recovered_token != first_token

        with pytest.raises(TaskOperationError) as fenced:
            update_task(
                task_id,
                {"title": "After approval"},
                expected_version=created["version"],
                request_id=request_id,
                actor_id=requester_id,
                session_id=session_id,
                approval_id=approval["approval_id"],
                execution_token=first_token,
                approver_id=approver_id,
                approval_snapshot_changes=approval_payload["changes"],
            )
        assert fenced.value.code == "approval_fenced"

        result = update_task(
            task_id,
            approval_payload["changes"],
            expected_version=created["version"],
            request_id=request_id,
            actor_id=requester_id,
            session_id=session_id,
            approval_id=approval["approval_id"],
            execution_token=recovered_token,
            approver_id=approver_id,
            approval_snapshot_changes=approval_payload["changes"],
        )
        replay = update_task(
            task_id,
            approval_payload["changes"],
            expected_version=created["version"],
            request_id=request_id,
            actor_id=requester_id,
            session_id=session_id,
            approval_id=approval["approval_id"],
            execution_token=recovered_token,
            approver_id=approver_id,
            approval_snapshot_changes=approval_payload["changes"],
        )
        assert replay["idempotent_replay"] is True
        assert {
            key: value
            for key, value in replay.items()
            if key != "idempotent_replay"
        } == result
        assert result["task"]["title"] == "After approval"
        assert result["version"] == created["version"] + 1

        stored_approval = app_db.get_hitl_approval(approval["approval_id"])
        assert stored_approval["status"] == "approved"
        assert stored_approval["decided_by"] == approver_id
        with app_db.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*), MIN(operation_type), MIN(actor_id),
                       MIN(approval_id::text), MIN(version_after)
                FROM task_operations
                WHERE request_id = %s
                """,
                (request_id,),
            )
            count, action, actor, approval_id, version_after = cursor.fetchone()
        assert (count, action, actor, approval_id, version_after) == (
            1,
            "update",
            requester_id,
            str(approval["approval_id"]),
            created["version"] + 1,
        )

        api_task = create_task(
            title="API approval before",
            project_id=project_id,
            request_id=uuid.uuid4(),
            actor_id=requester_id,
            session_id=session_id,
        )
        api_request_id = uuid.uuid4()
        api_task_id = api_task["task"]["id"]
        api_payload = {
            "type": "task_operation",
            "action": "update",
            "request_id": str(api_request_id),
            "session_id": str(session_id),
            "requester_id": requester_id,
            "task_id": api_task_id,
            "expected_version": api_task["version"],
            "changes": {"due_date": "2025-12-31"},
            "task_before": api_task["task"],
            "diff": {
                "due_date": {
                    "from": None,
                    "to": "2025-12-31",
                }
            },
            "message": "Task changes require approval.",
        }
        monkeypatch.setattr(
            chat_api,
            "run_agent",
            lambda **_kwargs: {
                "result": {
                    "type": "approval_required",
                    "approval": api_payload,
                }
            },
        )
        monkeypatch.setattr(
            chat_api,
            "task_requester_context",
            lambda: {
                "actor_id": requester_id,
                "roles": ["platform_admin"],
            },
        )
        monkeypatch.setattr(
            chat_api,
            "task_approver_context",
            lambda: {
                "actor_id": approver_id,
                "roles": ["platform_admin"],
            },
        )
        api = FastAPI()
        api.include_router(chat_api.router)
        with TestClient(api) as client:
            chat_response = client.post(
                "/chat",
                json={
                    "session_id": str(session_id),
                    "message": "Change the task deadline",
                    "request_id": str(api_request_id),
                },
            )
            assert chat_response.status_code == 200, chat_response.text
            approval_id = chat_response.json()["approval"]["approval_id"]
            assert chat_response.json()["status"] == "approval_required"

            recovery_response = client.get(
                "/approval",
                params={"session_id": str(session_id)},
            )
            assert recovery_response.status_code == 200
            recovered = recovery_response.json()["approval"]
            assert recovered["approval_id"] == approval_id
            assert recovered["state"] == "pending"
            assert recovered["changes"] == api_payload["diff"]
            assert "execution_token" not in recovered

            approval_response = client.post(
                "/approval",
                json={
                    "approval_id": approval_id,
                    "approved": True,
                },
            )
            assert approval_response.status_code == 200, approval_response.text
            api_result = approval_response.json()
            assert api_result["status"] == "completed"
            assert api_result["approval"]["state"] == "approved"
            assert api_result["task_operation"]["request_id"] == str(
                api_request_id
            )
            assert api_result["task_operation"]["task"]["due_date"] == "2025-12-31"
            assert api_result["task_operation"]["idempotent_replay"] is False

            replay_response = client.post(
                "/approval",
                json={
                    "approval_id": approval_id,
                    "approved": True,
                },
            )
            assert replay_response.status_code == 200
            assert (
                replay_response.json()["task_operation"]["operation_id"]
                == api_result["task_operation"]["operation_id"]
            )
            assert (
                replay_response.json()["task_operation"]["idempotent_replay"]
                is True
            )

            terminal_recovery = client.get(
                "/approval",
                params={"session_id": str(session_id)},
            )
            assert terminal_recovery.status_code == 200
            assert terminal_recovery.json()["approval"] is None

        with app_db.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM task_operations
                WHERE request_id = %s AND approval_id = %s
                """,
                (api_request_id, approval_id),
            )
            assert cursor.fetchone()[0] == 1

        concurrent_session = uuid.uuid4()
        with app_db.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                "INSERT INTO sessions (id) VALUES (%s)",
                (concurrent_session,),
            )
        barrier = Barrier(2)

        def create_concurrent_approval(_index):
            concurrent_request_id = uuid.uuid4()
            payload = {
                **approval_payload,
                "request_id": str(concurrent_request_id),
                "session_id": str(concurrent_session),
            }
            barrier.wait()
            try:
                created_approval = app_db.create_task_hitl_approval(
                    session_id=concurrent_session,
                    request_id=concurrent_request_id,
                    requester_id=requester_id,
                    payload=payload,
                )
                return ("created", str(created_approval["approval_id"]))
            except TaskPersistenceError as error:
                return (error.code, None)

        with ThreadPoolExecutor(max_workers=2) as executor:
            concurrent_results = list(
                executor.map(create_concurrent_approval, (1, 2))
            )
        assert sorted(result[0] for result in concurrent_results) == [
            "active_approval_exists",
            "created",
        ]
        created_concurrent_approval_id = uuid.UUID(
            next(
                result[1]
                for result in concurrent_results
                if result[0] == "created"
            )
        )
        rejected = app_db.reject_task_approval(
            created_concurrent_approval_id,
            approver_id=approver_id,
        )
        assert rejected is not None
        assert rejected["status"] == "rejected"
        with app_db.get_connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM hitl_approvals
                WHERE session_id = %s AND status IN ('pending', 'processing')
                """,
                (concurrent_session,),
            )
            assert cursor.fetchone()[0] == 0
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM task_operations
                WHERE approval_id = %s
                """,
                (created_concurrent_approval_id,),
            )
            assert cursor.fetchone()[0] == 0
    except psycopg.Error as error:
        if "permission denied" in str(error).lower():
            pytest.skip(
                "The configured PostgreSQL role cannot create an isolated test schema."
            )
        raise
    finally:
        with psycopg.connect(dsn) as connection, connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )
