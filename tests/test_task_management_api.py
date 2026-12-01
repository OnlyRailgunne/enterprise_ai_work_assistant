import uuid
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.api import actor as actor_api


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(chat_api.router)
    return TestClient(app)


def _task(task_id: str, *, title: str = "Task", version: int = 2) -> dict:
    return {
        "id": task_id,
        "title": title,
        "description": None,
        "status": "pending",
        "priority": "medium",
        "employee_id": None,
        "project_id": "P001",
        "due_date": None,
        "created_at": None,
        "updated_at": None,
    }


def _approval_fixture():
    approval_id = uuid.uuid4()
    session_id = str(uuid.uuid4())
    task_id = str(uuid.uuid4())
    request_id = str(uuid.uuid4())
    before = _task(task_id, title="Before")
    changes = {"title": "After"}
    payload = {
        "type": "task_operation",
        "action": "update",
        "request_id": request_id,
        "session_id": session_id,
        "requester_id": "test-requester",
        "task_id": task_id,
        "expected_version": 2,
        "changes": changes,
        "task_before": before,
        "diff": {"title": {"from": "Before", "to": "After"}},
        "message": "Task changes require approval.",
    }
    row = {
        "approval_id": approval_id,
        "session_id": session_id,
        "status": "pending",
        "payload": payload,
        "request_id": uuid.UUID(request_id),
        "requested_by": "test-requester",
        "expires_at": datetime.now(timezone.utc) + timedelta(minutes=10),
        "execution_token": None,
    }
    return row, task_id, request_id


def test_chat_returns_structured_task_operation_and_trusted_context(monkeypatch):
    session_id = str(uuid.uuid4())
    request_id = str(uuid.uuid4())
    task = _task(str(uuid.uuid4()))
    operation_id = str(uuid.uuid4())
    result = {
        "type": "task_operation",
        "status": "completed",
        "action": "create",
        "request_id": request_id,
        "operation_id": operation_id,
        "task": task,
        "version": 1,
        "changes": {},
        "idempotent_replay": True,
    }
    seen = {}

    monkeypatch.setattr(chat_api, "session_exists", lambda _sid: True)
    monkeypatch.setattr(chat_api, "save_message", lambda *_args: None)
    monkeypatch.setattr(
        chat_api,
        "task_requester_context",
        lambda: {"actor_id": "test-requester", "roles": ["platform_admin"]},
    )

    def run_agent(**kwargs):
        seen.update(kwargs)
        return {"result": result}

    monkeypatch.setattr(chat_api, "run_agent", run_agent)
    response = _client().post(
        "/chat",
        json={
            "session_id": session_id,
            "message": "Create a task",
            "request_id": request_id,
            "actor_id": "untrusted-client-actor",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["task_operation"] == result
    assert body["task_operation"]["idempotent_replay"] is True
    assert seen["request_id"] == request_id
    assert seen["actor_context"]["actor_id"] == "test-requester"


def test_chat_persists_structured_task_approval_request(monkeypatch):
    row, _task_id, request_id = _approval_fixture()
    session_id = row["session_id"]
    monkeypatch.setattr(chat_api, "session_exists", lambda _sid: True)
    monkeypatch.setattr(chat_api, "save_message", lambda *_args: None)
    monkeypatch.setattr(
        chat_api,
        "task_requester_context",
        lambda: {"actor_id": "test-requester", "roles": ["platform_admin"]},
    )
    monkeypatch.setattr(
        chat_api,
        "run_agent",
        lambda **_kwargs: {
            "result": {
                "type": "approval_required",
                "approval": row["payload"],
            }
        },
    )
    monkeypatch.setattr(
        chat_api,
        "create_task_hitl_approval",
        lambda **kwargs: (
            row
            if kwargs["request_id"] == request_id
            and kwargs["session_id"] == session_id
            else None
        ),
    )

    response = _client().post(
        "/chat",
        json={"session_id": session_id, "message": "Change task title"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "approval_required"
    assert body["approval"]["type"] == "task_operation"
    assert body["approval"]["request_id"] == request_id
    assert body["approval"]["changes"] == row["payload"]["diff"]


def test_current_approval_can_be_restored_by_session_without_execution_fields(
    monkeypatch,
):
    row, _task_id, _request_id = _approval_fixture()
    monkeypatch.setattr(chat_api, "session_exists", lambda _sid: True)
    monkeypatch.setattr(
        chat_api,
        "get_active_approval_for_session",
        lambda _sid: row,
    )
    monkeypatch.setattr(chat_api, "expire_task_approval", lambda _aid: None)
    monkeypatch.setattr(chat_api, "get_hitl_approval", lambda _aid: row)
    monkeypatch.setattr(
        chat_api,
        "task_requester_context",
        lambda: {"actor_id": "test-requester", "roles": ["platform_admin"]},
    )
    monkeypatch.setattr(chat_api, "task_approver_context", lambda: None)

    response = _client().get(
        "/approval",
        params={"session_id": row["session_id"]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == row["session_id"]
    assert body["approval"]["approval_id"] == str(row["approval_id"])
    assert body["approval"]["state"] == "pending"
    assert body["approval"]["changes"] == row["payload"]["diff"]
    assert "execution_token" not in body["approval"]
    assert "requested_by" not in body["approval"]


def test_current_approval_is_hidden_without_trusted_task_actor(monkeypatch):
    row, _task_id, _request_id = _approval_fixture()
    monkeypatch.setattr(chat_api, "session_exists", lambda _sid: True)
    monkeypatch.setattr(
        chat_api,
        "get_active_approval_for_session",
        lambda _sid: row,
    )
    monkeypatch.setattr(chat_api, "task_requester_context", lambda: None)
    monkeypatch.setattr(chat_api, "task_approver_context", lambda: None)

    response = _client().get(
        "/approval",
        params={"session_id": row["session_id"]},
    )

    assert response.status_code == 403
    assert row["payload"]["requester_id"] not in response.text


def test_current_approval_returns_empty_for_no_active_task_approval(monkeypatch):
    session_id = str(uuid.uuid4())
    monkeypatch.setattr(chat_api, "session_exists", lambda _sid: True)
    monkeypatch.setattr(chat_api, "get_active_approval_for_session", lambda _sid: None)

    response = _client().get(
        "/approval",
        params={"session_id": session_id},
    )

    assert response.status_code == 200
    assert response.json() == {"session_id": session_id, "approval": None}


def test_current_approval_does_not_expire_processing_rows(monkeypatch):
    row, _task_id, _request_id = _approval_fixture()
    row["status"] = "processing"
    row["expires_at"] = datetime.now(timezone.utc) - timedelta(minutes=10)
    monkeypatch.setattr(chat_api, "session_exists", lambda _sid: True)
    monkeypatch.setattr(
        chat_api,
        "get_active_approval_for_session",
        lambda _sid: row,
    )
    monkeypatch.setattr(
        chat_api,
        "expire_task_approval",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Processing approvals must not expire by timeout.")
        ),
    )
    monkeypatch.setattr(
        chat_api,
        "task_requester_context",
        lambda: {"actor_id": "test-requester", "roles": ["platform_admin"]},
    )
    monkeypatch.setattr(chat_api, "task_approver_context", lambda: None)

    response = _client().get(
        "/approval",
        params={"session_id": row["session_id"]},
    )

    assert response.status_code == 200
    assert response.json()["approval"]["state"] == "processing"


def test_approval_id_executes_snapshot_once_and_replays_result(monkeypatch):
    row, task_id, request_id = _approval_fixture()
    operation_id = str(uuid.uuid4())
    updated_task = _task(task_id, title="After", version=3)
    operation = {
        "operation_id": operation_id,
        "request_id": request_id,
        "result": {
            "operation_id": operation_id,
            "version": 3,
            "task": updated_task,
        },
    }
    update_calls = []

    monkeypatch.setattr(chat_api, "get_hitl_approval", lambda _aid: row)
    monkeypatch.setattr(
        chat_api,
        "task_approver_context",
        lambda: {"actor_id": "test-approver", "roles": ["platform_admin"]},
    )
    monkeypatch.setattr(
        chat_api,
        "get_task_operation_by_approval",
        lambda _aid: operation if row["status"] == "approved" else None,
    )
    monkeypatch.setattr(
        chat_api,
        "get_task_with_version",
        lambda _task_id: {
            "task": row["payload"]["task_before"],
            "version": row["payload"]["expected_version"],
        },
    )

    def claim(_approval_id, **_kwargs):
        row["status"] = "processing"
        row["execution_token"] = uuid.uuid4()
        return row

    monkeypatch.setattr(chat_api, "claim_task_approval", claim)

    def update(**kwargs):
        update_calls.append(kwargs)
        row["status"] = "approved"
        operation["result"]["task"] = updated_task
        return operation["result"]

    monkeypatch.setattr(chat_api, "update_task", update)
    response = _client().post(
        "/approval",
        json={
            "approval_id": str(row["approval_id"]),
            "approved": True,
            "actor_id": "untrusted-client-actor",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["approval"]["state"] == "approved"
    assert body["task_operation"]["operation_id"] == operation_id
    assert body["task_operation"]["request_id"] == request_id
    assert len(update_calls) == 1
    assert update_calls[0]["changes"] == row["payload"]["changes"]
    assert update_calls[0]["request_id"] == request_id

    replay = _client().post(
        "/approval",
        json={"approval_id": str(row["approval_id"]), "approved": True},
    )
    assert replay.status_code == 200
    assert replay.json()["task_operation"]["operation_id"] == operation_id
    assert len(update_calls) == 1


def test_rejecting_task_approval_does_not_execute_update(monkeypatch):
    row, _task_id, _request_id = _approval_fixture()
    monkeypatch.setattr(chat_api, "get_hitl_approval", lambda _aid: row)
    monkeypatch.setattr(
        chat_api,
        "task_approver_context",
        lambda: {"actor_id": "test-approver", "roles": ["platform_admin"]},
    )
    monkeypatch.setattr(chat_api, "get_task_operation_by_approval", lambda _aid: None)
    def forbidden_update(**_kwargs):
        raise AssertionError(
            "Rejected task approval must not execute a task update."
        )

    monkeypatch.setattr(chat_api, "update_task", forbidden_update)

    def reject(_approval_id, *, approver_id):
        row["status"] = "rejected"
        row["decided_by"] = approver_id
        return row

    monkeypatch.setattr(chat_api, "reject_task_approval", reject)
    response = _client().post(
        "/approval",
        json={"approval_id": str(row["approval_id"]), "approved": False},
    )

    assert response.status_code == 200
    assert response.json()["approval"]["state"] == "rejected"
    assert response.json()["task_operation"] is None


def test_requester_cannot_approve_own_task_change(monkeypatch):
    row, _task_id, _request_id = _approval_fixture()
    monkeypatch.setattr(chat_api, "get_hitl_approval", lambda _aid: row)
    monkeypatch.setattr(
        chat_api,
        "task_approver_context",
        lambda: {
            "actor_id": row["requested_by"],
            "roles": ["platform_admin"],
        },
    )
    monkeypatch.setattr(
        chat_api,
        "claim_task_approval",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Self-approval must be rejected before claim.")
        ),
    )

    response = _client().post(
        "/approval",
        json={"approval_id": str(row["approval_id"]), "approved": True},
    )

    assert response.status_code == 200
    assert response.json()["failure_reason"] == "self_approval_forbidden"
    assert row["status"] == "pending"


def test_expired_task_approval_does_not_run_the_operation(monkeypatch):
    row, _task_id, _request_id = _approval_fixture()
    row["expires_at"] = datetime.now(timezone.utc) - timedelta(minutes=1)
    monkeypatch.setattr(chat_api, "get_hitl_approval", lambda _aid: row)
    monkeypatch.setattr(
        chat_api,
        "task_approver_context",
        lambda: {"actor_id": "test-approver", "roles": ["platform_admin"]},
    )
    monkeypatch.setattr(chat_api, "get_task_operation_by_approval", lambda _aid: None)
    monkeypatch.setattr(chat_api, "reject_task_approval", lambda *_args, **_kwargs: None)

    def expire(_approval_id):
        row["status"] = "expired"
        return row

    def forbidden_update(**_kwargs):
        raise AssertionError("An expired approval must not execute.")

    monkeypatch.setattr(chat_api, "expire_task_approval", expire)
    monkeypatch.setattr(chat_api, "update_task", forbidden_update)
    response = _client().post(
        "/approval",
        json={"approval_id": str(row["approval_id"]), "approved": False},
    )

    assert response.status_code == 200
    assert response.json()["approval"]["state"] == "expired"
    assert response.json()["failure_reason"] == "approval_expired"


def test_task_actor_provider_fails_closed_outside_local_environments(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    assert actor_api.task_requester_context() is None
    assert actor_api.task_approver_context() is None

    monkeypatch.setenv("APP_ENV", "test")
    requester = actor_api.task_requester_context()
    approver = actor_api.task_approver_context()
    assert requester is not None
    assert approver is not None
    assert requester["actor_id"] != approver["actor_id"]
