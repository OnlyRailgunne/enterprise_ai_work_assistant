import json
import uuid

from app.agent import coordinator as coordinator_mod
from app.agent import goal as goal_mod


def _state(capability, entities, *, actor_context=None):
    return {
        "user_request": "Task write request",
        "user_language": "en",
        "intent": "task",
        "goal": "Task write request",
        "context": {"capability": capability, "entities": entities},
        "session_id": str(uuid.uuid4()),
        "request_id": str(uuid.uuid4()),
        "actor_context": actor_context
        or {"actor_id": "test-requester", "roles": ["platform_admin"]},
        "status": "running",
        "turn_id": "turn-current",
        "result_turn_id": None,
        "agent_results": {},
        "active_agents": [],
        "plan": [],
        "current_step": 0,
    }


def _task(task_id: str, *, title: str = "Task") -> dict:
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


def test_task_create_dispatches_directly_and_binds_current_turn(monkeypatch):
    task = _task(str(uuid.uuid4()), title="Created")
    called = {}

    def create(**kwargs):
        called.update(kwargs)
        return {
            "operation_id": str(uuid.uuid4()),
            "version": 1,
            "task": task,
        }

    monkeypatch.setattr(coordinator_mod, "create_task", create)
    monkeypatch.setattr(
        coordinator_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Task writes must not enter agent routing.")
        ),
    )
    state = _state(
        "task.create",
        {"title": "Created", "project_id": "P001", "priority": None},
    )

    result = coordinator_mod.coordinator_agent(state)

    assert result["status"] == "completed"
    assert result["result"]["type"] == "task_operation"
    assert result["result"]["action"] == "create"
    assert result["result_turn_id"] == "turn-current"
    assert called["project_id"] == "P001"
    assert called["priority"] == "medium"
    assert called["request_id"] == state["request_id"]


def test_task_update_result_includes_actual_before_and_after_values(monkeypatch):
    task_id = str(uuid.uuid4())
    task_before = _task(task_id, title="Before")
    task_after = _task(task_id, title="After")
    monkeypatch.setattr(
        coordinator_mod,
        "get_task_with_version",
        lambda _task_id: {"task": task_before, "version": 3},
    )
    monkeypatch.setattr(
        coordinator_mod,
        "update_task",
        lambda **_kwargs: {
            "operation_id": str(uuid.uuid4()),
            "version": 4,
            "task": task_after,
        },
    )
    state = _state(
        "task.update",
        {"task_id": task_id, "changes": {"title": "After"}},
    )

    result = coordinator_mod.coordinator_agent(state)["result"]

    assert result["status"] == "completed"
    assert result["changes"] == {"title": {"from": "Before", "to": "After"}}


def test_high_risk_task_update_returns_approval_snapshot_without_writing(
    monkeypatch,
):
    task_id = str(uuid.uuid4())
    task_before = _task(task_id, title="Before")
    task_before["employee_id"] = "E100"
    update_calls = []
    monkeypatch.setattr(
        coordinator_mod,
        "get_task_with_version",
        lambda _task_id: {"task": task_before, "version": 4},
    )
    monkeypatch.setattr(
        coordinator_mod,
        "update_task",
        lambda **kwargs: update_calls.append(kwargs),
    )
    monkeypatch.setattr(
        coordinator_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Task writes must not enter agent routing.")
        ),
    )
    state = _state(
        "task.update",
        {"task_id": task_id, "changes": {"employee_id": "E200"}},
    )

    result = coordinator_mod.coordinator_agent(state)
    approval = result["result"]["approval"]

    assert result["status"] == "completed"
    assert result["result"]["type"] == "approval_required"
    assert result["result_turn_id"] == "turn-current"
    assert approval["task_id"] == task_id
    assert approval["expected_version"] == 4
    assert approval["changes"] == {"employee_id": "E200"}
    assert approval["diff"]["assignee_id"] == {
        "from": "E100",
        "to": "E200",
    }
    assert not update_calls


def test_missing_task_write_parameters_fail_without_routing_or_tool_call(
    monkeypatch,
):
    tool_calls = []
    monkeypatch.setattr(
        coordinator_mod,
        "create_task",
        lambda **kwargs: tool_calls.append(kwargs),
    )
    monkeypatch.setattr(
        coordinator_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Missing parameters must not enter agent routing.")
        ),
    )
    state = _state("task.create", {"title": "Missing project"})

    result = coordinator_mod.coordinator_agent(state)

    assert result["status"] == "failed"
    assert result["result"]["error_code"] == "missing_project_id"
    assert result["result_turn_id"] == "turn-current"
    assert not tool_calls


def test_project_id_cannot_be_cleared_even_through_approval(monkeypatch):
    task_calls = []
    monkeypatch.setattr(
        coordinator_mod,
        "get_task_with_version",
        lambda task_id: task_calls.append(task_id),
    )
    monkeypatch.setattr(
        coordinator_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Invalid task changes must not enter agent routing.")
        ),
    )
    state = _state(
        "task.update",
        {"task_id": str(uuid.uuid4()), "changes": {"project_id": None}},
    )

    result = coordinator_mod.coordinator_agent(state)

    assert result["status"] == "failed"
    assert result["result"]["error_code"] == "invalid_changes"
    assert not task_calls


def test_task_write_is_fail_closed_without_trusted_actor(monkeypatch):
    tool_calls = []
    monkeypatch.setattr(
        coordinator_mod,
        "create_task",
        lambda **kwargs: tool_calls.append(kwargs),
    )
    state = _state(
        "task.create",
        {"title": "Blocked", "project_id": "P001"},
        actor_context=None,
    )
    state["actor_context"] = None

    result = coordinator_mod.coordinator_agent(state)

    assert result["status"] == "failed"
    assert result["result"]["error_code"] == "authorization_unavailable"
    assert not tool_calls


class _FakeChoice:
    def __init__(self, content):
        self.message = type("Message", (), {"content": content})()


class _FakeCompletions:
    def __init__(self, content):
        self.content = content

    def create(self, **_kwargs):
        return type(
            "Response",
            (),
            {"choices": [_FakeChoice(self.content)]},
        )()


class _FakeClient:
    def __init__(self, content):
        self.chat = type(
            "Chat",
            (),
            {"completions": _FakeCompletions(content)},
        )()


def test_goal_normalizer_preserves_task_write_capabilities(monkeypatch):
    cases = {
        "task.create": {"project_id": "P001", "title": "New task"},
        "task.update": {
            "task_id": str(uuid.uuid4()),
            "changes": {"description": None},
        },
        "task.complete": {"task_id": str(uuid.uuid4())},
        "task.cancel": {"task_id": str(uuid.uuid4())},
        "task.restore": {"task_id": str(uuid.uuid4())},
    }
    for capability, entities in cases.items():
        payload = {
            "user_language": "en",
            "goal": "Task write request",
            "intent": "task",
            "capability": capability,
            "constraints": [],
            "entities": entities,
        }
        monkeypatch.setattr(
            goal_mod,
            "client",
            _FakeClient(json.dumps(payload)),
        )

        result = goal_mod.normalize_goal("Task write request")

        assert result["status"] == "success"
        assert result["capability"] == capability
        assert result["entities"] == entities
