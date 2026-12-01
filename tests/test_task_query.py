from uuid import UUID

import pytest


TASK_ID = "550e8400-e29b-41d4-a716-446655440000"


def _task_info(**overrides):
    task = {
        "id": TASK_ID,
        "title": "Prepare project brief",
        "description": None,
        "status": "in_progress",
        "priority": "high",
        "employee_id": "E001",
        "project_id": "P001",
        "due_date": "2026-12-01",
        "created_at": "2026-11-20T10:00:00",
        "updated_at": "2026-11-21T11:00:00",
    }
    task.update(overrides)
    return task


def _task_query_state(capability, entities, *, intent="task", turn_id="turn-task"):
    goal = "List project tasks" if capability == "task.list" else "Read task"
    entities = dict(entities)
    if capability == "task.list":
        entities.setdefault("status_filter_requested", False)
        entities.setdefault("status", None)
    return {
        "user_request": goal,
        "user_language": "en",
        "goal": goal,
        "intent": intent,
        "context": {
            "capability": capability,
            "entities": entities,
            "constraints": [],
        },
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
        "turn_id": turn_id,
        "result_turn_id": None,
    }


@pytest.mark.parametrize(
    "entities,expected_status",
    [
        (
            {
                "project_id": "P001",
                "status_filter_requested": False,
                "status": None,
            },
            None,
        ),
        (
            {
                "project_id": "p001",
                "status_filter_requested": True,
                "status": "pending",
            },
            "pending",
        ),
    ],
)
def test_task_list_success(monkeypatch, entities, expected_status):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls = []

    def fake_list_tasks(**kwargs):
        calls.append(kwargs)
        return [_task_info()]

    monkeypatch.setattr(coord_mod, "list_tasks", fake_list_tasks)
    monkeypatch.setattr(
        coord_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("task.list must not call select_agent")
        ),
    )
    decision = coordinator_agent(
        _task_query_state("task.list", entities, turn_id="turn-list")
    )

    assert calls == [
        {"project_id": "P001", "status": expected_status}
    ]
    assert decision["status"] == "completed"
    assert decision["next_action"]["type"] == "end"
    assert decision["result"] == {
        "type": "task_list",
        "data": {
            "project_id": "P001",
            "status": expected_status,
            "tasks": [_task_info()],
        },
    }
    assert decision["result_turn_id"] == "turn-list"


def test_task_list_empty_result_is_success(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(coord_mod, "list_tasks", lambda **_kwargs: [])

    decision = coordinator_agent(
        _task_query_state("task.list", {"project_id": "P001"})
    )

    assert decision["status"] == "completed"
    assert decision["result"]["type"] == "task_list"
    assert decision["result"]["data"]["tasks"] == []
    assert decision["result_turn_id"] == "turn-task"


@pytest.mark.parametrize(
    "capability,entities,reason",
    [
        ("task.list", {}, "project ID"),
        (
            "task.list",
            {
                "project_id": "P001",
                "status_filter_requested": True,
                "status": 7,
            },
            "requested task status",
        ),
        ("task.read", {}, "task UUID"),
        ("task.read", {"task_id": "not-a-uuid"}, "valid UUID"),
    ],
)
def test_task_query_invalid_parameters_do_not_call_tools(
    monkeypatch, capability, entities, reason
):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def unexpected_call(*_args, **_kwargs):
        raise AssertionError("invalid input must not call a task tool")

    monkeypatch.setattr(coord_mod, "list_tasks", unexpected_call)
    monkeypatch.setattr(coord_mod, "get_task", unexpected_call)
    monkeypatch.setattr(
        coord_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("invalid task.list input must not route to Planning")
        ),
    )

    decision = coordinator_agent(_task_query_state(capability, entities))

    assert decision["status"] == "failed"
    assert reason in decision["next_action"]["reason"]
    assert decision["result_turn_id"] == "turn-task"


def test_task_read_success_normalizes_uuid_and_returns_task_info(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls = []
    task = _task_info()
    monkeypatch.setattr(
        coord_mod,
        "get_task",
        lambda task_id: calls.append(task_id) or task,
    )
    monkeypatch.setattr(
        coord_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("task.read must not call select_agent")
        ),
    )

    decision = coordinator_agent(
        _task_query_state(
            "task.read",
            {"task_id": f"{{{TASK_ID.upper()}}}"},
            turn_id="turn-read",
        )
    )

    assert calls == [str(UUID(TASK_ID))]
    assert decision["status"] == "completed"
    assert decision["result"] == {"type": "task_info", "data": task}
    assert decision["result_turn_id"] == "turn-read"


def test_task_list_requested_but_unrecognized_status_fails_without_tool(
    monkeypatch,
):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "list_tasks",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("an unrecognized status must not run an unfiltered query")
        ),
    )
    monkeypatch.setattr(
        coord_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("an unrecognized status must not route to Planning")
        ),
    )

    decision = coordinator_agent(
        _task_query_state(
            "task.list",
            {
                "project_id": "P001",
                "status_filter_requested": True,
                "status": None,
            },
        )
    )

    assert decision["status"] == "failed"
    assert "specify the status" in decision["next_action"]["reason"]
    assert decision["result_turn_id"] == "turn-task"


def test_task_list_status_is_passed_without_rewriting(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls = []
    monkeypatch.setattr(
        coord_mod,
        "list_tasks",
        lambda **kwargs: calls.append(kwargs) or [],
    )

    coordinator_agent(
        _task_query_state(
            "task.list",
            {
                "project_id": "P001",
                "status_filter_requested": True,
                "status": " pending ",
            },
        )
    )

    assert calls == [{"project_id": "P001", "status": " pending "}]


def test_task_list_without_status_request_marker_fails_closed(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "list_tasks",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("missing filter intent must not run a query")
        ),
    )
    state = _task_query_state("task.list", {"project_id": "P001"})
    state["context"]["entities"].pop("status_filter_requested")

    decision = coordinator_agent(state)

    assert decision["status"] == "failed"
    assert "clarify" in decision["next_action"]["reason"]


def test_task_query_capability_is_handled_before_knowledge_routing(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls = []
    monkeypatch.setattr(
        coord_mod,
        "list_tasks",
        lambda **kwargs: calls.append(kwargs) or [],
    )
    monkeypatch.setattr(
        coord_mod,
        "search_enterprise_knowledge",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("task.list must not enter enterprise knowledge")
        ),
    )

    decision = coordinator_agent(
        _task_query_state(
            "task.list",
            {"project_id": "P001"},
            intent="knowledge",
        )
    )

    assert calls == [{"project_id": "P001", "status": None}]
    assert decision["status"] == "completed"
    assert decision["result"]["type"] == "task_list"


def test_task_list_project_not_found_is_not_empty_success(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "list_tasks",
        lambda **_kwargs: {"error": "Project not found"},
    )

    decision = coordinator_agent(
        _task_query_state("task.list", {"project_id": "P404"})
    )

    assert decision["status"] == "failed"
    assert "P404" in decision["next_action"]["reason"]
    assert decision["result_turn_id"] == "turn-task"


def test_task_read_not_found(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "get_task",
        lambda _task_id: {"error": "Task not found"},
    )

    decision = coordinator_agent(
        _task_query_state("task.read", {"task_id": TASK_ID})
    )

    assert decision["status"] == "failed"
    assert "not found" in decision["next_action"]["reason"]
    assert decision["result_turn_id"] == "turn-task"


@pytest.mark.parametrize(
    "capability,tool_name,tool_result",
    [
        ("task.list", "list_tasks", {"unexpected": "shape"}),
        ("task.list", "list_tasks", [_task_info(title=7)]),
        ("task.read", "get_task", None),
        ("task.read", "get_task", {"id": TASK_ID}),
        ("task.read", "get_task", {"error": "database failure"}),
    ],
)
def test_task_query_rejects_malformed_tool_results(
    monkeypatch, capability, tool_name, tool_result
):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        tool_name,
        lambda *_args, **_kwargs: tool_result,
    )
    entities = (
        {"project_id": "P001"}
        if capability == "task.list"
        else {"task_id": TASK_ID}
    )

    decision = coordinator_agent(_task_query_state(capability, entities))

    assert decision["status"] == "failed"
    assert "invalid format" in decision["next_action"]["reason"] or (
        "lookup failed" in decision["next_action"]["reason"]
    )
    assert decision["result_turn_id"] == "turn-task"


@pytest.mark.parametrize("capability,tool_name", [
    ("task.list", "list_tasks"),
    ("task.read", "get_task"),
])
def test_task_query_tool_exceptions_are_current_turn_failures(
    monkeypatch, capability, tool_name
):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def raise_error(*_args, **_kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(coord_mod, tool_name, raise_error)
    entities = (
        {"project_id": "P001"}
        if capability == "task.list"
        else {"task_id": TASK_ID}
    )

    decision = coordinator_agent(_task_query_state(capability, entities))

    assert decision["status"] == "failed"
    assert "RuntimeError" in decision["next_action"]["reason"]
    assert decision["result_turn_id"] == "turn-task"


def test_close_p001_keeps_existing_planning_route(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def select_planning(goal, _profiles, **_kwargs):
        assert "P001" in goal
        return {
            "status": "selected",
            "agent": "planning",
            "reason": "close project",
            "scores": {"planning": 1},
        }

    monkeypatch.setattr(coord_mod, "select_agent", select_planning)
    monkeypatch.setattr(
        coord_mod,
        "list_tasks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Close P001 must not enter task.list")
        ),
    )
    monkeypatch.setattr(
        coord_mod,
        "get_task",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Close P001 must not enter task.read")
        ),
    )

    state = _task_query_state("", {"project_id": "P001"})
    state["goal"] = "Close P001"
    state["user_request"] = "Close P001"

    decision = coordinator_agent(state)

    assert decision["next_action"]["type"] == "delegate"
    assert decision["next_action"]["delegation"]["agent"] == "planning"


def test_task_contract_validators_accept_nullable_task_fields():
    from app.agent.contracts import validate_task_info, validate_task_list

    task = _task_info(
        description=None,
        employee_id=None,
        project_id=None,
        due_date=None,
        created_at=None,
        updated_at=None,
    )
    assert validate_task_info(task) == (True, "")
    assert validate_task_list(
        {"project_id": "P001", "status": None, "tasks": [task]}
    ) == (True, "")
