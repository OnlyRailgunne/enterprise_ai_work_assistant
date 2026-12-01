import pytest


def _project_read_state(goal, project_id="P001", turn_id="turn-project"):
    entities = {}
    if project_id is not None:
        entities["project_id"] = project_id
    return {
        "user_request": goal,
        "user_language": "en",
        "goal": goal,
        "intent": "task",
        "context": {
            "capability": "project.read",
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
    "goal",
    [
        "show P001",
        "Tell me about project P001",
        "What is the status of P001?",
    ],
)
def test_project_read_success(monkeypatch, goal):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls = []
    monkeypatch.setattr(coord_mod, "get_project", lambda project_id: calls.append(project_id) or {
        "project_id": "P001",
        "name": "Alpha Project",
        "description": "Enterprise AI project",
        "status": "active",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-02T00:00:00",
    })
    monkeypatch.setattr(
        coord_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("project.read must not call select_agent")
        ),
    )

    state = _project_read_state(goal)
    decision = coordinator_agent(state)

    assert calls == ["P001"]
    assert decision["status"] == "completed"
    assert decision["next_action"]["type"] == "end"
    assert decision["result"]["type"] == "project_info"
    assert decision["result"]["data"]["name"] == "Alpha Project"
    assert decision["result_turn_id"] == "turn-project"


def test_project_read_capability_wins_over_knowledge_intent(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls = []
    monkeypatch.setattr(
        coord_mod,
        "get_project",
        lambda project_id: calls.append(project_id) or {
            "project_id": "P001",
            "name": "Alpha Project",
            "description": None,
            "status": "active",
            "created_at": None,
            "updated_at": None,
        },
    )
    monkeypatch.setattr(
        coord_mod,
        "search_enterprise_knowledge",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("project.read must not call enterprise knowledge")
        ),
    )

    state = _project_read_state("Tell me about project P001")
    state["intent"] = "knowledge"
    decision = coordinator_agent(state)

    assert calls == ["P001"]
    assert decision["status"] == "completed"
    assert decision["result"]["type"] == "project_info"


def test_project_read_not_found(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "get_project",
        lambda _project_id: {"error": "Project not found"},
    )
    state = _project_read_state("show P404", "P404")

    decision = coordinator_agent(state)

    assert decision["status"] == "failed"
    assert decision["result"]["type"] == "project_info"
    assert decision["result"]["data"] == {}
    assert "P404" in decision["next_action"]["reason"]
    assert decision["result_turn_id"] == "turn-project"


def test_project_read_missing_project_id(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "get_project",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("missing project ID must not call get_project")
        ),
    )
    state = _project_read_state("Tell me about the project", None)

    decision = coordinator_agent(state)

    assert decision["status"] == "failed"
    assert "project ID" in decision["next_action"]["reason"]


def test_project_read_tool_exception(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def _raise(_project_id):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(coord_mod, "get_project", _raise)
    decision = coordinator_agent(_project_read_state("show P001"))

    assert decision["status"] == "failed"
    assert "RuntimeError" in decision["next_action"]["reason"]
    assert decision["result_turn_id"] == "turn-project"


@pytest.mark.parametrize(
    "tool_result",
    [
        None,
        [],
        {"name": "Missing project ID"},
        {"project_id": "P001", "name": "", "status": "active"},
    ],
)
def test_project_read_format_exception(monkeypatch, tool_result):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "get_project",
        lambda _project_id: tool_result,
    )
    decision = coordinator_agent(_project_read_state("show P001"))

    assert decision["status"] == "failed"
    assert "invalid format" in decision["next_action"]["reason"]


def test_project_read_does_not_enter_planning(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    planning_calls = []
    monkeypatch.setattr(
        coord_mod,
        "get_project",
        lambda _project_id: {
            "project_id": "P001",
            "name": "Alpha Project",
            "description": None,
            "status": "active",
            "created_at": None,
            "updated_at": None,
        },
    )
    monkeypatch.setattr(
        coord_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("project.read must not call routing")
        ),
    )

    state = _project_read_state("Tell me about project P001")
    decision = coordinator_agent(state)

    assert planning_calls == []
    assert decision["result"]["type"] == "project_info"


def test_close_project_does_not_take_project_read_branch(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def _fake_select(goal, profiles, **_kwargs):
        assert "P001" in goal
        return {
            "status": "selected",
            "agent": "planning",
            "reason": "close project",
            "scores": {"planning": 1},
        }

    monkeypatch.setattr(coord_mod, "get_project", lambda *_args: (_ for _ in ()).throw(
        AssertionError("Close P001 must not call project.read")
    ))
    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = _project_read_state("Close P001")
    state["context"]["capability"] = ""
    decision = coordinator_agent(state)

    assert decision["next_action"]["type"] == "delegate"
    assert decision["next_action"]["delegation"]["agent"] == "planning"


def test_project_read_result_does_not_leak_to_greeting(monkeypatch):
    from app.agent.service import _end_node

    stale_project_state = {
        "status": "completed",
        "user_language": "en",
        "result": {
            "type": "project_info",
            "data": {"project_id": "P001", "name": "Alpha Project"},
        },
        "turn_id": "turn-project",
        "result_turn_id": "turn-stale",
        "agent_results": {},
        "next_action": {"type": "respond"},
    }
    out = _end_node(stale_project_state)

    assert "P001" not in str(out["result"])
    assert "Alpha Project" not in str(out["result"])
