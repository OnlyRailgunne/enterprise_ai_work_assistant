"""
Regression tests for cross-request result isolation on the same
thread_id.

The tests run the real LangGraph `_build_graph(...)` with an in-memory
checkpointer so that two consecutive `invoke` calls share the same
checkpoint chain. They only stub LLM-ish / business sub-agent boundaries
(`normalize_goal`, `planning_agent`, `send_email`-side effects through
existing pure functions) so the graph node order, routing and state
merge behavior remain exercised.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import app.agent.service as svc_mod
from app.agent.state import CoordinatorState
from langgraph.checkpoint.memory import MemorySaver


def _state_for_graph(
    user_request: str,
    turn_id: str,
    thread_id: str = "isolation-thread",
) -> CoordinatorState:
    return {
        "thread_id": thread_id,
        "user_request": user_request,
        "user_language": "zh",
        "intent": "",
        "goal": "",
        "context": {},
        "active_agents": [],
        "delegations": [],
        "agent_results": {},
        "plan": [],
        "current_step": 0,
        "next_action": None,
        "status": "running",
        "result": "",
        "turn_id": turn_id,
        "result_turn_id": None,
    }


def _invoke_graph_with_thread(graph: Any, state: CoordinatorState, thread_id: str) -> dict[str, Any]:
    return graph.invoke(state, {"configurable": {"thread_id": thread_id}})


def _run_graph_two_invocations(
    monkeypatch,
    first_request: str,
    second_request: str,
    thread_id: str,
):
    normalize_calls: list[str] = [first_request, second_request]
    turns: list[str] = [uuid4().hex, uuid4().hex]
    saver = MemorySaver()

    def fake_normalize_goal(raw_request: str) -> dict[str, Any]:
        idx = normalize_calls.index(raw_request)
        if raw_request == "Close P003":
            return {
                "status": "success",
                "goal": "Close project P003",
                "user_language": "zh",
                "intent": "task",
                "constraints": [],
                "entities": {"project_id": "P003"},
            }
        if raw_request == "Close P004":
            return {
                "status": "success",
                "goal": "Close project P004",
                "user_language": "zh",
                "intent": "task",
                "constraints": [],
                "entities": {"project_id": "P004"},
            }
        if raw_request in ("什么是 MCP？", "知识问题"):
            return {
                "status": "success",
                "goal": raw_request,
                "user_language": "zh",
                "intent": "knowledge",
                "constraints": [],
                "entities": {},
            }
        return {
            "status": "success",
            "goal": "conversation",
            "user_language": "zh",
            "intent": "conversation",
            "constraints": [],
            "entities": {},
        }

    monkeypatch.setattr(
        "app.agent.goal.normalize_goal",
        fake_normalize_goal,
    )

    def fake_planning_agent(delegation: dict[str, Any]) -> dict[str, Any]:
        goal = delegation.get("goal", "")
        if "P003" in goal:
            result = {
                "type": "work_plan",
                "data": {"error": "Project 'P003' not found."},
            }
        else:
            result = {
                "type": "work_plan",
                "data": {"project_id": "P004", "status": "closed"},
            }
        return {
            "agent": "planning",
            "status": "completed",
            "result": result,
            "next_action": {"type": "end"},
        }

    monkeypatch.setattr(
        "app.agent.service.planning_agent",
        fake_planning_agent,
    )
    svc_mod.rebuild_graph(saver)

    graph = svc_mod._get_graph()
    first_output = _invoke_graph_with_thread(
        graph,
        _state_for_graph(first_request, turns[0], thread_id),
        thread_id,
    )

    checkpoint_tuple = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    assert checkpoint_tuple is not None, (
        "First turn must leave a checkpoint on the same thread before the second request."
    )
    checkpoint_value = getattr(checkpoint_tuple, "checkpoint", {}) or {}
    channel_values = checkpoint_value.get("channel_values") or {}
    assert "P003" in str(channel_values.get("result", "")), (
        "First turn must leave a stale-looking checkpoint result on the same thread."
    )

    second_output = _invoke_graph_with_thread(
        graph,
        _state_for_graph(second_request, turns[1], thread_id),
        thread_id,
    )

    return first_output, second_output


def test_same_thread_task_then_conversation_no_result_leak(monkeypatch):
    """After a task failure, a later conversation turn must not return the stale result."""
    first, second = _run_graph_two_invocations(
        monkeypatch,
        "Close P003",
        "你好",
        "thread-task-then-conv",
    )

    assert "P003" in str(first.get("result", "")), first
    assert "P003" not in str(second.get("result", "")), second
    assert (
        second.get("result")
        == "你好！我是你的企业 AI 工作助手，可以帮你处理项目、任务和邮件审批。请告诉我具体需求。"
    )
    assert (second.get("next_action") or {}).get("type") == "respond", second


def test_same_thread_task_then_knowledge_no_result_leak(monkeypatch):
    """A knowledge turn after a task turn must not inherit the stale task result."""
    first, second = _run_graph_two_invocations(
        monkeypatch,
        "Close P003",
        "什么是 MCP？",
        "thread-task-then-knowledge",
    )

    assert "P003" in str(first.get("result", "")), first
    assert "P003" not in str(second.get("result", "")), second


def test_same_thread_task_then_another_task_no_result_leak(monkeypatch):
    """A second task turn must not inherit the previous task's work_plan."""
    first, second = _run_graph_two_invocations(
        monkeypatch,
        "Close P003",
        "Close P004",
        "thread-task-then-task",
    )

    first_result = first.get("result") or {}
    second_result = second.get("result") or {}
    assert isinstance(first_result, dict), first
    assert isinstance(second_result, dict), second
    assert "P003" in str(first_result), first
    assert "P003" not in str(second_result), second
    assert second_result.get("type") == "work_plan"
    assert second_result.get("data", {}).get("project_id") == "P004"


def test_stale_checkpoint_result_is_not_reused_when_turn_token_mismatches():
    """A checkpoint-restored stale result with a mismatched token must fall
    through to the current turn's contract instead of leaking to /chat."""
    state: CoordinatorState = {
        "status": "running",
        "user_language": "zh",
        "result": {"type": "work_plan", "data": {"error": "Project 'P003' not found."}},
        "turn_id": "turn-current",
        "result_turn_id": "turn-stale",
        "agent_results": {},
        "next_action": {"type": "respond"},
    }
    out = svc_mod._end_node(state)
    assert "P003" not in str(out["result"])
    assert out["result"] == (
        "你好！我是你的企业 AI 工作助手，可以帮你处理项目、任务和邮件审批。请告诉我具体需求。"
    )


def test_current_turn_result_is_reused_when_turn_token_matches():
    """A result produced by the same turn is still honored by `_end_node`."""
    state: CoordinatorState = {
        "status": "completed",
        "user_language": "zh",
        "result": {"type": "work_plan", "data": {"project_id": "P004", "status": "closed"}},
        "turn_id": "turn-current",
        "result_turn_id": "turn-current",
        "agent_results": {},
        "next_action": {"type": "end"},
    }
    out = svc_mod._end_node(state)
    assert out["result"] == {"type": "work_plan", "data": {"project_id": "P004", "status": "closed"}}


def test_same_thread_project_task_then_conversation_results_are_isolated(monkeypatch):
    turns = [uuid4().hex, uuid4().hex, uuid4().hex]
    requests = ["show P001", "List tasks for P001", "你好"]
    normalized_requests = {
        "show P001": {
            "status": "success",
            "goal": "Get project details for P001",
            "user_language": "en",
            "intent": "task",
            "capability": "project.read",
            "constraints": [],
            "entities": {"project_id": "P001"},
        },
        "List tasks for P001": {
            "status": "success",
            "goal": "List tasks for project P001",
            "user_language": "en",
            "intent": "task",
            "capability": "task.list",
            "constraints": [],
            "entities": {
                "project_id": "P001",
                "status_filter_requested": False,
                "status": None,
            },
        },
        "你好": {
            "status": "success",
            "goal": "",
            "user_language": "zh",
            "intent": "conversation",
            "capability": "",
            "constraints": [],
            "entities": {},
        },
    }

    monkeypatch.setattr(
        "app.agent.goal.normalize_goal",
        lambda raw_request: normalized_requests[raw_request],
    )
    monkeypatch.setattr(
        "app.agent.coordinator.get_project",
        lambda project_id: {
            "project_id": project_id,
            "name": "Alpha Project",
            "description": None,
            "status": "active",
            "created_at": None,
            "updated_at": None,
        },
    )
    monkeypatch.setattr(
        "app.agent.coordinator.list_tasks",
        lambda **_kwargs: [{
            "id": str(uuid4()),
            "title": "Prepare project brief",
            "description": None,
            "status": "in_progress",
            "priority": "high",
            "employee_id": None,
            "project_id": "P001",
            "due_date": None,
            "created_at": None,
            "updated_at": None,
        }],
    )

    thread_id = "project-task-conversation"
    saver = MemorySaver()
    svc_mod.rebuild_graph(saver)
    graph = svc_mod._get_graph()

    outputs = [
        _invoke_graph_with_thread(
            graph,
            _state_for_graph(request, turn_id, thread_id),
            thread_id,
        )
        for request, turn_id in zip(requests, turns)
    ]

    assert outputs[0]["result"]["type"] == "project_info"
    assert outputs[0]["result_turn_id"] == turns[0]
    assert outputs[1]["result"]["type"] == "task_list"
    assert outputs[1]["result_turn_id"] == turns[1]
    assert outputs[2]["result_turn_id"] == turns[2]
    assert "P001" not in str(outputs[2]["result"])
    assert "Prepare project brief" not in str(outputs[2]["result"])
    assert outputs[2]["next_action"]["type"] == "respond"


def test_different_threads_are_isolated(monkeypatch):
    """Two thread_ids in the same process must not leak stale results across each other."""
    normalize_calls: list[str] = ["Close P003", "你好"]
    turns = [uuid4().hex, uuid4().hex]

    def fake_normalize_goal(raw_request: str) -> dict[str, Any]:
        if raw_request == "Close P003":
            return {
                "status": "success",
                "goal": "Close project P003",
                "user_language": "zh",
                "intent": "task",
                "constraints": [],
                "entities": {"project_id": "P003"},
            }
        return {
            "status": "success",
            "goal": "conversation",
            "user_language": "zh",
            "intent": "conversation",
            "constraints": [],
            "entities": {},
        }

    monkeypatch.setattr("app.agent.goal.normalize_goal", fake_normalize_goal)

    def fake_planning_agent(delegation: dict[str, Any]) -> dict[str, Any]:
        return {
            "agent": "planning",
            "status": "completed",
            "result": {"type": "work_plan", "data": {"error": "Project 'P003' not found."}},
            "next_action": {"type": "end"},
        }

    monkeypatch.setattr("app.agent.service.planning_agent", fake_planning_agent)
    saver = MemorySaver()
    svc_mod.rebuild_graph(saver)

    graph = svc_mod._get_graph()
    thread_a = "thread-a"
    thread_b = "thread-b"

    out_a = _invoke_graph_with_thread(
        graph,
        _state_for_graph("Close P003", turns[0], thread_a),
        thread_a,
    )
    out_b = _invoke_graph_with_thread(
        graph,
        _state_for_graph("你好", turns[1], thread_b),
        thread_b,
    )

    assert "P003" in str(out_a.get("result", ""))
    assert "P003" not in str(out_b.get("result", ""))
    assert (out_b.get("next_action") or {}).get("type") == "respond"
    assert saver.get_tuple({"configurable": {"thread_id": thread_a}}) is not None
    assert saver.get_tuple({"configurable": {"thread_id": thread_b}}) is not None
