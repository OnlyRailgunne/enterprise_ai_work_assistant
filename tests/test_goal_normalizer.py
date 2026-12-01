"""
Offline tests for the Goal Normalizer contract (app/agent/goal.py).

Scope
-----
Covers the JSON-parsing layer of ``normalize_goal`` with the Groq
``client`` fully mocked so the suite runs without network, API key,
or quota.  The suite verifies:

1. A well-formed JSON response with a valid ``goal`` string returns
   ``status="success"`` and preserves ``user_language`` (regression).
2. A fenced (markdown-wrapped) JSON payload that still parses after
   fence stripping returns ``status="success"`` (B1 defensive-parse
   regression guard).
3. A valid JSON payload whose ``goal`` is missing or non-string, or an
   empty/whitespace-only ``goal`` for non-conversation intents, returns
   ``status="failed"`` (contract is not silently coerced).  Phase 1
   additionally permits ``intent="conversation"`` with an empty ``goal``
   so pure greetings such as "你好" are not rejected when the LLM returns
   a valid conversational contract.
4. A non-JSON response returns ``"LLM returned invalid JSON."`` and an
   empty content returns ``"LLM returned an empty response."``.
5. A Groq SDK exception propagates (no silent swallow) so callers can
   decide whether to surface an API-level failure distinctly from a
   normalizer-contract failure.
"""

from __future__ import annotations

import json as _json
from typing import Any

import pytest

from app.agent import goal as goal_mod


# ============================================================================
# Helper to fake the Groq client.chat.completions.create response
# ============================================================================

class _FakeChoice:
    def __init__(self, content: Any) -> None:
        self._content = content

    @property
    def message(self) -> Any:
        class _Msg:
            content = self._content
        return _Msg()


class _FakeCompletions:
    def __init__(self, content: Any) -> None:
        self._content = content

    def create(self, **_: Any) -> Any:
        class _Resp:
            choices = [_FakeChoice(self._content)]
        return _Resp()


class _FakeChat:
    def __init__(self, content: Any) -> None:
        self.completions = _FakeCompletions(content)


class _FakeClient:
    def __init__(self, content: Any) -> None:
        self.chat = _FakeChat(content)


def _patch_client(monkeypatch, content: Any) -> None:
    monkeypatch.setattr(goal_mod, "client", _FakeClient(content))


# ============================================================================
# Contract tests
# ============================================================================

def test_normalize_success_when_goal_is_valid_string(monkeypatch):
    payload = {
        "user_language": "zh",
        "goal": "Schedule a P001 kickoff with E001 and E002.",
        # Phase AC2-1 added `intent` as a mandatory field on the
        # Normalizer's JSON output.  Pre-AC2-1 this dict did not
        # contain the key at all; the contract now requires the
        # LLM to return exactly one of VALID_INTENTS, so the mock
        # must include a real value to keep exercising the "valid
        # goal" branch (intent is also validated on the success
        # path).
        "intent": "task",
        "constraints": [],
        "entities": {"projects": ["P001"], "employees": ["E001", "E002"]},
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))
    out = goal_mod.normalize_goal("帮我安排 P001 的启动会，参加 E001 和 E002")
    assert out["status"] == "success"
    assert out["user_language"] == "zh"
    assert out["goal"].startswith("Schedule a P001 kickoff")
    assert out["constraints"] == []
    assert out["entities"]["projects"] == ["P001"]


def test_normalize_strips_single_markdown_fence(monkeypatch):
    payload = {
        "user_language": "en",
        "goal": "Close all tasks for P003.",
        # Phase AC2-1: `intent` is now a required field on the
        # LLM's normalized output.  Missing/invalid intent is a
        # hard failure per the new contract; the mock therefore
        # must include a real intent value.
        "intent": "task",
        "constraints": [],
        "entities": {},
    }
    fenced = (
        "```json\n"
        + _json.dumps(payload, ensure_ascii=False)
        + "\n```"
    )
    _patch_client(monkeypatch, fenced)
    out = goal_mod.normalize_goal("Close P003")
    assert out["status"] == "success"
    assert out["goal"] == "Close all tasks for P003."


def test_normalize_allows_conversation_with_empty_goal(monkeypatch):
    payload = {
        "user_language": "zh",
        "goal": "",
        "intent": "conversation",
        "constraints": [],
        "entities": {},
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))
    out = goal_mod.normalize_goal("你好")
    assert out["status"] == "success"
    assert out["intent"] == "conversation"
    assert out["goal"] == ""


def test_normalize_accepts_project_read_capability(monkeypatch):
    payload = {
        "user_language": "en",
        "goal": "Get details of project P001.",
        "intent": "task",
        "capability": "project.read",
        "constraints": [],
        "entities": {"project_id": "P001"},
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))
    out = goal_mod.normalize_goal("Tell me about project P001")
    assert out["status"] == "success"
    assert out["intent"] == "task"
    assert out["capability"] == "project.read"
    assert out["entities"]["project_id"] == "P001"


@pytest.mark.parametrize(
    "capability,entities,user_request",
    [
        (
            "task.list",
            {
                "project_id": "P001",
                "status_filter_requested": False,
                "status": None,
            },
            "List tasks for P001",
        ),
        (
            "task.list",
            {
                "project_id": "P001",
                "status_filter_requested": True,
                "status": "pending",
            },
            "List pending tasks for P001",
        ),
        (
            "task.list",
            {
                "project_id": None,
                "status_filter_requested": False,
                "status": None,
            },
            "List tasks",
        ),
        (
            "task.read",
            {"task_id": "550e8400-e29b-41d4-a716-446655440000"},
            "Show task 550e8400-e29b-41d4-a716-446655440000",
        ),
    ],
)
def test_normalize_accepts_task_query_capabilities(
    monkeypatch, capability, entities, user_request
):
    payload = {
        "user_language": "en",
        "goal": user_request,
        "intent": "task",
        "capability": capability,
        "constraints": [],
        "entities": entities,
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))

    out = goal_mod.normalize_goal(user_request)

    assert out["status"] == "success"
    assert out["intent"] == "task"
    assert out["capability"] == capability
    assert out["entities"] == entities


def test_normalize_preserves_unrecognized_requested_status(monkeypatch):
    payload = {
        "user_language": "en",
        "goal": "List tasks with an unclear status for P001.",
        "intent": "task",
        "capability": "task.list",
        "constraints": [],
        "entities": {
            "project_id": "P001",
            "status_filter_requested": True,
            "status": None,
        },
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))

    out = goal_mod.normalize_goal("List tasks with an unclear status for P001")

    assert out["status"] == "success"
    assert out["capability"] == "task.list"
    assert out["entities"]["status_filter_requested"] is True
    assert out["entities"]["status"] is None


def test_normalize_keeps_close_project_without_read_capability(monkeypatch):
    payload = {
        "user_language": "en",
        "goal": "Close P001",
        "intent": "task",
        "capability": "",
        "constraints": [],
        "entities": {"project_id": "P001"},
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))

    out = goal_mod.normalize_goal("Close P001")

    assert out["status"] == "success"
    assert out["capability"] == ""


def test_normalize_ignores_unknown_capability(monkeypatch):
    payload = {
        "user_language": "en",
        "goal": "Update project P001.",
        "intent": "task",
        "capability": "project.update",
        "constraints": [],
        "entities": {"project_id": "P001"},
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))
    out = goal_mod.normalize_goal("Update P001")
    assert out["status"] == "success"
    assert out["capability"] == ""


def test_normalize_allows_conversation_with_non_empty_goal(monkeypatch):
    payload = {
        "user_language": "en",
        "goal": "Greet the user and ask how to help.",
        "intent": "conversation",
        "constraints": [],
        "entities": {},
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))
    out = goal_mod.normalize_goal("Hello")
    assert out["status"] == "success"
    assert out["intent"] == "conversation"
    assert out["goal"].strip()


@pytest.mark.parametrize(
    "intent",
    [
        "knowledge",
        "task",
        "unrecognized",
    ],
)
def test_normalize_rejects_empty_goal_for_non_conversation_intents(
    monkeypatch, intent: str
):
    payload = {
        "user_language": "zh",
        "goal": "",
        "intent": intent,
        "constraints": [],
        "entities": {},
    }
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))
    out = goal_mod.normalize_goal("你好")
    assert out["status"] == "failed"
    assert out["goal"] == ""
    assert out["intent"] == intent
    assert out["reason"] == "Goal must be a non-empty string for this intent."


@pytest.mark.parametrize(
    "payload,reason",
    [
        # Missing intent entirely.
        (
            {"user_language": "zh", "goal": "Close P003", "constraints": [], "entities": {}},
            "LLM did not return a valid intent.",
        ),
        # Missing goal key entirely.
        (
            {
                "user_language": "zh",
                "intent": "task",
                "constraints": [],
                "entities": {},
            },
            "LLM did not return a valid goal.",
        ),
        # Conversation is the only intent allowed with an empty goal.
        (
            {
                "user_language": "zh",
                "goal": "",
                "intent": "task",
                "constraints": [],
                "entities": {},
            },
            "Goal must be a non-empty string for this intent.",
        ),
        # Whitespace-only goal for task is still rejected.
        (
            {
                "user_language": "zh",
                "goal": "   ",
                "intent": "task",
                "constraints": [],
                "entities": {},
            },
            "Goal must be a non-empty string for this intent.",
        ),
        # Non-string goal (int).
        (
            {
                "user_language": "zh",
                "goal": 42,
                "intent": "task",
                "constraints": [],
                "entities": {},
            },
            "LLM did not return a valid goal.",
        ),
        # Non-string goal (null).
        (
            {
                "user_language": "zh",
                "goal": None,
                "intent": "knowledge",
                "constraints": [],
                "entities": {},
            },
            "LLM did not return a valid goal.",
        ),
        # Invalid intent must fail even when goal is a valid string.
        (
            {
                "user_language": "zh",
                "goal": "Close P003",
                "intent": "chat",
                "constraints": [],
                "entities": {},
            },
            "LLM did not return a valid intent.",
        ),
    ],
)
def test_normalize_rejects_invalid_goal_payload(
    monkeypatch, payload: dict, reason: str
):
    _patch_client(monkeypatch, _json.dumps(payload, ensure_ascii=False))
    out = goal_mod.normalize_goal("Close P003")
    assert out["status"] == "failed"
    assert out["goal"] == ""
    assert out["reason"] == reason


def test_normalize_invalid_json_reason(monkeypatch):
    _patch_client(monkeypatch, "this is not json at all, just prose.")
    out = goal_mod.normalize_goal("hi")
    assert out["status"] == "failed"
    assert out["reason"] == "LLM returned invalid JSON."


def test_normalize_empty_response_reason(monkeypatch):
    _patch_client(monkeypatch, "")
    out = goal_mod.normalize_goal("hi")
    assert out["status"] == "failed"
    assert out["reason"] == "LLM returned an empty response."


def test_normalize_empty_user_request_short_circuits(monkeypatch):
    # Even if the client were to succeed, an empty user_request must not
    # ever hit the LLM path — this contract is enforced before Groq is
    # called.  We raise if the mock is invoked.
    def _boom(**_: Any) -> Any:
        raise AssertionError("client.chat.completions.create must not be called")

    class _ChatBoom:
        class completions:
            create = staticmethod(_boom)

    class _ClientBoom:
        chat = _ChatBoom()

    monkeypatch.setattr(goal_mod, "client", _ClientBoom())
    out = goal_mod.normalize_goal("   ")
    assert out["status"] == "failed"
    assert out["reason"] == "User request is empty."


def test_normalize_raises_on_groq_exception(monkeypatch):
    """The normalizer must NOT silently swallow a Groq SDK exception.

    Contract: an API-level failure (auth, network, rate limit) is an
    internal error distinct from a well-formed model answer that misses
    the gold schema.  Callers (e.g. ``_normalize_node``) currently let
    this exception propagate — that is intentional and we assert it
    here so a future ``try/except Exception: return failed`` does not
    silently change the contract without a test update.
    """

    def _raise(**_: Any) -> Any:
        raise RuntimeError("simulated Groq API failure")

    class _Chat:
        class completions:
            create = staticmethod(_raise)

    class _Client:
        chat = _Chat()

    monkeypatch.setattr(goal_mod, "client", _Client())
    with pytest.raises(RuntimeError, match="simulated Groq API failure"):
        goal_mod.normalize_goal("你好")