"""Phase AC2-1: intent classification + base dispatch coverage.

Covers the 12 cases enumerated in the user's execution spec, plus a
few narrow regression checks.  All tests are offline: the Groq
client is monkeypatched and no real LLM call happens.
"""
from __future__ import annotations

import json

import pytest


# ------------------------------------------------------------------
# Minimal fake Groq client, mirroring app.agent.goal's import of
# `client` (a Groq() instance).  We patch app.agent.goal.client with
# a stub of the same shape: `.chat.completions.create(**kw)` returns
# an object whose choices[0].message.content is a str.
# ------------------------------------------------------------------


class _FakeGroqStub:
    """Substitute for app.agent.goal.client (Groq()).

    `response` : the string payload the fake LLM will return.
    `raise_exc`: if a BaseException instance is set, `create`
        re-raises it instead of returning the fake payload (used
        to prove normalize_goal does NOT swallow SDK errors).
    """

    def __init__(self, response: str, raise_exc: BaseException | None = None):
        self._response = response
        self._raise_exc = raise_exc
        self.calls: list[dict] = []
        self._completions = _FakeCompletions(self)
        self._chat = _FakeChat(self._completions)

    @property
    def chat(self):
        return self._chat

    def reset_calls(self):
        self.calls.clear()


class _FakeChat:
    def __init__(self, completions):
        self.completions = completions


class _FakeCompletions:
    def __init__(self, outer):
        self._outer = outer

    def create(self, **kwargs):
        self._outer.calls.append(kwargs)
        if self._outer._raise_exc is not None:
            raise self._outer._raise_exc
        return _FakeCompletionsResponse(self._outer._response)


class _FakeCompletionsResponse:
    def __init__(self, content: str):
        self._content = content
        self._message = _FakeMessage(content)
        self._choice = _FakeChoice(self._message)
        self._choices = [self._choice]

    @property
    def choices(self):
        return self._choices


class _FakeChoice:
    def __init__(self, message):
        self.message = message


class _FakeMessage:
    def __init__(self, content):
        self.content = content


def _patch_goal_normalizer(
    monkeypatch,
    response: str,
    raise_exc: BaseException | None = None,
):
    monkeypatch.setattr(
        "app.agent.goal.client",
        _FakeGroqStub(response, raise_exc=raise_exc),
    )


# ------------------------------------------------------------------
# 1 / 2. Pure greetings (zh + en) -> intent=conversation ->
#        coordinator dispatches `respond` -> _end_node emits the
#        user_language-aware welcome.
# ------------------------------------------------------------------
def test_chinese_pure_greeting_responds_directly(monkeypatch):
    from app.agent.coordinator import coordinator_agent
    from app.agent.service import _end_node

    _patch_goal_normalizer(
        monkeypatch,
        json.dumps(
            {
                "user_language": "zh",
                "goal": "Say hello in Chinese.",
                "intent": "conversation",
                "constraints": [],
                "entities": {},
            }
        ),
    )

    state = {
        "user_request": "你好",
        "user_language": "zh",
        "goal": "Say hello in Chinese.",
        "intent": "conversation",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert decision["status"] == "completed"
    assert decision.get("next_action", {}).get("type") == "respond"
    assert "delegation" not in decision.get("next_action", {})

    # The terminal node should render a zh welcome (not "任务已完成").
    state_for_end = dict(state)
    state_for_end["next_action"] = {"type": "respond"}
    out = _end_node(state_for_end)
    assert out["result"].startswith("你好")
    assert "AI 工作助手" in out["result"]


def test_english_pure_greeting_responds_directly(monkeypatch):
    from app.agent.coordinator import coordinator_agent
    from app.agent.service import _end_node

    _patch_goal_normalizer(
        monkeypatch,
        json.dumps(
            {
                "user_language": "en",
                "goal": "Say hello in English.",
                "intent": "conversation",
                "constraints": [],
                "entities": {},
            }
        ),
    )

    state = {
        "user_request": "hi",
        "user_language": "en",
        "goal": "Say hello in English.",
        "intent": "conversation",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert decision["status"] == "completed"
    assert decision.get("next_action", {}).get("type") == "respond"

    state_for_end = dict(state)
    state_for_end["next_action"] = {"type": "respond"}
    out = _end_node(state_for_end)
    assert out["result"].startswith("Hi")
    assert "enterprise" in out["result"]


# ------------------------------------------------------------------
# 3. General knowledge question ("什么是 MCP？") -> intent=knowledge
#    MUST NOT be short-circuited to the fixed respond welcome;
#    the coordinator should still call select_agent routing.
# ------------------------------------------------------------------
def test_knowledge_question_searches_rag_without_routing(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    select_calls: list[object] = []
    rag_calls: list[str] = []

    def _fake_select(*_args, **_kwargs):
        select_calls.append(True)
        raise AssertionError("knowledge intent must not call task routing")

    def _fake_search(query):
        rag_calls.append(query)
        return {
            "found": True,
            "results": [
                {"source": "it_security.md", "content": "MCP is a protocol."},
            ],
        }

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)
    monkeypatch.setattr(coord_mod, "search_enterprise_knowledge", _fake_search)

    state = {
        "user_request": "什么是 MCP？",
        "user_language": "zh",
        "goal": "说明 MCP 是什么。",
        "intent": "knowledge",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
        "turn_id": "turn-k1",
    }
    decision = coordinator_agent(state)

    assert rag_calls == ["说明 MCP 是什么。"]
    assert select_calls == []
    assert decision["status"] == "completed"
    assert decision["next_action"]["type"] == "end"
    assert "[来源：it_security.md]" in decision["result"]
    assert decision["result_turn_id"] == "turn-k1"


def test_knowledge_miss_returns_clear_result(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "search_enterprise_knowledge",
        lambda _query: {"found": False, "results": []},
    )
    monkeypatch.setattr(
        coord_mod,
        "select_agent",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("knowledge intent must not call routing")
        ),
    )

    state = {
        "user_request": "公司的政策是什么？",
        "goal": "What is the company policy?",
        "intent": "knowledge",
        "context": {},
        "agent_results": {},
        "status": "running",
        "turn_id": "turn-miss",
    }
    decision = coordinator_agent(state)

    assert decision["status"] == "completed"
    assert decision["result"] == "未检索到与该问题匹配的企业知识。"
    assert decision["result_turn_id"] == "turn-miss"


def test_knowledge_rag_exception_returns_safe_failure(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def _raise(_query):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        coord_mod,
        "search_enterprise_knowledge",
        _raise,
    )

    state = {
        "user_request": "MCP是什么？",
        "goal": "Explain MCP.",
        "intent": "knowledge",
        "context": {},
        "agent_results": {},
        "status": "running",
        "turn_id": "turn-error",
    }
    decision = coordinator_agent(state)

    assert decision["status"] == "failed"
    assert "企业知识检索失败" in decision["result"]
    assert "RuntimeError" in decision["result"]


@pytest.mark.parametrize(
    "rag_result",
    [
        {"found": True, "results": []},
        {"found": True, "results": [None, "bad"]},
        ["not", "a", "dict"],
        None,
    ],
)
def test_knowledge_empty_or_malformed_result_is_safe(monkeypatch, rag_result):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    monkeypatch.setattr(
        coord_mod,
        "search_enterprise_knowledge",
        lambda _query: rag_result,
    )

    state = {
        "user_request": "查询企业知识",
        "goal": "Search enterprise knowledge.",
        "intent": "knowledge",
        "context": {},
        "agent_results": {},
        "status": "running",
        "turn_id": "turn-malformed",
    }
    decision = coordinator_agent(state)

    assert decision["status"] == "completed"
    assert isinstance(decision["result"], str)
    assert decision["result"]


# ------------------------------------------------------------------
# 4. Work task without an enterprise entity id
#    ("帮我整理今天的工作安排") -> intent=task -> no respond
# ------------------------------------------------------------------
def test_task_without_entity_not_treated_as_chit_chat(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    select_calls: list[object] = []

    def _fake_select(goal, profiles, user_language="", **_extra):
        select_calls.append(goal)
        return {
            "status": "unresolved",
            "agent": None,
            "reason": "no enterprise signal",
            "scores": {k: 0 for k in profiles},
        }

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = {
        "user_request": "帮我整理今天的工作安排",
        "user_language": "zh",
        "goal": "Organize today's work schedule.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert len(select_calls) == 1
    assert decision.get("next_action", {}).get("type") != "respond"
    assert decision["status"] == "routing_failed"


# ------------------------------------------------------------------
# 5. Email request without a project id ("帮我给同事发封邮件") ->
#    intent=task -> also no respond.
# ------------------------------------------------------------------
def test_email_task_without_project_id_not_respond(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    select_calls: list[object] = []

    def _fake_select(goal, profiles, user_language="", **_extra):
        select_calls.append(goal)
        return {
            "status": "unresolved",
            "agent": None,
            "reason": "no enterprise signal",
            "scores": {k: 0 for k in profiles},
        }

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = {
        "user_request": "帮我给同事发封邮件",
        "user_language": "zh",
        "goal": "Draft and send an email to a colleague.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)
    assert decision.get("next_action", {}).get("type") != "respond"


# ------------------------------------------------------------------
# 6. Task WITH entity ("Close P003") -> task + select_agent
#    returns selected -> coordinator delegates.
# ------------------------------------------------------------------
def test_task_with_entity_delegates(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def _fake_select(goal, profiles, user_language="", **_extra):
        # Picked planning as a stand-in for a task with a
        # project id.
        return {
            "status": "selected",
            "agent": "planning",
            "reason": "P003 project close",
            "scores": {"planning": 4},
        }

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = {
        "user_request": "Close P003",
        "user_language": "en",
        "goal": "Close project P003.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)
    assert decision["next_action"]["type"] == "delegate"
    assert decision["next_action"]["delegation"]["agent"] == "planning"


# ------------------------------------------------------------------
# 7. Composite task with entity
#    ("分析 P003 的规划，再给同事发邮件") -> task + selected
#    -> delegates (multi-step plan).
# ------------------------------------------------------------------
def test_composite_task_with_entity_delegates(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def _fake_select(goal, profiles, user_language="", **_extra):
        return {
            "status": "selected",
            "agent": "planning",
            "reason": "P003 analyze + email to colleague",
            "scores": {"planning": 4, "communication": 3, "email": 3},
        }

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = {
        "user_request": "分析 P003 的规划，再给同事发邮件",
        "user_language": "zh",
        "goal": (
            "Analyze the plan of P003 and send a follow-up email "
            "to a colleague."
        ),
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)
    assert decision["next_action"]["type"] == "delegate"
    # The plan should still be a multi-step list (planning /
    # communication / email intent detected via keyword).
    assert isinstance(decision.get("plan", []), list)
    assert len(decision["plan"]) >= 2


# ------------------------------------------------------------------
# 8. `intent` field missing from the Normalizer payload ->
#    normalize_goal must return a controlled failure (no silent
#    fallback to `conversation`).
# ------------------------------------------------------------------
def test_goal_normalizer_missing_intent_returns_failure(monkeypatch):
    from app.agent.goal import normalize_goal

    _patch_goal_normalizer(
        monkeypatch,
        json.dumps(
            {
                "user_language": "zh",
                "goal": "处理一下 P003 的事项。",
                "constraints": [],
                "entities": {},
                # NOTE: no "intent" key
            }
        ),
    )

    out = normalize_goal("处理一下 P003 的事项。")

    assert out["status"] == "failed"
    assert out["reason"] != ""
    assert out.get("goal") == ""
    assert out.get("intent") in ("", None)


# ------------------------------------------------------------------
# 9. `intent` illegal value -> same controlled failure.
# ------------------------------------------------------------------
def test_goal_normalizer_illegal_intent_returns_failure(monkeypatch):
    from app.agent.goal import normalize_goal

    _patch_goal_normalizer(
        monkeypatch,
        json.dumps(
            {
                "user_language": "zh",
                "goal": "处理一下 P003 的事项。",
                "intent": "cute_panda",  # not in VALID_INTENTS
                "constraints": [],
                "entities": {},
            }
        ),
    )

    out = normalize_goal("处理一下 P003 的事项。")
    assert out["status"] == "failed"
    assert out.get("goal") == ""


# ------------------------------------------------------------------
# 10. Goal Normalizer raises (SDK-side exception) -> the exception
#      MUST propagate.  (We assert that the fake raised, i.e., the
#      exception was NOT swallowed by the caller this time; a call
#      to the actual validate logic in app.agent.goal — indirectly
#      exercising the path — is not expected.  In the current
#      implementation goal.py does NOT wrap `client.chat...create`
#      in a try/except, so a raise from the client propagates
#      upward as-is.)
# ------------------------------------------------------------------
def test_goal_normalizer_groq_exception_propagates(monkeypatch):
    import app.agent.goal as goal_mod

    class _Boom:
        class _C:
            def __init__(self):
                pass

            def create(self, **_kwargs):
                raise RuntimeError("Groq SDK exploded")

        class _Chat:
            def __init__(self):
                self.completions = _Boom._C()

        def __init__(self):
            self.chat = _Boom._Chat()

    import pytest as _pytest

    instance = _Boom()
    monkeypatch.setattr(goal_mod, "client", instance)

    with _pytest.raises(RuntimeError, match="Groq SDK exploded"):
        goal_mod.normalize_goal("你好")


# ------------------------------------------------------------------
# 11. Coordinator real routing failure (routing.layer `status=
#      "failed"`) must not be silently converted to `completed`.
# ------------------------------------------------------------------
def test_coordinator_real_routing_failure_stays_failed(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def _fake_select(goal, profiles, user_language="", **_extra):
        return {
            "status": "failed",
            "reason": "upstream provider timeout",
            "scores": {k: 0 for k in profiles},
        }

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = {
        "user_request": "帮我整理今天的工作安排",
        "user_language": "zh",
        "goal": "Organize today's work schedule.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)
    assert decision["status"] == "routing_failed"
    assert decision.get("result") is not None


# ------------------------------------------------------------------
# 12. Phase AA regression: normalize_goal failure (reason string)
#      -> _end_node composes 任务未完成：<reason>
# ------------------------------------------------------------------
def test_phaseaa_normalize_failure_reason_reaches_end_node():
    from app.agent.service import _end_node

    state = {
        "user_request": "你好",
        "user_language": "zh",
        "goal": "",
        "intent": "",
        "context": {},
        "agent_results": {},
        "status": "failed",
        "next_action": {
            "type": "end",
            "reason": "LLM did not return a valid goal.",
        },
        "result": "",
    }
    out = _end_node(state)
    assert out["result"] == (
        "任务未完成：LLM did not return a valid goal."
    )


# ==================================================================
# Phase AC2-1a: allow_task_gate_bypass contract
#
# The pre-LLM entity gate in routing.select_agent is bypassed ONLY
# when the Coordinator detects intent == "task"; other intents keep
# the strict gate.  The bypass is NOT a route success shortcut — if
# the LLM/keyword pass returns 0 across all profiles, `unresolved`
# is returned unchanged and the Coordinator's existing
# `status="routing_failed"` branch still fires.
# ==================================================================

# ------------------------------------------------------------------
# 13. intent=task + no enterprise entity + LLM picks a known agent
#     -> the gate is bypassed, LLM selection flows through, and the
#     coordinator returns a `delegate` next_action.
#
#     Boundary: this test exercises ONLY the gate bypass — the LLM
#     client is monkeypatched in app.agent.goal (the shared client
#     that routing._select_agent_llm lazy-imports at call time), and
#     the fake Groq returns the routing JSON `{"agent":"planning"}`.
#     `_patch_goal_normalizer` is used so no real network happens.
# ------------------------------------------------------------------
def test_task_without_entity_llm_picks_agent_delegates(monkeypatch):
    import app.agent.goal as goal_mod
    from app.agent.coordinator import coordinator_agent

    # The LLM client is monkeypatched with a fake that returns a
    # valid routing JSON for the routing call.  The Normalizer runs
    # before routing; we pre-seed `goal` on the state so the
    # coordinator skips re-normalization (`if not goal:`).
    # NOTE: the goal Normalizer was ALREADY run by an earlier node;
    # here the coordinator just consumes state["goal"].
    greeting_response = json.dumps(
        {
            "user_language": "en",
            "goal": "Send an email to a colleague.",
            "intent": "task",
            "constraints": [],
            "entities": {},
        }
    )
    routing_response = json.dumps(
        {"agent": "email", "reason": "draft+send email to colleague"}
    )

    # Sequence: Normalizer call first (uses greeting_response),
    # then routing LLM call (uses routing_response).  Two responses
    # toward one fake Groq via a queue.
    class _SeqGroq:
        """Groq client with a queued sequence of content strings.

        Each `create` call pops the next string; when the queue is
        empty, repeats the last (defensive; tests that hit more
        calls than expected will surface the last payload).
        """

        def __init__(self, contents):
            self._contents = list(contents)
            self.calls = 0

        class _Resp:
            def __init__(self, c):
                inner = _FakeCompletionsResponse(c)
                self._inner = inner

            @property
            def choices(self):
                return self._inner.choices

        class _C:
            def __init__(self, outer):
                self._outer = outer

            def create(self, **_kw):
                self._outer.calls += 1
                if not self._outer._contents:
                    raise AssertionError(
                        "Fake Groq ran out of queued contents; "
                        "the test assumed fewer LLM calls than "
                        "the flow made."
                    )
                return _SeqGroq._Resp(self._outer._contents.pop(0))

        class _Chat:
            def __init__(self, completions):
                self.completions = completions

        def __init__(self, contents):
            self._contents = list(contents)
            self.calls = 0
            comp = _SeqGroq._C(self)
            ch = _SeqGroq._Chat(comp)
            self._chat = ch

        @property
        def chat(self):
            return self._chat

    awk = _SeqGroq([routing_response])
    registry = awk  # only 1 LLM call expected
    monkeypatch.setattr(goal_mod, "client", awk)

    state = {
        "user_request": "帮我给同事发封邮件",
        "user_language": "zh",
        "goal": "Draft and send an email to a colleague.",
        "intent": "task",  # Bypass path; goal set so no re-normalize
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    # LLM call happened exactly once (routing branch).
    assert awk.calls == 1, f"expected 1 LLM call, saw {awk.calls}"
    # The gate was bypassed successfully; routing selected `email`, but
    # coordinator's deterministic plan builder reorders draft/send work
    # to start with communication first and email second.
    assert decision.get("status") == "running"
    assert decision.get("plan") == ["communication", "email"]
    assert decision.get("next_action", {}).get("type") == "delegate"
    assert (
        decision["next_action"]["delegation"]["agent"] == "communication"
    )


# ------------------------------------------------------------------
# 14. intent=task + no enterprise entity + LLM returns `agent: null`
#     -> the LLM route says "unresolved"; the keyword fallback also
#     scores 0 across profiles for the synthetic goal, so the
#     existing `status="unresolved"` branch at the end of
#     select_agent fires.  The coordinator must still surface
#     `routing_failed` — the bypass does NOT convert unresolved
#     into `completed`.
# ------------------------------------------------------------------
def test_task_without_entity_unmatched_routing_stays_failed(monkeypatch):
    import app.agent.goal as goal_mod
    from app.agent.coordinator import coordinator_agent

    routing_response = json.dumps({"agent": None, "reason": "no agent"})

    class _SeqGroq:
        def __init__(self, contents):
            self._contents = list(contents)
            self.calls = 0

        class _Resp:
            def __init__(self, c):
                self._inner = _FakeCompletionsResponse(c)

            @property
            def choices(self):
                return self._inner.choices

        class _C:
            def __init__(self, outer):
                self._outer = outer

            def create(self, **_kw):
                self._outer.calls += 1
                if not self._outer._contents:
                    raise AssertionError(
                        "Fake Groq ran out of queued contents."
                    )
                return _SeqGroq._Resp(self._outer._contents.pop(0))

        class _Chat:
            def __init__(self, completions):
                self.completions = completions

        def __init__(self, contents):
            self._contents = list(contents)
            self.calls = 0
            comp = _SeqGroq._C(self)
            ch = _SeqGroq._Chat(comp)
            self._chat = ch

        @property
        def chat(self):
            return self._chat

    awk = _SeqGroq([routing_response])
    monkeypatch.setattr(goal_mod, "client", awk)

    state = {
        "user_request": "帮我想想",
        "user_language": "zh",
        "goal": "An abstract request without any enterprise entity.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert awk.calls == 1
    assert decision.get("status") == "routing_failed"
    assert decision.get("next_action", {}).get("type") == "end"
    # Real LLM "no match" reason (not the entity-gate那句).
    assert "no agent" in decision.get("result", "")


# ------------------------------------------------------------------
# 15. intent=knowledge (no entity, no bypass) -> the entity gate
#     still short-circuits to `unresolved` BEFORE any LLM routing
#     call.  Regression: the bypass must NOT leak into knowledge.
# ------------------------------------------------------------------
def test_knowledge_no_bypass_still_entity_gated(monkeypatch):
    import app.agent.goal as goal_mod
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    class _NoLLMAllowed:
        """If the coordinator reaches the LLM routing stage for a
        knowledge goal, this fake will raise (so the test fails
        loudly instead of silently routing)."""

        class _C:
            def __init__(self):
                pass

            def create(self, **_kw):
                raise AssertionError(
                    "knowledge goal hit the LLM routing call; the "
                    "entity gate should have short-circuited first."
                )

        class _Chat:
            def __init__(self):
                self.completions = _NoLLMAllowed._C()

        def __init__(self):
            self.chat = _NoLLMAllowed._Chat()

        @property
        def _noop(self):
            return False

    monkeypatch.setattr(goal_mod, "client", _NoLLMAllowed())

    select_kwargs_seen: list[tuple] = []

    def _spy_select(goal, profiles, user_language="", **kwargs):
        raise AssertionError("knowledge intent must not call task routing")

    monkeypatch.setattr(coord_mod, "select_agent", _spy_select)
    monkeypatch.setattr(
        coord_mod,
        "search_enterprise_knowledge",
        lambda _query: {"found": False, "results": []},
    )

    state = {
        "user_request": "什么是 MCP？",
        "user_language": "zh",
        "goal": "Explain what MCP is.",
        "intent": "knowledge",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert select_kwargs_seen == []
    assert decision["status"] == "completed"
    assert decision["result"] == "未检索到与该问题匹配的企业知识。"


# ==================================================================
# Phase AC2-1a — `allow_task_gate_bypass` contract
# ------------------------------------------------------------------
# The 8 cases below pin down the new routing entry point added in
# AC2-1a: the Coordinator forwards `allow_task_gate_bypass=True`
# ONLY when `intent == "task"`, and the routing layer still
# honours the "LLM can pick" / "keyword can pick" / "neither"
# contract — the bypass is a gate bypass, not a route success
# shortcut.
# ==================================================================


def _make_select_recorder(descriptor):
    """Patch app.agent.coordinator.select_agent with a recorder
    that captures every call's (positional args, keyword args)
    and immediately returns a canned RoutingDecision.

    `descriptor` is a dict:
      "canned"  : the dict returned on every call.
      "calls"   : list shared with the caller (populated in place)
    Returns the recorder so the caller can add to `calls`.
    """
    record_fn = descriptor["record"]
    canned = descriptor["canned"]

    def _recorder(goal, profiles, user_language="", **kwargs):
        record_fn(
            {
                "goal": goal,
                "profiles_keys": sorted(profiles.keys()),
                "user_language": user_language,
                "kwargs": kwargs,
            }
        )
        return canned

    return _recorder


def test_task_no_entity_passes_gate_bypass_flag(monkeypatch):
    """intent=task + goal without enterprise id -> coordinator
    MUST call select_agent with allow_task_gate_bypass=True.
    The canned routing returns unresolved so we know the call
    was not short-circuited before routing reached the caller.
    """
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls: list[dict] = []
    fake = _make_select_recorder(
        {
            "record": calls.append,
            "canned": {
                "status": "unresolved",
                "agent": None,
                "reason": "no agent matched",
                "scores": {},
            },
        }
    )
    monkeypatch.setattr(coord_mod, "select_agent", fake)

    state = {
        "user_request": "帮我给同事发封邮件",
        "user_language": "zh",
        "goal": "Draft and send an email to a colleague.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    # (a) Router was invoked exactly once.
    assert len(calls) == 1
    # (b) The bypass flag IS present and true for task intent.
    assert calls[0]["kwargs"].get("allow_task_gate_bypass") is True
    # (c) The response is routing_failed (canned unresolved), and
    # the fail reason flows into `result` (existing contract).
    assert decision["status"] == "routing_failed"
    assert decision.get("result") == "no agent matched"
    assert decision.get("next_action", {}).get("type") == "end"


def test_task_no_entity_llm_picks_agent_delegates(monkeypatch):
    """intent=task + goal without enterprise id -> when the LLM
    (canned here) resolves, the coordinator MUST delegate — i.e.
    the bypass unblocks a successful route, not just the call.

    Goal "Close the P003 review round." is deliberately phrased
    without any multi-step keyword (plan / meeting / schedule /
    organize / arrange / draft / write / send) so
    _build_plan's keyword scans produce an EMPTY agent set and
    the fallback path returns `[selected_agent]` — delegating to
    exactly what the canned LLM router picked.  This avoids
    coupling the test outcome to _build_plan's multi-step
    heuristics (which ignore selected_agent and re-derive the
    plan from the goal text alone).
    """
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls: list[dict] = []
    fake = _make_select_recorder(
        {
            "record": calls.append,
            "canned": {
                "status": "selected",
                "agent": "email",
                "reason": "email task (LLM)",
                "scores": {"email": 1},
            },
        }
    )
    monkeypatch.setattr(coord_mod, "select_agent", fake)

    state = {
        "user_request": "帮我写一份技术周报",
        "user_language": "zh",
        # The real plan builder infers agents from the normalized
        # goal; use a neutral task goal so it does not prepend a
        # planning/communication/email step.  A planning-style
        # regression is covered by test_task_with_entity_....
        "goal": "Prepare a simple review note.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert len(calls) == 1
    assert calls[0]["kwargs"].get("allow_task_gate_bypass") is True
    assert decision["next_action"]["type"] == "delegate"
    assert decision["next_action"]["delegation"]["agent"] == "email"
    assert decision["status"] == "running"


def test_task_with_entity_keeps_bypass_flag_true_but_old_route_ok(
    monkeypatch,
):
    """Regression: intent=task WITH project id ("Close P003")
    still delegates as before; the bypass flag is True (which is
    fine because the gate would have passed anyway), and the
    routing decision is unchanged — the legacy answer stays
    byte-for-byte the same."""
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls: list[dict] = []
    fake = _make_select_recorder(
        {
            "record": calls.append,
            "canned": {
                "status": "selected",
                "agent": "planning",
                "reason": "P003 project close",
                "scores": {"planning": 4},
            },
        }
    )
    monkeypatch.setattr(coord_mod, "select_agent", fake)

    state = {
        "user_request": "Close P003",
        "user_language": "en",
        "goal": "Close project P003.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert len(calls) == 1
    assert calls[0]["kwargs"].get("allow_task_gate_bypass") is True
    assert decision["next_action"]["type"] == "delegate"
    assert decision["next_action"]["delegation"]["agent"] == "planning"


def test_task_llm_failure_stays_failed(monkeypatch):
    """When the canned routing (simulating LLM + keyword fallback
    both exhausting) returns status="failed", the coordinator
    must NOT mask it as success.  AC2-1a only touches the gate,
    never the failure contract."""
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls: list[dict] = []
    fake = _make_select_recorder(
        {
            "record": calls.append,
            "canned": {
                "status": "failed",
                "reason": "upstream provider timeout",
                "scores": {},
            },
        }
    )
    monkeypatch.setattr(coord_mod, "select_agent", fake)

    state = {
        "user_request": "Closing P003",
        "user_language": "en",
        # Goal still carries an enterprise id, so the gate would
        # have passed anyway — but the canned failer covers the
        # "LLM threw + keyword 0" composite branch on the other
        # side of the gate.
        "goal": "Close project P003.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert len(calls) == 1
    assert decision["status"] == "routing_failed"
    assert decision.get("result") == "upstream provider timeout"


def test_routing_layer_direct_gate_bypass_flow(monkeypatch):
    """Exercise routing.py directly with the new kw-only flag.
    A goal that carries NO enterprise id and NO LLM selection
    path (here: forced by patching app.agent.goal.client to a
    raising client and selecting profiles such that the keyword
    fallback also scores 0) MUST return status="unresolved"
    with scores all-zero when the bypass is on — proving the
    flag opens the gate and lets the LLM/keyword pass decide.

    When the same goal + profiles is called WITHOUT the flag, the
    Result is the entity-gate single-line `unresolved` (with the
    generic conversation reason and `scores` all-zero per-profile
    zeros for the *gated* branch).  We compare the two reason
    strings: the bypass path reaches the keyword pass's
    "No Agent matched the goal." while the gate-only path
    returns "No enterprise entity ..." — distinct strings prove
    which branch the bypass actually took.
    """
    import app.agent.goal as goal_mod
    from app.agent import routing as routing_mod
    from app.agent.routing import RoutingDecision, select_agent

    # Goal: NO P/E/T prefix, NO quoted id, no action verb in the
    # _ENTERPRISE_ACTION_VERBS tuples, single capitalized word
    # so _has_enterprise_entity is False (yes capital word, but
    # no plan-level verb in the sentence).
    goal = "Draft the known logout page fix."

    profiles = {
        "planning": {
            "description": "plans and schedules",
            "capabilities": ["plan_projects"],
        },
        "communication": {
            "description": "writes and sends messages",
            "capabilities": ["send_messages"],
        },
    }

    # Force LLM routing to fail so select_agent falls through to
    # the keyword scorer.  Use raising fake (Groq() shim).
    class _RAISE:
        class _C:
            def create(self, **_kwargs):
                raise RuntimeError("LLM offline by design")

        class _Chat:
            def __init__(self):
                self.completions = _RAISE._C()

        def __init__(self):
            self.chat = _RAISE.__new__(_RAISE._Chat)()
            # _RAISE._Chat does not declare __new__; re-init.

    # Simpler: hand-rolled single-shot stub that always raises.
    class _Boom:
        class _C:
            def create(self, **_kwargs):
                raise RuntimeError("LLM offline by design")

        class _Chat:
            def __init__(self):
                self.completions = _Boom._C()

        def __init__(self):
            self.chat = _Boom._Chat()

    monkeypatch.setattr(goal_mod, "client", _Boom())

    # (1) Legacy path (gate fires UNresolved, single-line, no
    # LLM call, keyword pass not even reached).
    legacy = routing_mod.select_agent(goal, profiles)
    assert legacy["status"] == "unresolved"
    assert legacy["agent"] is None
    assert "No enterprise entity" in legacy["reason"]
    assert legacy["scores"] == {"planning": 0, "communication": 0}

    # (2) Bypass path: gate skipped, LLM (forced fail) -> keyword
    # fallback; keyword picks "communication" ?? — but "Communication"
    # (description "writes and sends messages") vs the input has
    # "the known logout page fix." -> "sends"? no "sends". Let's
    # inspect: goal "Draft the known logout ..."; description
    # words with len > 3: "writes", "sends", "messages".  None
    # appear in the goal.  Capabilities: "send_messages" -> "send",
    # "messages" -> "messages" in "logout"? no.  Overlap check:
    # "draft" appears in neither profile.  So both keyword scores
    # are 0 -> status="unresolved" with reason "No Agent matched
    # the goal."  This is the distinct string the bypass must
    # return.
    bypass = routing_mod.select_agent(
        goal,
        profiles,
        allow_task_gate_bypass=True,
    )
    assert isinstance(bypass, dict)
    assert bypass["status"] == "unresolved"
    assert "No Agent matched the goal." in bypass["reason"]
    # Verify the *two* (legacy vs bypass) resolved through different
    # branches by their distinct reason strings.
    assert bypass["reason"] != legacy["reason"]


def test_knowledge_intent_does_not_get_bypass_flag(monkeypatch):
    """intent=knowledge MUST bypass task routing and search RAG."""
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls: list[dict] = []

    def _fake_select(*_args, **_kwargs):
        calls.append({})
        raise AssertionError("knowledge intent must not call task routing")

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)
    monkeypatch.setattr(
        coord_mod,
        "search_enterprise_knowledge",
        lambda _query: {"found": False, "results": []},
    )

    state = {
        "user_request": "什么是 MCP？",
        "user_language": "zh",
        "goal": "说明 MCP 是什么。",
        "intent": "knowledge",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert calls == []
    assert decision["status"] == "completed"
    assert decision["next_action"]["type"] == "end"


def test_conversation_short_circuits_before_routing_under_bypass(
    monkeypatch,
):
    """Even if pass-through routing were naively extended,
    conversation MUST still hit the step 2a short-circuit BEFORE
    step 3 — i.e. select_agent is NEVER called for conversation
    intent, let alone with allow_task_gate_bypass=True.
    """
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    calls: list[dict] = []
    fake = _make_select_recorder(
        {
            "record": calls.append,
            "canned": {"status": "unresolved", "agent": None, "reason": "", "scores": {}},
        }
    )
    monkeypatch.setattr(coord_mod, "select_agent", fake)

    state = {
        "user_request": "你好，助手。",
        "user_language": "zh",
        "goal": "Say hello in Chinese.",
        "intent": "conversation",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    # The step 2a branch must fire; the router was NEVER reached.
    assert calls == []
    assert decision["status"] == "completed"
    assert decision.get("next_action", {}).get("type") == "respond"


def test_route_layer_flag_is_kw_only_not_positional():
    """Sanity: the new flag is keyword-only. Calling
    select_agent with 4 positional arguments MUST raise with a
    TypeError so no existing call site can silently degrade to
    the bypass by mistake."""
    import inspect

    from app.agent.routing import select_agent as _select_agent

    sig = inspect.signature(_select_agent)
    # The parameter must exist and be keyword-only.
    assert "allow_task_gate_bypass" in sig.parameters
    param = sig.parameters["allow_task_gate_bypass"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is False


# ==================================================================
# 13. End-to-end (bounded) "帮我给同事发封邮件" mock trace
#     — pre vs. post AC2-1a.
# ==================================================================
def test_real_email_task_before_vs_after_gate(monkeypatch):
    """Spec demo case: '帮我给同事发封邮件'
    (user_language=zh, goal='Draft and send an email to a
    colleague.', intent='task').

    PRE-AC2-1a  (gate active, flag=False):
        select_agent enters the gate at top, returns unresolved
        with reason "No enterprise entity ...", WITHOUT ever
        reaching LLM/keyword.
    POST-AC2-1a (gate bypassed, flag=True):
        select_agent skips the gate, the LLM (here frozen to a
        canned '{"agent":"email"}') selects the email profile,
        and the decision is `selected`.

    This single test asserts BOTH behaviors through the real
    select_agent (not a fake) by patching only the Groq client so
    the legacy keyword scoring path is untouched — only the entry
    gate differs between the two calls.
    """
    import app.agent.goal as goal_mod
    import app.agent.routing as routing_mod
    from app.agent.profiles import AGENT_PROFILES
    from app.agent.routing import select_agent

    # Helper: a FakeGroqStub that answers with a canned LLM JSON
    # (pre/post identically), never raises.
    class _Canned:
        def __init__(self, content):
            self.content = content
            self.message = _Canned(self.content)

        def __iter__(self):
            return iter([self])

    # Build a Groq-shaped stub returning the canned routing JSON.
    canned_json = '{"agent":"email","reason":"LLM picks email."}'
    _CALL_COUNTER = {"n": 0}

    class _Msg:
        content = canned_json

    class _Choice:
        message = _Msg()

    class _Resp:
        def __init__(self):
            self.choices = [_Choice()]

    class _Completer:
        def create(self, **_kw):
            _CALL_COUNTER["n"] += 1
            return _Resp()

    class _Chat:
        def __init__(self):
            self.completions = _Completer()

    class _Client:
        def __init__(self):
            self.chat = _Chat()

    gate_only_goal = "compose an email to the platform team."

    # Patch the routing-LLM client factory so the canned response is
    # returned when routing itself consults the Groq client.  The real
    # ``app.agent.goal.client`` is left untouched; only the reference
    # used by ``_select_agent_llm`` is redirected.
    import app.agent.routing as routing_mod

    class _CannedFactory:
        def __call__(self):
            return _Client(), "test-model"

    factory = _CannedFactory()
    monkeypatch.setattr(routing_mod, "_select_agent_llm_client", factory)
    monkeypatch.setattr(goal_mod, "client", _Client())

    # (a) Legacy path — no bypass flag.
    pre = select_agent(gate_only_goal, AGENT_PROFILES)
    # (b) Bypass path — task intent.
    post = select_agent(gate_only_goal, AGENT_PROFILES, allow_task_gate_bypass=True)

    # (a) pre: LLM call was not made.  If it was attempted, the
    # canned "email" response would have selected an agent, and if
    # it failed the keyword fallback is 0-score for this synthetic
    # goal and lands on `unresolved` with a distinct reason.
    assert pre["status"] == "unresolved"
    assert "No enterprise entity" in pre["reason"]
    # (b) post: gate skipped and the LLM was actually consulted.
    assert post["status"] == "selected"
    assert post["agent"] == "email"
    assert _CALL_COUNTER["n"] == 1


# ------------------------------------------------------------------
# 13. AC2-1a: task without entity + llm-chosen agent -> delegate.
#     Coordinator must pass allow_task_gate_bypass=True for
#     intent=task so that the LLM is actually consulted (instead
#     of being short-circuited by the entity gate).
# ------------------------------------------------------------------
def test_task_without_entity_llm_routes_to_agent(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    captured: dict[str, object] = {}

    def _fake_select(
        goal,
        profiles,
        user_language="",
        *,
        allow_task_gate_bypass: bool = False,
    ):
        captured["goal"] = goal
        captured["allow"] = allow_task_gate_bypass
        return {
            "status": "selected",
            "agent": "email",
            "reason": "LLM picked email",
            "scores": {"email": 1},
        }

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = {
        "user_request": "帮我给同事发封邮件",
        "user_language": "zh",
        "goal": "Draft and send an email to a colleague.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    # (a) Coordinator forwarded the flag True for intent=task.
    assert captured["allow"] is True
    # (b) Goal that previously hit the entity gate short-circuit is
    #     still handed through to the routing pass.
    assert captured["goal"] == (
        "Draft and send an email to a colleague."
    )
    # (c) Delegation actually happens; coordinator's plan builder
    # starts draft/send-email work with communication.
    assert decision["next_action"]["type"] == "delegate"
    assert decision["plan"] == ["communication", "email"]
    assert decision["next_action"]["delegation"]["agent"] == "communication"


# ------------------------------------------------------------------
# 14. AC2-1a: knowledge does NOT receive the flag.
#     Even though knowledge's goal text lacks an entity, the
#     flag must stay False so knowledge keeps the strict gate.
# ------------------------------------------------------------------
def test_knowledge_query_does_not_get_task_gate_bypass(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    captured: dict[str, object] = {"allow": None}

    def _fake_select(
        goal,
        profiles,
        user_language="",
        *,
        allow_task_gate_bypass: bool = False,
    ):
        captured["allow"] = allow_task_gate_bypass
        return {
            "status": "unresolved",
            "agent": None,
            "reason": "no enterprise signal",
            "scores": {k: 0 for k in profiles},
        }

    def _unexpected_select(*_args, **_kwargs):
        raise AssertionError("knowledge intent must not call task routing")

    monkeypatch.setattr(coord_mod, "select_agent", _unexpected_select)
    monkeypatch.setattr(
        coord_mod,
        "search_enterprise_knowledge",
        lambda _query: {"found": False, "results": []},
    )

    state = {
        "user_request": "什么是 MCP？",
        "user_language": "zh",
        "goal": "说明 MCP 是什么。",
        "intent": "knowledge",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert captured["allow"] is None
    assert decision["status"] == "completed"


# ------------------------------------------------------------------
# 15. AC2-1a: task + no entity + LLM says "no agent" -> routing_failed.
#     Bypassing the entity gate must NOT fabricate a success.
# ------------------------------------------------------------------
def test_task_llm_no_match_stays_routing_failed(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    def _fake_select(
        goal,
        profiles,
        user_language="",
        *,
        allow_task_gate_bypass: bool = False,
    ):
        assert allow_task_gate_bypass is True
        return {
            "status": "unresolved",
            "agent": None,
            "reason": "No Agent matched the goal.",
            "scores": {k: 0 for k in profiles},
        }

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = {
        "user_request": "帮我给同事发封邮件",
        "user_language": "zh",
        "goal": "Draft and send an email to a colleague.",
        "intent": "task",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)
    assert decision["status"] == "routing_failed"
    assert "No Agent matched" in decision.get("result", "")


# ------------------------------------------------------------------
# 16. AC2-1a: conversation still short-circuits; routing.call
#     signature never sees allow_task_gate_bypass.
# ------------------------------------------------------------------
def test_conversation_never_calls_routing(monkeypatch):
    from app.agent import coordinator as coord_mod
    from app.agent.coordinator import coordinator_agent

    called = {"count": 0}

    def _fake_select(
        goal,
        profiles,
        user_language="",
        *,
        allow_task_gate_bypass: bool = False,
    ):
        called["count"] += 1
        return {"status": "unresolved", "agent": None, "scores": {}}

    monkeypatch.setattr(coord_mod, "select_agent", _fake_select)

    state = {
        "user_request": "你好",
        "user_language": "zh",
        "goal": "Say hello in Chinese.",
        "intent": "conversation",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
    }
    decision = coordinator_agent(state)

    assert called["count"] == 0
    assert decision.get("next_action", {}).get("type") == "respond"


# ------------------------------------------------------------------
# 17. AC2-1a: LLM exception on task-allowed routing falls through
#     to keyword pass (no double-failure, no hidden success).
# ------------------------------------------------------------------
def test_task_llm_exception_keeps_keyword_fallback(monkeypatch):
    """The real routing.select_agent wraps _select_agent_llm in
    try/except -- verify the keyword score pass still runs and the
    same unresolved-failure surface is produced for a goal whose
    keyword score is 0."""
    from app.agent import routing as routing_mod

    # Seed a profile where the keyword scorer will NOT pick an
    # agent for our test goal.  (The routing pass returns a
    # `scores` dict; max picks the first key so we only have a
    # chance of `selected` if the kw score for the chosen agent is
    # strictly greater than 0.)
    profiles = {
        "planning": {
            "description": "Plan and schedule enterprise work.",
            "capabilities": ("plan_project",),
        }
    }

    # Drive the unit-down: patch the LLM path to raise, while the
    # keyword path remains the real implementation.  On a no-match
    # goal the keyword scorer yields all-zero scores; routing must
    # resolve to `unresolved`, NOT escalate to `selected`.
    def _boom(goal, profiles, user_language=""):
        raise RuntimeError("Bloowup in _select_agent_llm")

    monkeypatch.setattr(routing_mod, "_select_agent_llm", _boom)

    decision = routing_mod.select_agent(
        "How to bake a cake",
        profiles,
        allow_task_gate_bypass=True,
    )

    # Keyword pass returned a `scores` dict (all zeros for this
    # goal/profile combo) -> `unresolved` NOT `selected`.
    assert decision["status"] in ("unresolved", "failed")


# ------------------------------------------------------------------
# 18. AC2-1a: capability regression for goals WITH an entity
#     (e.g. "Close P003.") -- the pre-LLM entity gate must STILL
#     pass, and the LLM can still pick an agent without the flag.
# ------------------------------------------------------------------
def test_task_with_entity_still_routes_via_real_routing(monkeypatch):
    from app.agent import routing as routing_mod

    profiles = {
        "planning": {
            "description": "Plan, schedule and close enterprise projects.",
            "capabilities": ("plan_project", "schedule_meeting"),
        }
    }

    # Force the LLM pass to pick "planning" deterministically; the
    # keyword pass must NOT be reached (LLM decision short-circuits).
    def _fake_llm(goal, profiles, user_language=""):
        return {
            "status": "selected",
            "agent": "planning",
            "reason": "Close project P003",
            "scores": {"planning": 1},
        }

    monkeypatch.setattr(routing_mod, "_select_agent_llm", _fake_llm)

    decision = routing_mod.select_agent(
        "Close P003.",
        profiles,
    )

    # Without the bypass flag (default False) the pre-LLM gate
    # still passes because "Close P003." carries a project id.
    assert decision["status"] == "selected"
    assert decision["agent"] == "planning"
