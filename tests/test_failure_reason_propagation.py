"""
Failure-reason propagation tests for the /chat -> LangGraph -> Coordinator
chain (Phase AA).

These tests verify the contract that:

1. When the coordinator early-returns on a terminal state (B2 —
   ``coordinator_agent``), the upstream ``next_action.reason`` is
   preserved rather than overwritten by a bare ``{"type": "end"}``
   (LangGraph last-write-wins for scalar fields would otherwise drop
   the reason).
2. When ``_end_node`` (B3b) reaches a terminal failure status, it does
   NOT write ``"任务已完成。"`` — the result must carry the failure
   text so the API response is not mislabelled.
3. When ``chat._extract_failure_reason`` (B3) is called on a graph
   result, it picks the reason from the canonical slot
   (``next_action.reason`` first, then legacy top-level ``reason``).

No network, no DB, no Groq, no LangGraph checkpoint.  These are pure
per-function unit tests against the exact functions that the
``"你好"`` reproduction passed through.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.agent import coordinator as coord_mod
from app.agent import service as svc_mod
from app.api import chat as chat_mod


# ---------------------------------------------------------------------------
# 1.  Coordinator early-return preserves the upstream next_action reason
# ---------------------------------------------------------------------------

def test_coordinator_early_return_preserves_reason():
    """When status="failed" is already set (e.g. by _normalize_node),
    the coordinator MUST return a next_action that carries the
    upstream reason.  This is the B2 fix: the pre-fix code returned
    a bare {"type": "end"} which last-write-wins erased the reason."""
    state = {
        "user_request": "你好",
        "status": "failed",
        "next_action": {"type": "end", "reason": "LLM did not return a valid goal."},
        "agent_results": {},
    }
    result = coord_mod.coordinator_agent(state)
    assert result is not None
    next_action = result.get("next_action")
    assert isinstance(next_action, dict)
    assert next_action.get("type") == "end"
    assert next_action.get("reason") == "LLM did not return a valid goal."


def test_coordinator_early_return_drops_yes_on_missing_reason():
    """If there was no upstream reason, the coordinator still returns
    a well-formed next_action (just without a reason key) — the
    downstream chat endpoint falls back to the generic phrase."""
    state = {
        "user_request": "hi",
        "status": "failed",
        "next_action": {"type": "end"},
        "agent_results": {},
    }
    result = coord_mod.coordinator_agent(state)
    next_action = result.get("next_action")
    assert next_action.get("type") == "end"
    assert "reason" not in next_action


def test_coordinator_early_return_drops_non_string_reason():
    """A weird non-string previous reason (defensive) is dropped too —
    we do not try to stringify into the user-visible text."""
    state = {
        "user_request": "hi",
        "status": "completed",
        "next_action": {"type": "end", "reason": 42},
        "agent_results": {},
    }
    result = coord_mod.coordinator_agent(state)
    next_action = result.get("next_action")
    assert next_action.get("type") == "end"
    assert "reason" not in next_action


# ---------------------------------------------------------------------------
# 2.  _end_node failure path writes a non-"任务已完成" result
# ---------------------------------------------------------------------------

def test_end_node_failure_writes_failure_text():
    state = {
        "status": "failed",
        "result": "",
        "agent_results": {},
        "next_action": {
            "type": "end",
            "reason": "LLM did not return a valid goal.",
        },
    }
    out = svc_mod._end_node(state)
    # Must NOT be the success phrase; MUST carry the reason.
    assert out["result"] != "任务已完成。"
    assert "LLM did not return a valid goal." in out["result"]


def test_end_node_failure_without_reason_writes_generic_phrase():
    state = {
        "status": "failed",
        "result": "",
        "agent_results": {},
        "next_action": {"type": "end"},
    }
    out = svc_mod._end_node(state)
    assert out["result"] != "任务已完成。"
    assert "任务未完成" in out["result"]


def test_end_node_success_path_still_uses_format_final_result():
    """Regression: a completed flow (no agent_results) still falls back
    to the existing _format_final_result contract (which returns
    任务已完成。 for an empty map)."""
    state = {
        "status": "running",
        "result": "",
        "agent_results": {},
        "next_action": {"type": "end"},
    }
    out = svc_mod._end_node(state)
    # _format_final_result({}) == "任务已完成。" — that is the existing
    # success-path contract.
    assert out["result"] == "任务已完成。"


def test_end_node_existing_result_is_unmodified():
    """If the coordinator already wrote a result string, _end_node
    preserves it — a failed coordinator respond-path should not be
    overridden."""
    state = {
        "status": "failed",
        "result": "some existing failure text from coordinator respond",
        "turn_id": "turn-existing",
        "result_turn_id": "turn-existing",
        "agent_results": {},
        "next_action": {"type": "end"},
    }
    out = svc_mod._end_node(state)
    assert out["result"] == "some existing failure text from coordinator respond"


# ---------------------------------------------------------------------------
# 3.  chat._extract_failure_reason reads the canonical slots
# ---------------------------------------------------------------------------

def test_extract_failure_reason_prefers_next_action_reason():
    result: dict[str, Any] = {
        "status": "failed",
        "next_action": {
            "type": "end",
            "reason": "LLM did not return a valid goal.",
        },
        "reason": "legacy-text",
    }
    assert (
        chat_mod._extract_failure_reason(result)
        == "LLM did not return a valid goal."
    )


def test_extract_failure_reason_falls_back_to_legacy_reason():
    result = {
        "status": "failed",
        "reason": "legacy-reason-text",
    }
    assert chat_mod._extract_failure_reason(result) == "legacy-reason-text"


def test_extract_failure_reason_empty_when_both_missing():
    result = {"status": "failed", "next_action": {"type": "end"}}
    assert chat_mod._extract_failure_reason(result) is None


def test_extract_failure_reason_non_dict_returns_none():
    assert chat_mod._extract_failure_reason("not a dict") is None  # ty


def test_extract_failure_reason_truncates_long_reason():
    long_reason = "x" * 600
    result = {"next_action": {"reason": long_reason}}
    out = chat_mod._extract_failure_reason(result)
    assert out is not None
    # _clean_text limits to 500.
    assert len(out) == 500