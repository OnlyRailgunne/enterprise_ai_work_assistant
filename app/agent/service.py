"""
Agent service for the enterprise work assistant.

Bridges the HTTP layer (app.api.chat) and the new multi-agent stack
(coordinator + three SubAgents). The full orchestration lives in a
single LangGraph used purely as an *execution mechanism* for the
Coordinator's stateful loop:

    START → normalize → route → delegate → receive_result → decide_next
        decide_next --(planning/communication/email)--> delegate
        decide_next --(finish/retry)--> coordinator
        decide_next --(awaiting human)--> __interrupt__ --resume--> decide_next

LangGraph is NOT a workflow graph: the graph topology is the fixed
Coordinator loop above, and *which* SubAgent runs next is decided by
the pure ``route_next_action`` function (constraint #8), not by
graph edges. SubAgents stay pure functions
(``delegation -> AgentResult``) -- their internal SubAgentState never
enters the Coordinator state (constraints #2 / #4 / #9).

Public surface is unchanged so ``app.api.chat`` keeps working:
    run_agent(user_request, thread_id)   -> state dict
    resume_agent(approval, thread_id)    -> state dict
On HITL the returned dict carries an ``__interrupt__`` list; on
completion it carries a ``"result"`` string.
"""

import logging
import uuid
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agent.coordinator import CoordinatorState
from app.agent.contracts import (
    AGENT_STATUS_AWAITING_HUMAN,
    AGENT_STATUS_COMPLETED,
    AGENT_STATUS_FAILED,
)
from app.agent.delegation import Delegation
from app.agent.email_agent import email_agent, resume_email_agent
from app.agent.planning_agent import planning_agent
from app.agent.communication_agent import communication_agent
from app.agent.state import (
    CommunicationAgentState,
    PlanningAgentState,
)

# ------------------------------------------------------------------
# Node name constants (referenced by route_next_action / wiring)
# These are *execution* labels for the Coordinator loop, NOT a
# business workflow -- the business decision lives in route_next_action.
# ------------------------------------------------------------------
AGENT_PLANNING = "planning"
AGENT_COMMUNICATION = "communication"
AGENT_EMAIL = "email"
NODE_COORDINATOR = "coordinator"
NODE_NORMALIZE = "normalize"
NODE_ROUTE = "route"
NODE_DECIDE = "decide"
NODE_END = "end"

logger = logging.getLogger(__name__)

_THREAD_KEY = "thread_id"


def _config_thread_id(config: dict[str, Any]) -> str:
    return str((config or {}).get("configurable", {}).get(_THREAD_KEY, "default"))


# ==================================================================
# IN-MEMORY RESUME STORE (option A: single worker, no new PG table)
# ==================================================================
# When the graph hits `interrupt()` (email awaiting human approval) we
# persist just the *contract-level* payload needed to resume: the
# pending sub-agent result + the draft + the coordinator March we
# already computed. `resume_agent` reads this back.
class _ResumeStore:
    """Tiny in-memory store of pending HITL snapshots, keyed by thread."""

    def __init__(self) -> None:
        self._snapshots: dict[str, dict[str, Any]] = {}

    def save(self, thread_id: str, snapshot: dict[str, Any]) -> None:
        self._snapshots[thread_id] = snapshot

    def get(self, thread_id: str) -> dict[str, Any] | None:
        return self._snapshots.get(thread_id)

    def drop(self, thread_id: str) -> None:
        self._snapshots.pop(thread_id, None)


_RESUME_STORE = _ResumeStore()


# ==================================================================
# GRAPH NODES -- each one wraps an existing pure function
# ==================================================================

def _normalize_node(
    state: CoordinatorState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Normalize the raw user request into a goal + initial context.

    Pure (delegates to the existing goal normalization). Only writes
    contract-level fields into Coordinator state.
    """
    from app.agent.goal import normalize_goal  # local import: avoid cycle

    normalized = normalize_goal(state["user_request"]) or {}

    # Propagate the Normalizer's contract status instead of masking it.
    # A failed normalization must NOT be disguised as "running"; route
    # the flow to the terminal node with a "failed" status + reason.
    if normalized.get("status") != "success":
        return {
            "goal": "",
            "user_language": normalized.get("user_language", ""),
            "session_id": state.get("session_id") or "",
            "request_id": state.get("request_id"),
            "actor_context": state.get("actor_context"),
            "intent": normalized.get("intent", "") or "",
            "turn_id": state.get("turn_id") or "",
            "context": {},
            "agent_results": {},
            "status": "failed",
            "next_action": {
                "type": "end",
                "reason": normalized.get("reason", "Goal normalization failed."),
            },
            "result": "",
            "result_turn_id": None,
            "plan": [],
            "current_step": 0,
            "active_agents": [],
            "delegations": [],
        }

    goal = normalized.get("goal") or ""
    intent = normalized.get("intent") or ""
    context: dict[str, Any] = {
        "constraints": normalized.get("constraints", []),
        "entities": normalized.get("entities", {}),
        "capability": normalized.get("capability", ""),
    }
    return {
        "goal": goal,
        "intent": intent,
        "user_language": normalized.get("user_language", ""),
        "session_id": state.get("session_id") or "",
        "request_id": state.get("request_id"),
        "actor_context": state.get("actor_context"),
        "turn_id": state.get("turn_id") or "",
        "context": context,
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
        "result_turn_id": None,
        "plan": [],
        "current_step": 0,
        "active_agents": [],
        "delegations": [],
    }


def _coordinator_node(
    state: CoordinatorState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Run the Coordinator decision (pure) and surface its next_action.

    This node is the *whole* Coordinator brain. It reads the
    contract-level agent_results and produces a ``next_action``:
        {"type": "delegate", "delegation": {...}} or {"type": "end"}.

    Routing is delegated to the Coordinator's own logic; HITL (email
    awaiting_human) is routed at the graph boundary by
    ``route_after_subagent``, NOT inside the Coordinator.
    """
    from app.agent.coordinator import coordinator_agent  # pure fn

    decision = coordinator_agent(state) or {}
    return {key: value for key, value in decision.items()}


# ---- SubAgent delegate nodes (pure wrapper -> writes AgentResult) ----

def _delegation_from_state(
    state: CoordinatorState,
) -> Delegation:
    """Extract the Delegation the Coordinator already decided.

    The Coordinator is the single source of the delegation. The
    service layer does NOT derive goal / context / agent itself --
    it forwards exactly the Delegation the Coordinator placed under
    ``state["next_action"]["delegation"]`` onto the correct node.

    Falling back to top-level state fields would silently mask a
    Coordinator contract change (service re-deriving what the
    Coordinator already produced), so there is no fallback here.
    """
    next_action = state.get("next_action") or {}
    delegation = next_action.get("delegation") or {}
    return {
        "agent": str(delegation.get("agent", "")),
        "goal": str(delegation.get("goal", "")),
        "context": delegation.get("context") or {},
    }


def _planning_node(
    state: CoordinatorState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    delegation = _delegation_from_state(state)
    result = planning_agent(delegation)
    return _record_result(AGENT_PLANNING, result)


def _communication_node(
    state: CoordinatorState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    delegation = _delegation_from_state(state)
    result = communication_agent(delegation)
    return _record_result(AGENT_COMMUNICATION, result)


def _email_node(
    state: CoordinatorState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    # EMAIL phase 1: run pure email_agent -> awaiting_human payload.
    # The HITL pause itself happens at the graph boundary (see
    # route_after), NOT inside this node, so the node stays pure and
    # the graph (not business code) owns the pause/resume mechanics.
    delegation = _delegation_from_state(state)
    result = email_agent(delegation)
    return _record_result(AGENT_EMAIL, result)


def _record_result(agent: str, result: dict[str, Any]) -> dict[str, Any]:
    """Store an AgentResult into Coordinator state (contract level only)."""
    return {
        "agent_results": {agent: result},
    }


# ==================================================================
# ROUTING (pure) -- the Coordinator's business decision, NOT graph edges
# ==================================================================

def route_after_coordinator(
    state: CoordinatorState,
) -> Literal[
    AGENT_PLANNING,
    AGENT_COMMUNICATION,
    AGENT_EMAIL,
    "await_human",
    NODE_END,
]:
    """Map the Coordinator's next_action onto the loop.

    Decides which SubAgent runs next (or pause for human / finish).
    This is the ONLY place business-flow control lives.
    """
    next_action = state.get("next_action")

    if not isinstance(next_action, dict):
        return NODE_END

    action_type = next_action.get("type")

    # respond: Coordinator directly replied to conversational
    # chit-chat (no SubAgent); terminate the loop. The reply text
    # is already on state["result"] (set by the Coordinator).
    if action_type == "respond":
        return NODE_END

    if action_type == "delegate":
        delegation = next_action.get("delegation") or {}
        agent = delegation.get("agent")
        if agent == AGENT_PLANNING:
            return AGENT_PLANNING
        if agent == AGENT_COMMUNICATION:
            return AGENT_COMMUNICATION
        if agent == AGENT_EMAIL:
            return AGENT_EMAIL

    return NODE_END


def route_after_subagent(
    state: CoordinatorState,
) -> Literal[NODE_COORDINATOR, "await_human", NODE_END]:
    """After any SubAgent returns, hand control BACK to Coordinator.

    The only exception: email produced awaiting_human_approval -> pause.

    Lightweight plan-aware lookup: if the state carries a ``plan``
    and ``current_step``, use them to identify which agent just
    finished.  Otherwise fall back to the legacy fixed-priority scan.
    """
    plan: list[str] = state.get("plan") or []
    current_step: int = state.get("current_step", 0)

    if plan and current_step < len(plan):
        last_agent_name = plan[current_step]
        last = (state.get("agent_results") or {}).get(last_agent_name)
    elif plan:
        last = (state.get("agent_results") or {}).get(plan[-1])
    else:
        last = _last_result(state)

    if last is not None and last.get("status") == AGENT_STATUS_AWAITING_HUMAN:
        return "await_human"
    # completed / failed both go back to coordinator to decide next
    return NODE_COORDINATOR


def _last_result(state: CoordinatorState) -> dict[str, Any] | None:
    results = state.get("agent_results") or {}
    # Most-recently-recorded (email is written last in the current flow)
    for key in ("email", "communication", "planning"):
        if key in results:
            return results[key]
    return None


# ==================================================================
# HITL PAUSE NODE
# ==================================================================

def _await_human_node(
    state: CoordinatorState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Pause for a human decision via langgraph `interrupt`.

    The interrupt payload is the phase-1 email AgentResult (containing
    draft_id / subject / recipients / content). chat.py reads
    result["__interrupt__"][0].value -> {type, message, draft_id, ...}.
    On resume, Command(resume=<approval bool>) unwraps here.
    """
    email_result = (state.get("agent_results") or {}).get(AGENT_EMAIL) or {}
    inner = email_result.get("result") or {}
    data = inner.get("data") or {}

    # The HITL pause payload comes from the phase-1 structured fields the
    # email_agent emitted (human_request + pending_action), merged with the
    # human-facing draft summary so chat.py / the UI can render it directly.
    human_request = inner.get("human_request") or {}
    pending_action = inner.get("pending_action") or {}

    interrupt_payload = {
        "type": human_request.get("type", "approval_required"),
        "reason": human_request.get(
            "reason", "This action requires human approval."
        ),
        "message": human_request.get("message", "Approve this action?"),
        # Draft summary for display (kept on the interrupt value for
        # backward compatibility with the previous payload shape).
        "draft_id": data.get("draft_id", ""),
        "subject": data.get("subject", ""),
        "recipients": data.get("recipients", []),
        "content": data.get("content", ""),
        # Structured HITL context so the resuming side knows exactly which
        # action is being decided and why.
        "pending_action": pending_action,
    }

    # resume returns the raw human verdict. langgraph may hand back a bool
    # (Command(resume=<approval>)) or a structured decision dict.
    raw_decision = interrupt(interrupt_payload)

    result = resume_email_agent(
        draft={
            "draft_id": data.get("draft_id", ""),
            "recipients": data.get("recipients", []),
            "subject": data.get("subject", ""),
            "content": data.get("content", ""),
        },
        decision=raw_decision,
    )

    return _record_result(AGENT_EMAIL, result)


# ==================================================================
# TERMINAL NODE
# ==================================================================

def _email_outcome_fields(state: CoordinatorState) -> dict[str, Any]:
    """Extract the structured email outcome from agent_results.

    Returns ``{}`` when no email agent result is present or the email
    result does not carry a status — callers must not fabricate a
    status for non-email plans.
    """
    email_r = (state.get("agent_results") or {}).get(AGENT_EMAIL) or {}
    email_result_obj = email_r.get("result") or {}
    email_data = email_result_obj.get("data") or {}
    out: dict[str, Any] = {}
    if email_data.get("status"):
        out["email_status"] = email_data["status"]
    if email_data.get("reason"):
        out["email_reason"] = email_data["reason"]
    return out


def _end_node(
    state: CoordinatorState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Produce the final {"result": "..."} string for chat.py.

    If the Coordinator already set state["result"] (e.g. respond
    action), use it directly. Otherwise fall back to formatting
    from agent_results.

    Failure path (status="failed" / "cancelled") must NOT report the
    task as "任务已完成。" — that would mislabel a failed request in
    the UI transcript even when the API also carries the failure
    reason.  We write the canonical "任务未完成" phrase instead so the
    displayed response stays consistent with status.
    """
    email_fields = _email_outcome_fields(state)
    existing = state.get("result")
    turn_id = state.get("turn_id")
    result_turn_id = state.get("result_turn_id")
    if existing and turn_id and turn_id == result_turn_id:
        return {
            "result": existing,
            "result_turn_id": turn_id,
            **email_fields,
        }

    # Respond path (conversation / small talk): when the Coordinator
    # decided to answer the user directly without delegating to any
    # SubAgent, state["result"] arrives empty and _format_final_result
    # would return an obstruction ("任务已完成。" for an empty result set),
    # which would read as a false success to a chit-chat request.  We
    # therefore synthesize a short sample welcome line based on the
    # user's language before falling into the failed/formatting branches.
    next_action = state.get("next_action") or {}
    if (
        isinstance(next_action, dict)
        and next_action.get("type") == "respond"
    ):
        lang = str(state.get("user_language") or "").lower()
        if lang.startswith("zh"):
            text = "你好！我是你的企业 AI 工作助手，可以帮你处理项目、任务和邮件审批。请告诉我具体需求。"
        elif lang.startswith("en"):
            text = (
                "Hi! I'm your enterprise AI work assistant. I can help"
                " with projects, tasks, and email approval. What do"
                " you need?"
            )
        else:
            text = "你好！我是你的企业 AI 工作助手。请告诉我具体需求。"
        return {
            "result": text,
            "result_turn_id": state.get("turn_id") or "",
            **email_fields,
        }

    status = state.get("status")
    if status in ("failed", "cancelled"):
        next_action = state.get("next_action") or {}
        reason = (
            next_action.get("reason")
            if isinstance(next_action, dict)
            else None
        )
        text: str
        if isinstance(reason, str) and reason.strip():
            text = f"任务未完成：{reason.strip()}"
        else:
            text = "任务未完成，请稍后重试。"
        return {
            "result": text,
            "result_turn_id": state.get("turn_id") or "",
            **email_fields,
        }

    results = state.get("agent_results") or {}
    final_text = _format_final_result(results)
    return {
        "result": final_text,
        "result_turn_id": state.get("turn_id") or "",
        **email_fields,
    }


def _format_final_result(results: dict[str, Any]) -> str:
    for key in ("email", "communication", "planning"):
        r = results.get(key)
        if not r:
            continue
        inner = r.get("result") or {}
        reason = inner.get("reason")
        status = r.get("status", "")
        # Email-specific: only declare "sent" on the STRUCTURED data
        # field (not on the Agent-level status).  This is the positive
        # marker that chat._map_email_outcome will recognise and
        # transition hitl_approvals → sent.
        if key == "email":
            data = inner.get("data") or {}
            if isinstance(data, dict) and data.get("status") == "sent":
                return "邮件发送已完成。"
        if reason:
            return f"[{status}] {reason}"
    return "任务已完成。"


# ==================================================================
# GRAPH ASSEMBLY (fixed Coordinator loop topology)
# ==================================================================

def _build_graph(checkpointer):
    builder = StateGraph(CoordinatorState)

    builder.add_node(NODE_NORMALIZE, _normalize_node)
    builder.add_node(NODE_COORDINATOR, _coordinator_node)
    builder.add_node(AGENT_PLANNING, _planning_node)
    builder.add_node(AGENT_COMMUNICATION, _communication_node)
    builder.add_node(AGENT_EMAIL, _email_node)
    builder.add_node("await_human", _await_human_node)
    builder.add_node(NODE_END, _end_node)

    builder.add_edge(START, NODE_NORMALIZE)
    builder.add_edge(NODE_NORMALIZE, NODE_COORDINATOR)

    # Coordinator's fixed out-edge: pure routing decides the branch
    builder.add_conditional_edges(
        NODE_COORDINATOR,
        route_after_coordinator,
        {
            AGENT_PLANNING: AGENT_PLANNING,
            AGENT_COMMUNICATION: AGENT_COMMUNICATION,
            AGENT_EMAIL: AGENT_EMAIL,
            "await_human": "await_human",
            NODE_END: NODE_END,
        },
    )

    # Every SubAgent -> route back (decision: coordinator vs pause)
    for name in (AGENT_PLANNING, AGENT_COMMUNICATION, AGENT_EMAIL):
        builder.add_conditional_edges(
            name,
            route_after_subagent,
            {
                NODE_COORDINATOR: NODE_COORDINATOR,
                "await_human": "await_human",
                NODE_END: NODE_END,
            },
        )

    # After human resumes email, go back to coordinator to finish
    builder.add_conditional_edges(
        "await_human",
        lambda s: NODE_COORDINATOR,
        {NODE_COORDINATOR: NODE_COORDINATOR},
    )

    builder.add_edge(NODE_END, END)

    return builder.compile(checkpointer=checkpointer)


# ==================================================================
# GRAPH INSTANCE (lazy — initialized by main.py lifespan via rebuild_graph)
# ==================================================================

_graph = None


def rebuild_graph(checkpointer) -> None:
    """Initialize (or re-initialize) the module-level graph with a
    persistent checkpointer. Called once by the FastAPI lifespan
    at startup (or in tests before invoking the graph)."""
    global _graph
    _graph = _build_graph(checkpointer)


def _get_graph():
    """Return the compiled graph, or raise if not yet initialized."""
    if _graph is None:
        raise RuntimeError(
            "Graph not initialized. Call rebuild_graph(checkpointer) first."
        )
    return _graph


# ==================================================================
# PUBLIC API (signatures unchanged vs. the langgraph version)
# ==================================================================

def run_agent(
    user_request: str,
    thread_id: str = "default",
    *,
    request_id: str | None = None,
    actor_context: dict[str, Any] | None = None,
) -> dict:
    """Run the multi-agent flow for a fresh user request.

    Returns a CoordinatorState dict. When the flow pauses for human
    approval, langgraph puts an ``__interrupt__`` list into the dict;
    chat.py consumes it. Otherwise the flow returns ``{"result": ...}``.
    """
    config = {"configurable": {"thread_id": thread_id}}
    turn_id = uuid.uuid4().hex
    initial_state: CoordinatorState = {
        "thread_id": thread_id,
        "session_id": thread_id,
        "user_request": user_request,
        "request_id": request_id,
        "actor_context": actor_context,
        "goal": "",
        "context": {},
        "agent_results": {},
        "status": "running",
        "next_action": None,
        "result": "",
        "turn_id": turn_id,
        "result_turn_id": None,
    }

    output = _get_graph().invoke(initial_state, config)

    return _normalize_graph_output(output)


def resume_agent(approval: bool, thread_id: str = "default") -> dict:
    """Resume a paused flow with a human approval decision."""
    config = {"configurable": {"thread_id": thread_id}}
    output = _get_graph().invoke(Command(resume=approval), config)
    return _normalize_graph_output(output)


def _normalize_graph_output(output: Any) -> dict:
    """The compiled graph already returns a state dict (with optional
    __interrupt__). Ensure it's a plain dict for chat.py."""
    if isinstance(output, dict):
        return output
    # Some langgraph versions wrap in a namespace -- coerce defensively.
    if hasattr(output, "value"):
        return output.value
    return {"result": str(output)}
