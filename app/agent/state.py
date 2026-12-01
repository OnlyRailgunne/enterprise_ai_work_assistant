from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def _merge_agent_results(
    existing: dict[str, dict[str, Any]] | None,
    new: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Reducer: merge new SubAgent results into the existing results map.

    LangGraph applies this reducer every time a node returns a value for
    ``agent_results``.  Without a reducer the whole dict would be
    **replaced**, silently losing the previous SubAgents' results — which
    would break the Coordinator's plan-advancement loop.

    An empty update is treated as an explicit per-turn reset.  This keeps
    same-turn multi-agent results merged while preventing previous-turn
    agent results from leaking into a fresh request on the same thread.
    """
    if not new:
        return {}
    if not existing:
        return dict(new)
    merged = dict(existing)
    merged.update(new)
    return merged


class CoordinatorState(TypedDict, total=False):
    """
    Global state owned by the Coordinator.

    The Coordinator owns the overall task execution state.

    It does not contain the internal execution state
    of individual SubAgents.
    """

    user_request: str
    user_language: str
    session_id: str
    request_id: str | None
    actor_context: dict[str, Any] | None
    # Classified user intent produced by the Goal Normalizer.  One of
    # "conversation" / "knowledge" / "task" / "unrecognized" (see
    # app.agent.goal.VALID_INTENTS).  The Coordinator owns the
    # dispatch decision based on this field.  Empty string "" means
    # "not yet classified" (e.g. when the normalizer itself failed
    # before returning a value, in which case the flow terminates in
    # the early-return branch of _normalize_node).
    intent: str
    goal: str

    context: dict[str, Any]

    active_agents: list[str]
    delegations: list[dict[str, Any]]
    agent_results: Annotated[
        dict[str, dict[str, Any]],
        _merge_agent_results,
    ]

    # ------------------------------------------------------------------
    # Plan (C form: Coordinator advances one step per loop)
    # ------------------------------------------------------------------
    # The ordered list of agent names the Coordinator wants to execute
    # for this task.  For a simple task this is a single-element list;
    # for a multi-step task (e.g. 写+发) it is:
    #     ["planning", "communication", "email"]
    plan: list[str]
    # Index (0-based) into ``plan`` for the agent that is / was last
    # delegated.  The Coordinator increments this after each SubAgent
    # result comes back.
    current_step: int

    next_action: dict[str, Any] | None

    status: str
    result: Any
    turn_id: str
    result_turn_id: str | None

    messages: Annotated[
        list[AnyMessage],
        add_messages,
    ]


class SubAgentState(TypedDict, total=False):
    """
    Base local state for a SubAgent.

    This state belongs exclusively to one SubAgent execution.

    It must not be shared with the Coordinator.
    """

    goal: str
    context: dict[str, Any]

    # LLM conversation context owned by this SubAgent.
    messages: Annotated[
        list[AnyMessage],
        add_messages,
    ]

    # Structured observations collected during execution.
    observations: list[dict[str, Any]]

    # Current local execution plan.
    plan: Any

    # Action currently waiting to be executed.
    pending_action: dict[str, Any] | None

    status: str
    result: Any


class PlanningAgentState(SubAgentState, total=False):
    """
    Local state owned by the Planning Agent.

    The Planning Agent may maintain its own:
    - goal
    - delegated context
    - LLM conversation
    - observations
    - planning state
    - pending action
    - execution status
    - final result

    None of these fields are Coordinator state.
    """

    pass


class CommunicationAgentState(SubAgentState, total=False):
    """
    Local state owned by the Communication Agent.
    """

    pass


class EmailAgentState(SubAgentState, total=False):
    """
    Local state owned by the Email Agent.
    """

    pass