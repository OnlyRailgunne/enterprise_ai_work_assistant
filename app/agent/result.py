from typing import Any, TypedDict


class AgentResult(TypedDict):
    """
    Contract used by a SubAgent to return its execution result
    to the Coordinator.

    AgentResult describes the outcome of an Agent execution.

    It does not expose the SubAgent's internal state.
    """

    agent: str
    status: str
    result: Any