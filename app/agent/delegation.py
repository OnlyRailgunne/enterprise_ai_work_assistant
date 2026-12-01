from typing import Any, TypedDict


class Delegation(TypedDict):
    """
    Contract used by the Coordinator to delegate work to a SubAgent.

    A Delegation describes WHAT the SubAgent should do and
    the context it is allowed to use.

    It does not contain the SubAgent's internal execution state.
    """

    agent: str
    goal: str
    context: dict[str, Any]