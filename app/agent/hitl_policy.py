"""
HITL Policy — pure, stateless risk classification.

The policy answers one question: "Does this specific action require
human approval before it can be executed?"

Design constraints (agreed):
- Explicit risk table keyed by TOOL NAME (not action type).
- Any tool name not in the table is treated as auto (no human needed).
- The policy does NOT decide what the LLM does next. It only signals
  whether a human gate must be crossed. The LLM/SubAgent owns the
  next-step decision after the human verdict is fed back as an
  observation.
- No LangGraph / interrupt dependencies here. This module is a pure
  lookup + boolean gate.
"""

from __future__ import annotations

# V1: only send_email requires human approval.
# Future extensions:
#   "delete_task": "high_impact",
#   "change_permission": "high_impact",
HITL_RISK_POLICY = {
    "send_email": "high_impact",
}

# Risk levels are plain strings: "auto" (not flagged) or "high_impact".
NOT_FLAGGED: str = "auto"


def classify_risk(tool_name: str) -> str:
    """
    Return the risk level for this action/tool.

    A pure lookup. Unknown tool names default to "auto".
    """
    return HITL_RISK_POLICY.get(tool_name, NOT_FLAGGED)


def requires_human(tool_name: str) -> bool:
    """
    v1 gate: only high_impact actions need a human approval.
    """
    return classify_risk(tool_name) == "high_impact"
