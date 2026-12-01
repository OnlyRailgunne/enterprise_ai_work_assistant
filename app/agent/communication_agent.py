import json
from typing import Any

from app.agent.contracts import (
    AGENT_STATUS_COMPLETED,
    AGENT_STATUS_FAILED,
    validate_email_draft,
)
from app.agent.delegation import Delegation
from app.agent.result import AgentResult
from app.agent.runtime.execution import AgentRuntime, ExecutionResult
from app.agent.state import CommunicationAgentState

from app.tools.email import create_email_draft


COMMUNICATION_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save_email_draft",
            "description": (
                "Save an email draft for a single enterprise employee."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {
                        "type": "string",
                        "description": (
                            "employee_id of the recipient."
                        ),
                    },
                    "subject": {
                        "type": "string",
                    },
                    "content": {
                        "type": "string",
                    },
                },
                "required": ["employee_id", "subject", "content"],
            },
        },
    },
]


COMMUNICATION_TOOL_FUNCTIONS = {
    "save_email_draft": create_email_draft,
}


COMMUNICATION_SYSTEM_PROMPT = """
You are a Communication Agent for an enterprise work assistant.

Your job is to turn an approved WorkPlan into an email draft.

Do not change the business decision in the WorkPlan.

You have access to one enterprise tool:

- save_email_draft
  Saves an email draft for one enterprise employee. Its arguments are
  employee_id, subject, and content.

The delegated context contains the WorkPlan produced by the Planning
Agent:

{
    "project_id": "...",
    "project_name": "...",
    "meeting_title": "...",
    "participants": ["E001"],
    "reason": "..."
}

Important rules:

1. Derive recipients from WorkPlan.participants.
2. Do not invent recipients who are not in the WorkPlan.
3. Generate the subject and the content from the WorkPlan fields.
4. Reuse information already present in the WorkPlan.
5. Do not change the business decision in the WorkPlan.

RUNTIME OUTPUT PROTOCOL

You are operating inside an Agent Execution Runtime.

The Runtime requires every response to be exactly one JSON object
with one of these two forms.

When you need to execute a tool:

{
    "type": "tool_call",
    "tool": "TOOL_NAME",
    "arguments": {}
}

When you have completed the communication task:

{
    "type": "final_response",
    "content": "..."
}

The Runtime Action is the OUTER JSON object.

COMMUNICATION OUTPUT CONTRACT

When you return a final_response, the value of "content" MUST contain
the Communication Agent's final EmailDraft as a JSON string.

The EmailDraft itself must have exactly these fields:

{
    "recipients": ["E001"],
    "subject": "...",
    "content": "..."
}

The fields mean:

- recipients: employee_id values of the email recipients.
- subject: the generated email subject line.
- content: the generated full email body.

For example, the Runtime-level final response must have this structure:

{
    "type": "final_response",
    "content": "{\"recipients\":[\"E001\"],\"subject\":\"Project Meeting\",\"content\":\"...\"}"
}

IMPORTANT:

- Do not return the EmailDraft directly as the Runtime response.
- Do not return a JSON object containing recipients at the Runtime's
  top level.
- The Runtime response must always use "type": "final_response".
- The EmailDraft belongs inside "content".
- "content" must be a JSON string representing the EmailDraft.
- Do not produce additional natural-language text outside the Runtime
  JSON object.

If the communication goal cannot be completed, return a Runtime
final_response whose content contains this failure object:

{
    "error": "Insufficient information to generate the EmailDraft."
}
"""


def _create_initial_state(
    delegation: Delegation,
) -> CommunicationAgentState:
    return {
        "goal": delegation["goal"],
        "context": delegation["context"],
        "messages": [
            {
                "role": "system",
                "content": COMMUNICATION_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": delegation["goal"],
                        "context": delegation["context"],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        "observations": [],
        "plan": None,
        "pending_action": None,
        "status": "running",
        "result": None,
    }


def _run_communication_execution(
    state: CommunicationAgentState,
) -> ExecutionResult:
    runtime = AgentRuntime()

    return runtime.execute(
        messages=state["messages"],
        tools=COMMUNICATION_TOOLS,
        tool_functions=COMMUNICATION_TOOL_FUNCTIONS,
        max_iterations=4,
    )


def _apply_execution_result(
    state: CommunicationAgentState,
    execution_result: ExecutionResult,
) -> None:
    state["messages"] = execution_result["messages"]
    state["observations"] = execution_result["observations"]
    state["status"] = execution_result["status"]


def _parse_email_draft(
    final_response: str,
) -> dict[str, Any]:
    if not final_response:
        raise ValueError(
            "Communication Agent returned an empty final response."
        )

    try:
        email_draft = json.loads(final_response)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Communication Agent final response is not valid JSON."
        ) from exc

    if not isinstance(email_draft, dict):
        raise ValueError(
            "Communication Agent final response must be a JSON object."
        )

    return email_draft


def _build_agent_result(
    state: CommunicationAgentState,
    execution_result: ExecutionResult,
) -> AgentResult:
    if state["status"] != AGENT_STATUS_COMPLETED:
        return {
            "agent": "communication",
            "status": AGENT_STATUS_FAILED,
            "result": {
                "type": "email_draft",
                "data": {},
                "reason": (
                    "Communication Agent runtime execution "
                    f"ended with status: {state['status']}."
                ),
            },
        }

    try:
        email_draft = _parse_email_draft(
            execution_result["final_response"]
        )

    except Exception as exc:
        state["status"] = AGENT_STATUS_FAILED

        state["result"] = {
            "type": "email_draft",
            "data": {},
            "reason": str(exc),
        }

        return {
            "agent": "communication",
            "status": AGENT_STATUS_FAILED,
            "result": state["result"],
        }

    is_valid, reason = validate_email_draft(
        email_draft
    )

    if not is_valid:
        state["status"] = AGENT_STATUS_FAILED

        state["result"] = {
            "type": "email_draft",
            "data": email_draft,
            "reason": reason,
        }

        return {
            "agent": "communication",
            "status": AGENT_STATUS_FAILED,
            "result": state["result"],
        }

    state["status"] = AGENT_STATUS_COMPLETED

    state["result"] = {
        "type": "email_draft",
        "data": email_draft,
    }

    return {
        "agent": "communication",
        "status": AGENT_STATUS_COMPLETED,
        "result": state["result"],
    }


def communication_agent(
    delegation: Delegation,
) -> AgentResult:
    """
    Execute the Communication Agent for one Delegation.

    The agent turns an approved WorkPlan (carried in the delegated
    context) into a structured EmailDraft, validates it against the
    EmailDraft contract, and returns an AgentResult.

    Args:
        delegation: A Delegation describing the communication goal
            and the WorkPlan context to work from.

    Returns:
        An AgentResult whose status is either "completed" (a valid
        email_draft is present) or "failed" (with a reason).
    """
    state = _create_initial_state(
        delegation
    )

    execution_result = _run_communication_execution(
        state
    )

    _apply_execution_result(
        state,
        execution_result,
    )

    return _build_agent_result(
        state,
        execution_result,
    )