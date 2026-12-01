import json
import re
from typing import Any

from app.agent.contracts import validate_work_plan
from app.agent.delegation import Delegation
from app.agent.result import AgentResult
from app.agent.runtime.execution import AgentRuntime, ExecutionResult
from app.agent.state import PlanningAgentState

from app.tools.employee import search_employee, search_employee_by_name
from app.tools.project import list_projects
from app.tools.task import list_tasks


def _tool_error_payload(
    result: Any,
    fallback_message: str,
) -> dict[str, Any] | None:
    if isinstance(result, dict) and "error" in result:
        return dict(result)

    return None


_PROJECT_ID_RE = re.compile(r"\b(P\d{3})\b", re.IGNORECASE)
_SHORT_CLOSE_PROJECT_GOAL_RE = re.compile(
    r"^(close|closes|shut|end|close out).{0,64}\b(P\d{3})\b\.?$",
    re.IGNORECASE,
)
_CLOSE_PROJECT_GOAL_RE = re.compile(
    r"(close|closes|shut|end|close out).{0,48}"
    r"(task|project|\bP\d{3}\b)|关闭.{0,24}(任务|项目|task)",
    re.IGNORECASE,
)


def _extract_project_id_from_goal(goal: str) -> str | None:
    match = _PROJECT_ID_RE.search(goal)
    if not match:
        return None

    return match.group(1).upper()


def _extract_project_observation(
    observations: list[dict[str, Any]],
) -> dict[str, Any] | None:
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        if observation.get("type") != "tool_result":
            continue
        if observation.get("tool") != "list_projects":
            continue

        data = observation.get("data")
        if isinstance(data, list):
            return data

    return None


def _arguments_project_id(arguments: Any) -> str | None:
    if isinstance(arguments, dict):
        project_id = arguments.get("project_id")
        if isinstance(project_id, str):
            return project_id.upper()
    return None


def _extract_task_observation(
    observations: list[dict[str, Any]],
    project_id: str,
) -> list[dict[str, Any]] | None:
    normalized_project_id = project_id.upper()

    for observation in observations:
        if not isinstance(observation, dict):
            continue
        if observation.get("type") != "tool_result":
            continue
        if observation.get("tool") != "list_tasks":
            continue

        data = observation.get("data")
        if not isinstance(data, list):
            continue

        if _tool_error_payload(data, "") is not None:
            continue

        argument_project_id = _arguments_project_id(
            observation.get("arguments")
        )
        if argument_project_id == normalized_project_id:
            return data

    return None


def _employee_resolve_failure_override(
    state: PlanningAgentState,
    execution_result: ExecutionResult,
) -> AgentResult | None:
    observations = [
        observation
        for observation in execution_result.get("observations", [])
        if isinstance(observation, dict)
    ]

    for observation in observations:
        if not isinstance(observation, dict):
            continue
        if observation.get("type") != "tool_result" or observation.get("tool") != "search_employee_by_name":
            continue

        data = observation.get("data")
        if not isinstance(data, dict):
            continue

        error_payload = _tool_error_payload(data, "")

        if error_payload is None:
            continue

        error_text = str(error_payload.get("error", "")).strip()

        if "not found" in error_text.lower() or "ambiguous" in error_text.lower():
            return {
                "agent": "planning",
                "status": "completed",
                "result": {
                    "type": "work_plan",
                    "data": {
                        "error": error_text,
                    },
                },
            }

    return None


def _project_close_failure_override(
    state: PlanningAgentState,
    execution_result: ExecutionResult,
) -> AgentResult | None:
    goal = str(state.get("goal", ""))

    if not _CLOSE_PROJECT_GOAL_RE.search(goal):
        return None

    project_id = _extract_project_id_from_goal(goal)
    if not project_id:
        return None

    observations = [
        observation
        for observation in execution_result.get("observations", [])
        if isinstance(observation, dict)
    ]

    projects_data = _extract_project_observation(observations)
    if projects_data is not None:
        project_exists = any(
            isinstance(project, dict) and project.get("project_id") == project_id
            for project in projects_data
        )
        if not project_exists:
            return {
                "agent": "planning",
                "status": "completed",
                "result": {
                    "type": "work_plan",
                    "data": {
                        "error": f"Project '{project_id}' not found.",
                    },
                },
            }

    tasks_data = _extract_task_observation(observations, project_id)
    if tasks_data is None:
        return None

    if not tasks_data:
        return {
            "agent": "planning",
            "status": "completed",
            "result": {
                "type": "work_plan",
                "data": {
                    "error": "No tasks to close.",
                },
            },
        }

    return None


def _project_id_validator_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "project_id": {"type": "string"},
        },
        "required": ["project_id"],
    }


PLANNING_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_projects",
            "description": "List enterprise projects.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "List enterprise tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {
                        "type": "string",
                    },
                    "project_id": {
                        "type": "string",
                    },
                    "status": {
                        "type": "string",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_employee",
            "description": "Search an enterprise employee.",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {
                        "type": "string",
                    }
                },
                "required": ["employee_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_employee_by_name",
            "description": "Search and verify an enterprise employee by name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                    }
                },
                "required": ["name"],
            },
        },
    },
]


PLANNING_TOOL_FUNCTIONS = {
    "list_projects": list_projects,
    "list_tasks": list_tasks,
    "search_employee": search_employee,
    "search_employee_by_name": search_employee_by_name,
}


PLANNING_SYSTEM_PROMPT = """
You are a Planning Agent for an enterprise work assistant.

Your responsibility is to complete the assigned planning goal.

You have access to enterprise tools:

- list_projects
- list_tasks
- search_employee
- search_employee_by_name

Use these tools whenever enterprise information is required to
complete the planning goal.

Do not invent enterprise-specific information.

Close-project-task rule:
If the goal is to close tasks for a specific project, do not invent a
meeting WorkPlan. First call list_projects.
Then:
- If the referenced project id is absent from list_projects, return a
  WorkPlan failure object:
  {"error": "Project '<PROJECT_ID>' not found."}
- If the project exists, call list_tasks with that project_id.
- If no tasks are available to close, return:
  {"error": "No tasks to close."}

Important rules:

1. Understand the assigned goal before deciding what information is needed.
2. Use tools when required enterprise information is not already available.
3. Reuse information already present in the goal, delegated context,
   and previous tool observations.
4. Tool results are the factual source for enterprise information.
5. Do not treat tool errors as valid enterprise information.
6. Do not request the same information repeatedly.
7. Continue the execution loop until you can produce a valid WorkPlan.
8. Do not stop with a natural-language explanation when the WorkPlan
   can be completed.
9. If required enterprise information cannot be obtained, do not invent it.
10. If the goal references a person by name only, you must call
    search_employee_by_name to verify the employee before using that
    person as a WorkPlan participant.
11. If search_employee_by_name returns an error, ambiguous candidates,
    or any result other than a verified employee_id, do not write that
    person into WorkPlan participants. Return a final_response whose
    content is a WorkPlan failure object whose error clearly asks the
    user to confirm the exact employee name or choose the correct
    candidate employee.

12. If the goal is a meeting request without an explicit project id,
    call list_projects and use a matching or best available enterprise
    project from the observed results. Do not invent a project id.
13. When several names appear in the goal, call search_employee_by_name
    once for each distinct name before the final response.

EXAMPLE for named participants:

If the goal is:
Schedule a project progress meeting with Alice. Bob will host it.
Notify Carol.

Return runtime actions in this order:

{"type":"tool_call","tool":"search_employee_by_name","arguments":{"name":"Alice"}}
{"type":"tool_call","tool":"search_employee_by_name","arguments":{"name":"Bob"}}
{"type":"tool_call","tool":"search_employee_by_name","arguments":{"name":"Carol"}}
{"type":"tool_call","tool":"list_projects","arguments":{}}

After those observations succeed, finish with a final_response whose
content is a JSON string WorkPlan using the returned employee_id values,
for example participants ["E001","E002","E003"]. Never use names such
as "Alice" inside participants.

You are operating inside an Agent Execution Runtime.

The Runtime requires every response to be exactly one JSON object
with one of these two forms.

When you need to execute a tool:

{
    "type": "tool_call",
    "tool": "TOOL_NAME",
    "arguments": {}
}

When you have completed the planning task:

{
    "type": "final_response",
    "content": "..."
}

The Runtime Action is the OUTER JSON object.

PLANNING OUTPUT CONTRACT

When you return a final_response, the value of "content" MUST contain
the Planning Agent's final WorkPlan as a JSON string.

The WorkPlan itself must have exactly these fields:

{
    "project_id": "...",
    "project_name": "...",
    "meeting_title": "...",
    "participants": ["E001"],
    "reason": "..."
}

The fields mean:

- project_id: enterprise project identifier.
- project_name: enterprise project name.
- meeting_title: generated title for the planned meeting.
- participants: employee_id values of the planned participants.
- reason: reason for the meeting.

For example, the Runtime-level final response must have this structure:

{
    "type": "final_response",
    "content": "{\"project_id\":\"P001\",\"project_name\":\"Alpha Project\",\"meeting_title\":\"Project Meeting\",\"participants\":[\"E001\"],\"reason\":\"Project discussion\"}"
}

IMPORTANT:

- Do not return the WorkPlan directly as the Runtime response.
- Do not return a JSON object containing project_id at the Runtime's
  top level.
- The Runtime response must always use "type": "final_response".
- The WorkPlan belongs inside "content".
- "content" must be a JSON string representing the WorkPlan.
- Do not produce additional natural-language text outside the Runtime
  JSON object.

If the planning goal cannot be completed, return a Runtime final_response
whose content contains a WorkPlan failure object with exactly one field:

{
    "error": "..."
}

If the referenced project does not exist, use this pattern:

{
    "error": "Project '<PROJECT_ID>' not found."
}

Replace `<PROJECT_ID>` with the observed project id from the goal.

If the referenced project exists but has no tasks to close, return:

{
    "error": "No tasks to close."
}
"""


def _create_initial_state(
    delegation: Delegation,
) -> PlanningAgentState:
    return {
        "goal": delegation["goal"],
        "context": delegation["context"],
        "messages": [
            {
                "role": "system",
                "content": PLANNING_SYSTEM_PROMPT,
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


_FAILURE_RUNTIME_STATUSES = {"failed", "max_iterations"}


def _run_planning_execution(
    state: PlanningAgentState,
    provider=None,
) -> ExecutionResult:
    runtime = AgentRuntime(provider=provider)

    project_id_match = _PROJECT_ID_RE.search(str(state.get("goal", "")))
    project_id = project_id_match.group(1).upper() if project_id_match else None
    empty_content_limit = 3
    if project_id and _CLOSE_PROJECT_GOAL_RE.search(str(state.get("goal", ""))):
        empty_content_limit = 8

    return runtime.execute(
        messages=state["messages"],
        tools=PLANNING_TOOLS,
        tool_functions=PLANNING_TOOL_FUNCTIONS,
        max_iterations=8,
        empty_content_limit=empty_content_limit,
    )


def _apply_execution_result(
    state: PlanningAgentState,
    execution_result: ExecutionResult,
) -> None:
    state["messages"] = execution_result["messages"]
    state["observations"] = execution_result["observations"]
    state["status"] = execution_result["status"]


def _parse_work_plan(
    final_response: str,
    execution_status: str,
) -> dict[str, Any]:
    if not final_response:
        if execution_status in _FAILURE_RUNTIME_STATUSES:
            return {
                "error": (
                    "Planning Agent runtime execution "
                    f"ended with status: {execution_status}."
                )
            }
        raise ValueError(
            "Planning Agent returned an empty final response."
        )

    try:
        work_plan = json.loads(final_response)
    except json.JSONDecodeError:
        if execution_status in _FAILURE_RUNTIME_STATUSES:
            return {
                "error": final_response,
            }
        raise ValueError(
            "Planning Agent final response is not valid JSON."
        )

    if not isinstance(work_plan, dict):
        if execution_status in _FAILURE_RUNTIME_STATUSES:
            return {
                "error": final_response,
            }
        raise ValueError(
            "Planning Agent final response must be a JSON object."
        )

    return work_plan


def _employee_resolve_failure_override(
    state: PlanningAgentState,
    execution_result: ExecutionResult,
) -> AgentResult | None:
    observations = [
        observation
        for observation in execution_result.get("observations", [])
        if isinstance(observation, dict)
    ]

    for observation in observations:
        if not isinstance(observation, dict):
            continue
        if observation.get("type") != "tool_result" or observation.get("tool") != "search_employee_by_name":
            continue

        data = observation.get("data")
        if not isinstance(data, dict):
            continue

        error_payload = _tool_error_payload(data, "")

        if error_payload is None:
            continue

        error_text = str(error_payload.get("error", "")).strip()

        if "not found" in error_text.lower():
            return {
                "agent": "planning",
                "status": "completed",
                "result": {
                    "type": "work_plan",
                    "data": {
                        "error": error_text,
                    },
                },
            }

        if "ambiguous" in error_text.lower():
            return {
                "agent": "planning",
                "status": "completed",
                "result": {
                    "type": "work_plan",
                    "data": {
                        "error": error_text,
                    },
                },
            }

    return None


def _build_agent_result(
    state: PlanningAgentState,
    execution_result: ExecutionResult,
) -> AgentResult:
    close_project_override = _project_close_failure_override(
        state,
        execution_result,
    )

    if close_project_override is not None:
        state["status"] = "completed"
        state["result"] = close_project_override["result"]

        return close_project_override

    employee_resolve_override = _employee_resolve_failure_override(
        state,
        execution_result,
    )

    if employee_resolve_override is not None:
        state["status"] = "completed"
        state["result"] = employee_resolve_override["result"]

        return employee_resolve_override

    if state["status"] != "completed":
        return {
            "agent": "planning",
            "status": "failed",
            "result": {
                "type": "work_plan",
                "data": {},
                "reason": (
                    "Planning Agent runtime execution "
                    f"ended with status: {state['status']}."
                ),
            },
        }

    try:
        work_plan = _parse_work_plan(
            execution_result["final_response"],
            execution_result["status"],
        )

    except Exception as exc:
        state["status"] = "failed"

        state["result"] = {
            "type": "work_plan",
            "data": {},
            "reason": str(exc),
        }

        return {
            "agent": "planning",
            "status": "failed",
            "result": state["result"],
        }

    is_valid, reason = validate_work_plan(
        work_plan
    )

    if not is_valid:
        state["status"] = "failed"

        state["result"] = {
            "type": "work_plan",
            "data": work_plan,
            "reason": reason,
        }

        return {
            "agent": "planning",
            "status": "failed",
            "result": state["result"],
        }

    state["status"] = "completed"

    state["result"] = {
        "type": "work_plan",
        "data": work_plan,
    }

    return {
        "agent": "planning",
        "status": "completed",
        "result": state["result"],
    }


def planning_agent(
    delegation: Delegation,
    provider=None,
) -> AgentResult:
    print("========== Planning Agent ==========")
    print("Planning Agent received Delegation:")
    print(
        json.dumps(
            delegation,
            ensure_ascii=False,
            indent=4,
        )
    )

    state = _create_initial_state(
        delegation
    )

    execution_result = _run_planning_execution(
        state,
        provider=provider,
    )

    _apply_execution_result(
        state,
        execution_result,
    )

    return _build_agent_result(
        state,
        execution_result,
    )