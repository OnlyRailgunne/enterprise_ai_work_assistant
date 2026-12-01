import logging
from langgraph.graph import END
from uuid import UUID

from app.agent.delegation import Delegation
from app.agent.contracts import (
    validate_task_info,
    validate_task_list,
    validate_task_operation_result,
)
from app.agent.goal import normalize_goal
from app.agent.profiles import AGENT_PROFILES
from app.agent.routing import select_agent
from app.tools.project import get_project
from app.tools.task import (
    TaskOperationError,
    cancel_task,
    complete_task,
    create_task,
    get_task,
    get_task_with_version,
    list_tasks,
    restore_task,
    update_task,
)
from app.tools.knowledge import search_enterprise_knowledge
from typing import Any

from app.agent.state import CoordinatorState

logger = logging.getLogger(__name__)


def _with_result_token(state: CoordinatorState, result: Any) -> dict[str, Any]:
    """Attach the token identifying which turn produced ``result``.

    All coordinator-produced ``result`` values are tagged with the
    current ``turn_id`` so that ``_end_node`` can later refuse to
    return results carryover from a previous run on the same thread.
    """
    turn_id = state.get("turn_id") or ""
    return {"result": result, "result_turn_id": turn_id}


def _format_enterprise_knowledge_result(
    query: str,
) -> str:
    """Search enterprise knowledge and format a safe user-facing answer."""
    try:
        knowledge = search_enterprise_knowledge(query)
    except Exception as exc:
        return (
            "企业知识检索失败，暂时无法回答该问题"
            f"（{type(exc).__name__}）。"
        )

    if not isinstance(knowledge, dict):
        return "企业知识检索返回了无法识别的格式，暂时无法回答该问题。"

    if knowledge.get("found") is not True:
        return "未检索到与该问题匹配的企业知识。"

    results = knowledge.get("results")
    if not isinstance(results, list) or not results:
        return "未检索到可用的企业知识内容。"

    chunks: list[str] = []
    for item in results[:3]:
        if not isinstance(item, dict):
            continue
        source = item.get("source")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        chunk = content.strip()
        if isinstance(source, str) and source.strip():
            chunks.append(f"[来源：{source.strip()}]\n{chunk}")
        else:
            chunks.append(chunk)

    if not chunks:
        return "未检索到可用的企业知识内容。"

    return "\n\n".join(chunks)


def _extract_project_id(context: dict[str, Any], goal: str) -> str:
    entities = context.get("entities")
    if isinstance(entities, dict):
        project_id = entities.get("project_id")
        if isinstance(project_id, str) and project_id.strip():
            return project_id.strip().upper()

        for key in ("project_ids", "projects"):
            value = entities.get(key)
            if isinstance(value, list) and value:
                first = value[0]
                if isinstance(first, str) and first.strip():
                    return first.strip().upper()
                if isinstance(first, dict):
                    nested = first.get("project_id")
                    if isinstance(nested, str) and nested.strip():
                        return nested.strip().upper()
            if isinstance(value, dict):
                nested = value.get("project_id")
                if isinstance(nested, str) and nested.strip():
                    return nested.strip().upper()

    import re

    match = re.search(r"\b(P\d{3,})\b", goal, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return ""


def _format_project_info_result(
    state: CoordinatorState,
    context: dict[str, Any],
) -> dict[str, Any]:
    project_id = _extract_project_id(context, str(state.get("goal", "")))
    if not project_id:
        reason = "Please provide a project ID, for example P001."
        return {
            "status": "failed",
            **_with_result_token(state, reason),
            "next_action": {"type": "end", "reason": reason},
        }

    try:
        project = get_project(project_id)
    except Exception as exc:
        reason = (
            "Project lookup failed"
            f" ({type(exc).__name__}); please try again."
        )
        return {
            "status": "failed",
            **_with_result_token(state, reason),
            "next_action": {"type": "end", "reason": reason},
        }

    if not isinstance(project, dict):
        reason = "Project lookup returned an invalid format."
        return {
            "status": "failed",
            **_with_result_token(state, reason),
            "next_action": {"type": "end", "reason": reason},
        }

    if project.get("error"):
        reason = f"Project '{project_id}' not found."
        return {
            "status": "failed",
            **_with_result_token(
                state,
                {"type": "project_info", "data": {}, "reason": reason},
            ),
            "next_action": {"type": "end", "reason": reason},
        }

    required_fields = ("project_id", "name", "status")
    if any(
        not isinstance(project.get(field), str) or not project.get(field)
        for field in required_fields
    ):
        reason = "Project lookup returned an invalid format."
        return {
            "status": "failed",
            **_with_result_token(state, reason),
            "next_action": {"type": "end", "reason": reason},
        }

    data = {
        "project_id": project["project_id"],
        "name": project["name"],
        "description": project.get("description"),
        "status": project["status"],
        "created_at": project.get("created_at"),
        "updated_at": project.get("updated_at"),
    }
    return {
        "status": "completed",
        **_with_result_token(
            state,
            {"type": "project_info", "data": data},
        ),
        "next_action": {"type": "end"},
    }


def _format_task_query_result(
    state: CoordinatorState,
    context: dict[str, Any],
    capability: str,
) -> dict[str, Any]:
    entities = context.get("entities")
    if not isinstance(entities, dict):
        entities = {}

    def failure(reason: str) -> dict[str, Any]:
        return {
            "status": "failed",
            **_with_result_token(state, reason),
            "next_action": {"type": "end", "reason": reason},
        }

    if capability == "task.list":
        project_id = entities.get("project_id")
        if not isinstance(project_id, str) or not project_id.strip():
            return failure("Please provide a project ID to list its tasks.")
        project_id = project_id.strip().upper()

        status_filter_requested = entities.get("status_filter_requested")
        if not isinstance(status_filter_requested, bool):
            return failure(
                "Please clarify whether you want to filter tasks by status."
            )

        status = entities.get("status")
        if status_filter_requested:
            if not isinstance(status, str) or not status.strip():
                return failure(
                    "I couldn't reliably identify the requested task status. "
                    "Please specify the status."
                )
        elif status is not None:
            return failure(
                "The task status filter was returned without being requested."
            )

        try:
            tasks = list_tasks(project_id=project_id, status=status)
        except Exception as exc:
            print(f"Task list lookup raised {type(exc).__name__}.")
            return failure(
                f"Task list lookup failed ({type(exc).__name__})."
            )

        if isinstance(tasks, dict):
            error = tasks.get("error")
            if error == "Project not found":
                return failure(f"Project '{project_id}' not found.")
            print("Task list tool returned an error.")
            return failure("Task list lookup failed.")

        if not isinstance(tasks, list):
            return failure("Task list lookup returned an invalid format.")

        data = {
            "project_id": project_id,
            "status": status,
            "tasks": tasks,
        }
        valid, reason = validate_task_list(data)
        if not valid:
            return failure(f"Task list lookup returned an invalid format: {reason}")

        return {
            "status": "completed",
            **_with_result_token(state, {"type": "task_list", "data": data}),
            "next_action": {"type": "end"},
        }

    task_id = entities.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        return failure("Please provide a task UUID to look up.")

    try:
        task_id = str(UUID(task_id.strip()))
    except ValueError:
        return failure("The task ID must be a valid UUID.")

    try:
        task = get_task(task_id)
    except Exception as exc:
        print(f"Task lookup raised {type(exc).__name__}.")
        return failure(f"Task lookup failed ({type(exc).__name__}).")

    if isinstance(task, dict) and task.get("error") == "Task not found":
        return failure(f"Task '{task_id}' not found.")
    if isinstance(task, dict) and "error" in task:
        print("Task lookup tool returned an error.")
        return failure("Task lookup failed.")

    valid, reason = validate_task_info(task)
    if not valid:
        return failure(f"Task lookup returned an invalid format: {reason}")

    return {
        "status": "completed",
        **_with_result_token(state, {"type": "task_info", "data": task}),
        "next_action": {"type": "end"},
    }


_TASK_WRITE_ACTIONS = {
    "task.create": "create",
    "task.update": "update",
    "task.complete": "complete",
    "task.cancel": "cancel",
    "task.restore": "restore",
}
_TASK_APPROVAL_FIELDS = {"employee_id", "project_id", "due_date"}
_TASK_ACTION_TOOLS = {
    "complete": complete_task,
    "cancel": cancel_task,
    "restore": restore_task,
}


def _format_task_write_result(
    state: CoordinatorState,
    context: dict[str, Any],
    capability: str,
) -> dict[str, Any]:
    action = _TASK_WRITE_ACTIONS[capability]
    request_id_value = state.get("request_id")
    request_id: str | None = None

    def finish(
        result: dict[str, Any],
        *,
        status: str,
        reason: str | None = None,
    ) -> dict[str, Any]:
        output = {
            "status": status,
            **_with_result_token(state, result),
            "next_action": {"type": "end", **({"reason": reason} if reason else {})},
        }
        return output

    def fail(code: str, message: str) -> dict[str, Any]:
        payload = {
            "type": "task_operation",
            "status": "failed",
            "action": action,
            "request_id": request_id,
            "operation_id": None,
            "task": None,
            "version": None,
            "changes": {},
            "error_code": code,
            "message": message,
        }
        return finish(payload, status="failed", reason=message)

    try:
        request_id = str(UUID(str(request_id_value)))
    except (ValueError, TypeError, AttributeError):
        return fail(
            "request_id_required",
            "A stable request_id is required for task write operations.",
        )

    actor_context = state.get("actor_context")
    if not isinstance(actor_context, dict):
        return fail(
            "authorization_unavailable",
            "Task write operations are disabled without a trusted actor.",
        )
    actor_id = actor_context.get("actor_id")
    roles = actor_context.get("roles")
    if (
        not isinstance(actor_id, str)
        or not actor_id.strip()
        or not isinstance(roles, list)
        or "platform_admin" not in roles
    ):
        return fail(
            "forbidden",
            "The current actor is not authorized to manage tasks.",
        )

    session_id = state.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return fail("invalid_input", "A valid session_id is required.")

    entities = context.get("entities")
    if not isinstance(entities, dict):
        entities = {}

    try:
        if action == "create":
            title = entities.get("title")
            project_id = entities.get("project_id")
            if not isinstance(title, str) or not title.strip():
                return fail("missing_title", "Please provide a task title.")
            if not isinstance(project_id, str) or not project_id.strip():
                return fail(
                    "missing_project_id",
                    "Please provide a project ID for the new task.",
                )
            result = create_task(
                title=title,
                project_id=project_id,
                request_id=request_id,
                actor_id=actor_id,
                session_id=session_id,
                description=entities.get("description"),
                priority=entities.get("priority") or "medium",
                employee_id=entities.get("employee_id"),
                due_date=entities.get("due_date"),
            )
            changes = {}
        else:
            task_id_value = entities.get("task_id")
            if not isinstance(task_id_value, str) or not task_id_value.strip():
                return fail("missing_task_id", "Please provide the task UUID.")
            try:
                task_id = str(UUID(task_id_value.strip()))
            except ValueError:
                return fail("invalid_task_id", "The task ID must be a UUID.")

            if action == "update":
                changes = entities.get("changes")
                if not isinstance(changes, dict) or not changes:
                    return fail(
                        "missing_changes",
                        "Please specify at least one task field to update.",
                    )
                allowed_fields = {
                    "title",
                    "description",
                    "priority",
                    "employee_id",
                    "project_id",
                    "due_date",
                }
                if set(changes) - allowed_fields:
                    return fail(
                        "invalid_changes",
                        "The requested task changes contain unsupported fields.",
                    )
                if "project_id" in changes and changes["project_id"] is None:
                    return fail(
                        "invalid_changes",
                        "Project ID cannot be cleared.",
                    )

            task_snapshot = get_task_with_version(task_id)
            if isinstance(task_snapshot, dict) and task_snapshot.get("error"):
                return fail("not_found", f"Task '{task_id}' not found.")
            if (
                not isinstance(task_snapshot, dict)
                or not isinstance(task_snapshot.get("task"), dict)
                or not isinstance(task_snapshot.get("version"), int)
            ):
                return fail(
                    "invalid_task_data",
                    "Task lookup returned an invalid format.",
                )
            task = task_snapshot["task"]
            expected_version = task_snapshot["version"]

            if action == "update":
                if "status" in changes:
                    return fail(
                        "invalid_changes",
                        "Task status must use a dedicated operation.",
                    )
                approval_fields = set(changes) & _TASK_APPROVAL_FIELDS
                if approval_fields:
                    public_changes = {}
                    if "employee_id" in changes:
                        public_changes["assignee_id"] = changes["employee_id"]
                    public_changes.update(
                        {
                            field: changes[field]
                            for field in ("project_id", "due_date")
                            if field in changes
                        }
                    )
                    diff = {
                        field: {
                            "from": task.get(
                                "employee_id" if field == "assignee_id" else field
                            ),
                            "to": value,
                        }
                        for field, value in public_changes.items()
                    }
                    approval_payload = {
                        "type": "task_operation",
                        "action": action,
                        "request_id": request_id,
                        "session_id": session_id,
                        "requester_id": actor_id.strip(),
                        "task_id": task_id,
                        "expected_version": expected_version,
                        "changes": changes,
                        "task_before": task,
                        "diff": diff,
                        "message": "Task changes require approval.",
                    }
                    return finish(
                        {
                            "type": "approval_required",
                            "approval": approval_payload,
                        },
                        status="completed",
                    )
                result = update_task(
                    task_id=task_id,
                    changes=changes,
                    expected_version=expected_version,
                    request_id=request_id,
                    actor_id=actor_id.strip(),
                    session_id=session_id,
                )
                changes = {
                    field: {
                        "from": task.get(field),
                        "to": value,
                    }
                    for field, value in changes.items()
                }
            else:
                action_tool = _TASK_ACTION_TOOLS[action]
                result = action_tool(
                    task_id=task_id,
                    expected_version=expected_version,
                    request_id=request_id,
                    actor_id=actor_id.strip(),
                    session_id=session_id,
                )
                changes = {}
    except TaskOperationError as exc:
        return fail(exc.code, str(exc))
    except Exception as exc:
        logger.exception("Task %s operation failed.", action)
        return fail(
            "operation_failed",
            f"The task {action} operation failed ({type(exc).__name__}).",
        )

    if not isinstance(result, dict) or result.get("error"):
        return fail(
            "operation_failed",
            "The task operation did not return a valid result.",
        )

    task_result = result.get("task")
    valid, reason = validate_task_info(task_result)
    if (
        not valid
        or not isinstance(result.get("operation_id"), str)
        or not isinstance(result.get("version"), int)
    ):
        logger.warning("Task write returned invalid result: %s", reason)
        return fail("invalid_result", "The task operation returned invalid data.")

    payload = {
        "type": "task_operation",
        "status": "completed",
        "action": action,
        "request_id": request_id,
        "operation_id": result["operation_id"],
        "task": task_result,
        "version": result["version"],
        "changes": changes,
        "idempotent_replay": result.get("idempotent_replay", False),
    }
    valid, reason = validate_task_operation_result(payload)
    if not valid:
        logger.error("Task operation contract violation: %s", reason)
        return fail("invalid_result", "The task operation returned invalid data.")
    return finish(payload, status="completed")


def _build_plan(
    goal: str,
    selected_agent: str,
) -> list[str]:
    """
    Build the ordered execution plan for this task.

    Plan form C (user-confirmed): a simple list of agent names that the
    Coordinator will advance through, one per loop iteration.

    This is intentionally a **deterministic heuristic** — the LLM
    normalizer produces the ``goal`` in English, so we can match
    capability keywords against it.  When the goal requires the output
    of multiple agents (e.g. "write ... and send ..."), the plan is
    a multi-element list; otherwise it is a single-step plan.

    Args:
        goal: Normalized goal string (English, from Goal Normalizer).
        selected_agent: The first agent selected by ``select_agent``.

    Returns:
        Ordered list of agent names to execute.
    """
    goal_lower = goal.lower()

    # ------------------------------------------------------------------
    # Multi-step heuristics
    # ------------------------------------------------------------------

    has_plan_intent = any(
        keyword in goal_lower
        for keyword in (
            "plan",
            "meeting",
            "schedule",
            "organize",
            "arrange",
        )
    )
    has_write_intent = any(
        keyword in goal_lower
        for keyword in (
            "draft",
            "write",
            "compose",
            "create an email",
            "create a meeting",
        )
    )
    has_send_intent = any(
        keyword in goal_lower
        for keyword in (
            "send",
            "deliver",
            "deliver the",
            "notify",
        )
    )

    agents = set()

    if has_plan_intent:
        agents.add("planning")

    # Sending implies the email must be drafted (comm) AND sent (email).
    # Writing alone only implies drafting (comm).
    if has_send_intent:
        agents.add("communication")
        agents.add("email")
    elif has_write_intent:
        agents.add("communication")

    # Fallback: use the router's pick if nothing matched.
    if not agents:
        return [selected_agent]

    # Fix the canonical order: planning → communication → email
    canonical = ["planning", "communication", "email"]
    ordered_plan = [a for a in canonical if a in agents]

    print(f"Built plan: {ordered_plan}")
    return ordered_plan


def _handle_agent_results(
    state: CoordinatorState,
) -> dict | None:
    """
    Handle AgentResults that have been returned by SubAgents.

    The Coordinator only consumes the public AgentResult contract.
    It does not access any SubAgent internal state.

    In plan form C, this function does NOT immediately return end
    after the first SubAgent completes.  Instead it advances the
    ``current_step`` index through ``plan`` and delegates the next
    agent, until the plan is exhausted.
    """

    agent_results = state.get(
        "agent_results",
        {},
    )

    if not agent_results:
        return None

    plan: list[str] = state.get("plan") or []
    current_step: int = state.get("current_step", 0)
    goal: str = state.get("goal", "")
    context: dict = state.get("context") or {}

    # No plan was built (shouldn't happen for delegated flows, but
    # guard against it).  Fall back to the old single-step behavior.
    if not plan:
        latest_agent = next(reversed(agent_results))
        agent_result = agent_results[latest_agent]
        status = agent_result.get("status", "")
        if status in ("completed", "failed"):
            return {
                "status": status,
                **_with_result_token(state, agent_result.get("result")),
                "next_action": {"type": "end"},
            }
        return None

    # Advance to the next step in the plan.
    next_step = current_step + 1

    if next_step < len(plan):
        # There is another agent to run.
        next_agent = plan[next_step]

        # Carry the previous step's output into the next agent's
        # context so it is available as coordination data.
        # (SubAgents own their results; the Coordinator is the only
        #  one allowed to shuttle them between Delegation contexts.)
        prev_agent = current_step if current_step < len(plan) else None
        # Find the just-finished result: the agent at the previous index.
        if current_step >= 0 and current_step < len(plan):
            prev_agent_name = plan[current_step]
            prev_result = (agent_results or {}).get(prev_agent_name, {})
            if prev_result:
                context = {
                    **context,
                    "previous_result": prev_result.get("result"),
                    "previous_agent": prev_agent_name,
                }
                result_obj = prev_result.get("result") or {}
                if (
                    result_obj.get("type") == "email_draft"
                    and result_obj.get("data")
                ):
                    context["email_draft"] = result_obj["data"]

        delegation: Delegation = {
            "agent": next_agent,
            "goal": goal,
            "context": context,
        }

        print(f"Plan step {next_step}/{len(plan)}: delegating {next_agent}")
        return {
            "current_step": next_step,
            "active_agents": [next_agent],
            "context": context,
            "status": "running",
            "next_action": {
                "type": "delegate",
                "delegation": delegation,
            },
        }

    # Last step is done — return the final result.
    latest_agent = next(reversed(agent_results))
    agent_result = agent_results[latest_agent]
    status = agent_result.get("status", "")

    if status == "awaiting_human_approval":
        # Handled by the graph's route_after_subagent → await_human node.
        # The Coordinator must not close the flow; it just passes through.
        return {
            "status": "competing_for_approval",
            "next_action": {"type": "end"},
        }

    print(f"Plan complete ({next_step} steps done)."
          f" Final status: {status}")
    return {
        "status": "completed" if status == "completed" else "failed",
        **_with_result_token(state, agent_result.get("result")),
        "next_action": {"type": "end"},
    }


def coordinator_agent(
    state: CoordinatorState,
):
    """
    Coordinate the global task execution.

    The Coordinator owns the global execution state.

    Its responsibilities include:
    1. Consume completed SubAgent results.
    2. Normalize the raw user request into an Agent-facing goal.
    3. Select the appropriate Agent through the Routing layer.
    4. Create a high-level delegation for the selected Agent.

    The Coordinator must not manage the internal state
    of individual SubAgents.
    """

    print()
    print("========== Coordinator ==========")
    print()

    status = state.get(
        "status",
        "",
    )

    if status in {
        "completed",
        "failed",
        "cancelled",
    }:
        # Preserve the upstream next_action reason when present (e.g. a
        # normalize_goal failure that already wrote next_action = {type:
        # "end", reason: "..."}).  LangGraph's default last-write-wins
        # merge for non-reducer fields would otherwise drop the reason
        # when this branch overwrites next_action with a bare
        # {"type": "end"}.
        prev = state.get("next_action") or {}
        next_action = {"type": "end"}
        if isinstance(prev, dict):
            prev_reason = prev.get("reason")
            if isinstance(prev_reason, str) and prev_reason.strip():
                next_action["reason"] = prev_reason
        return {
            "next_action": next_action,
        }

    # ---------------------------------------------------------
    # Step 0: Handle Agent Results
    # ---------------------------------------------------------

    agent_result_handling = _handle_agent_results(
        state
    )

    if agent_result_handling is not None:
        print("Coordinator received AgentResult:")
        print(agent_result_handling)

        return agent_result_handling

    # ---------------------------------------------------------
    # Step 1: Validate User Request
    # ---------------------------------------------------------

    user_request = state.get(
        "user_request",
        "",
    )

    if not user_request:
        return {
            "status": "failed",
            **_with_result_token(
                state, "No user request was provided."
            ),
            "next_action": {
                "type": "end",
            },
        }

    goal = state.get(
        "goal",
        "",
    )

    context = state.get(
        "context",
        {},
    )

    user_language = state.get(
        "user_language",
        "",
    )

    intent = state.get("intent", "") or ""

    # ---------------------------------------------------------
    # Step 2a: Intent-based short-circuit (zero SubAgent fanout)
    #
    # Two of the four intent values are UNAMBIGUOUS at the
    # Coordinator level and never benefit from entering routing or
    # SubAgent delegation.  We therefore act on them BEFORE calling
    # select_agent:
    #
    #   * conversation: a plain chit-chat / greeting.  The user just
    #     wants a reply; no agent can improve it.  We signal the
    #     graph's terminal node via next_action={"type":"respond"};
    #     _end_node produces the user_language-aware welcome text.
    #
    #   * unrecognized: the Normalizer could not reliably classify
    #     the request and produced no actionable goal.  Treating
    #     this as a success would hide a real failure (the user
    #     asked for something we did not understand), so we surface
    #     status="failed" with a specific reason.  This branch is
    #     reached explicitly from intent="unrecognized"; it is NOT
    #     entered merely by having an empty goal (empty goal with a
    #     valid intent goes through the existing routing path).
    #
    # The other two values (task / knowledge) DO require the
    # existing routing + Select_agent machinery and behave EXACTLY
    # as before -- no new LLM calls, no new knowledge-answer chain,
    # no widening of routing_failed semantics.  That preserves the
    # user's constraint that `routing.status == "unresolved"` alone
    # must never decide "this is chit-chat".
    # ---------------------------------------------------------

    if intent == "conversation":
        print("Intent=conversation -> respond directly (no SubAgent)")
        return {
            "user_language": user_language,
            "goal": goal,
            "context": context,
            "status": "completed",
            "next_action": {
                "type": "respond",
            },
        }

    if intent == "unrecognized":
        print("Intent=unrecognized -> explicit failure")
        reason = (
            "The request intent cannot be reliably classified."
        )
        # AC2-1a: only emit `next_action.reason` (no `result` field).
        #
        # The duplicate `"result": reason` was a pre-existing
        # inconsistency: `_end_node` returns `state.get("result")`
        # first *before* it composes the Phase-AA "任务未完成：…"
        # prefix from `next_action.reason`, so the welcome-text
        # prefix was silently bypassed and the user saw the raw
        # "The request intent cannot be reliably classified."
        # line instead of "任务未完成：…".
        #
        # Removing the duplicate `result` here keeps the
        # `_end_node` failure-prefixed chain intact (it lands in
        # the Phase-AA `failed/cancelled` branch, which calls
        # `_format_final_reason`), while still leaving the
        # `next_action.reason` for consumers that read reasoning
        # directly (e.g. the chat API's `failure_reason`
        # extraction).  No new fields are introduced and no other
        # branch is affected.
        return {
            "user_language": user_language,
            "goal": goal,
            "context": context,
            "status": "failed",
            "next_action": {"type": "end", "reason": reason},
        }

    # ---------------------------------------------------------
    # Step 2b: Structured capability short-circuits
    #
    # Read-only capabilities are handled before intent-specific routing so
    # their structured contract does not depend on downstream agent routing.
    # ---------------------------------------------------------
    capability = str(context.get("capability", "") or "")
    if capability == "project.read":
        print("Capability=project.read -> direct project lookup")
        return _format_project_info_result(state, context)
    if capability in ("task.list", "task.read"):
        print(f"Capability={capability} -> direct task query")
        return _format_task_query_result(state, context, capability)
    if capability in _TASK_WRITE_ACTIONS:
        print(f"Capability={capability} -> direct task write")
        return _format_task_write_result(state, context, capability)

    # ---------------------------------------------------------
    # Step 2c: Enterprise knowledge
    #
    # Knowledge requests do not represent an enterprise task and must
    # not pass through the task-only routing/entity gate.
    # ---------------------------------------------------------
    if intent == "knowledge":
        if not isinstance(goal, str) or not goal.strip():
            reason = "Knowledge request has no normalized goal."
            return {
                "user_language": user_language,
                "goal": "",
                "context": context,
                "status": "failed",
                "next_action": {"type": "end", "reason": reason},
            }

        answer = _format_enterprise_knowledge_result(goal)
        print("Enterprise knowledge answer:")
        print(answer)
        if answer.startswith("企业知识检索失败"):
            return {
                "user_language": user_language,
                "goal": goal,
                "context": context,
                "status": "failed",
                **_with_result_token(state, answer),
                "next_action": {
                    "type": "end",
                    "reason": answer,
                },
            }
        return {
            "user_language": user_language,
            "goal": goal,
            "context": context,
            "status": "completed",
            **_with_result_token(state, answer),
            "next_action": {"type": "end"},
        }

    # ---------------------------------------------------------
    # Step 2: Goal Normalization
    # ---------------------------------------------------------

    if not goal:
        print("Coordinator received user request:")
        print(user_request)

        normalized = normalize_goal(
            user_request,
        )

        if normalized["status"] != "success":
            print("Goal normalization failed:")
            print(normalized)

            reason = normalized.get(
                "reason",
                "Failed to normalize user request.",
            )
            return {
                "status": "failed",
                **_with_result_token(state, reason),
                "next_action": {
                    "type": "end",
                },
            }

        goal = normalized["goal"]

        user_language = normalized.get(
            "user_language",
            "",
        )

        context = {
            **context,
            "constraints": normalized.get(
                "constraints",
                [],
            ),
            "entities": normalized.get(
                "entities",
                {},
            ),
        }

        print("Normalized Agent Goal:")
        print(goal)

    else:
        print("Coordinator Agent Goal:")
        print(goal)

    # ---------------------------------------------------------
    # Step 3: Agent Routing
    #
    # `allow_task_gate_bypass=True` is passed ONLY for
    # intent="task" so the LLM/keyword routing pass can still
    # consider goals that lack an explicit enterprise id
    # (e.g. "Draft and send an email to a colleague.").  The
    # bypass is a gate bypass, not a route success shortcut:
    # if the LLM/keyword pass concludes no profile matches, the
    # `unresolved` decision is returned unchanged and the
    # coordinator's existing `status="routing_failed"` branch
    # still fires.  knowledge / conversation / unrecognized /
    # empty / unknown intents keep the strict entity gate —
    # the flag never leaks into the RoutingDecision payload.
    # ---------------------------------------------------------

    routing = select_agent(
        goal,
        AGENT_PROFILES,
        allow_task_gate_bypass=(intent == "task"),
    )

    print("Routing Decision:")
    print(routing)

    if routing["status"] != "selected":
        routing_reason = routing.get(
            "reason",
            "Unable to select an Agent.",
        )
        return {
            "user_language": user_language,
            "goal": goal,
            "context": context,
            "status": "routing_failed",
            **_with_result_token(state, routing_reason),
            "next_action": {
                "type": "end",
            },
        }

    selected_agent = routing["agent"]

    print("Selected Agent:")
    print(selected_agent)

    # ---------------------------------------------------------
    # Step 4: Build Plan + Delegation
    # ---------------------------------------------------------

    # Determine the execution plan (ordered agent list).
    # Plan form C: a list of agent names; the Coordinator advances
    # through it one step per loop iteration.
    plan = _build_plan(goal, selected_agent)
    current_step = 0  # start with the first agent

    # The first agent to delegate is always plan[0].
    # Note: plan[0] may differ from selected_agent (e.g. the router
    # picks "communication" but the plan says start with "planning"
    # because the goal has both plan + write + send intent).
    first_agent = plan[0]

    delegation: Delegation = {
        "agent": first_agent,
        "goal": goal,
        "context": context,
    }

    print("Execution Plan:")
    print(f"  plan={plan}")
    print(f"  starting with={first_agent}")
    print("Delegation:")
    print(delegation)

    return {
        "user_language": user_language,
        "goal": goal,
        "context": context,
        "plan": plan,
        "current_step": current_step,
        "active_agents": [
            first_agent,
        ],
        "status": "running",
        "next_action": {
            "type": "delegate",
            "delegation": delegation,
        },
    }


def route_from_coordinator(
    state: CoordinatorState,
):
    next_action = state.get(
        "next_action",
    )

    if not next_action:
        return END

    action_type = next_action.get(
        "type",
    )

    if action_type == "delegate":
        delegation = next_action.get(
            "delegation",
        )

        if delegation:
            return delegation["agent"]

    if action_type == "end":
        return END

    return END