import json
import re
from typing import Any

from groq import Groq


MODEL = "openai/gpt-oss-120b"

client = Groq()

# Some models wrap the JSON payload in a markdown code fence even when
# response_format={"type": "json_object"} is requested.  Strip a single
# matching pair of fence markers (```` ```json ```` or ```` ``` ````)
# around the entire payload before handing to json.loads.  This is a
# well-scoped defensive parse: if the content is already bare JSON it
# is returned unchanged.

# Canonical intent values produced by the Goal Normalizer.  The
# Coordinator dispatches on this field, so it is a strict closed
# enum: anything outside this set is a contract violation and must
# surface as a hard failure (the user explicitly forbade silently
# defaulting invalid intents to "conversation").
VALID_INTENTS = frozenset(
    {
        "conversation",
        "knowledge",
        "task",
        "unrecognized",
    }
)

VALID_CAPABILITIES = frozenset(
    {
        "",
        "project.read",
        "task.list",
        "task.read",
        "task.create",
        "task.update",
        "task.complete",
        "task.cancel",
        "task.restore",
    }
)

_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n(.*?)\n```?\s*$",
    re.DOTALL,
)


def _strip_markdown_fence(content: str) -> str:
    if not isinstance(content, str):
        return content
    m = _FENCE_RE.match(content)
    if m:
        return m.group(1)
    return content


def normalize_goal(
    user_request: str,
) -> dict[str, Any]:
    """
    Convert a user-facing request into an Agent-facing goal.

    The original user request may be written in any language.
    The normalized goal is intended for internal Agent routing
    and delegation.

    This function performs semantic normalization rather than
    simple translation.
    """

    if not user_request.strip():
        return {
            "status": "failed",
            "user_language": "",
            "goal": "",
            "constraints": [],
            "entities": {},
            "reason": "User request is empty.",
        }

    messages = [
        {
            "role": "system",
            "content": """
You are the Goal Normalizer of an enterprise AI work assistant.

Your job is to transform a user's natural-language request into
a concise, language-independent Agent-facing goal.

The user may write in Chinese, Japanese, English, or another language.

Do not simply translate the request.

Understand the user's intended task and express the task clearly
for downstream Agents.

The normalized goal should:
- preserve the user's actual intent
- remove conversational filler
- preserve important constraints
- preserve important entities
- be concise
- be written in English

IMPORTANT: Enterprise ID conventions:
- P followed by digits (e.g. P001, P003) = PROJECT ID.
  Never rewrite or reinterpret a project ID as a ticket.
- E followed by digits (e.g. E001) = EMPLOYEE ID.
- T followed by digits (e.g. T0001) = TICKET ID.
When normalizing short sentences containing an enterprise ID,
preserve the entity type. Do NOT rewrite "Close P003" as
"Close ticket P003". Do NOT add "project", "ticket", or any
other entity-type word that is not in the original request.

Also identify the primary language used by the user.

Use one of these language codes when possible:
- "zh" for Chinese
- "ja" for Japanese
- "en" for English

For other languages, use an appropriate ISO 639-1 language code
when you can identify it.

Do not invent information.

ALSO classify the user's primary INTENT as exactly one of:
- "conversation": simple greeting / small talk / chit-chat with no actionable work and no factual question.
- "knowledge": a factual or informational question (e.g. "What is MCP?" / "什么是 MCP？").
- "task": an actionable work request, including multi-step enterprise tasks. Use "task" (NOT "knowledge") whenever the user asks the assistant to DO something, even if the subject matter is knowledge-like.
- "unrecognized": the request cannot be reliably classified into one of the above (e.g. gibberish, highly ambiguous fragments).

Project detail/status questions such as "show P001",
"Tell me about project P001", and "What is the status of P001?"
are task requests with capability "project.read", not knowledge requests.

Read-only task queries are task requests too:
- "task.list": list tasks. Assign this capability even when the user
  did not specify a project_id; never infer or choose a project. Extract
  project_id only when it is explicit.
- "task.read": retrieve one task; extract its UUID into entities.task_id.
Do not assign these capabilities based only on a project ID. Requests to
close, update, create, complete, or delete projects or tasks are actions,
not task.list/task.read requests.
Task write capabilities are supported only for explicit requests about a
single task:
- "task.create": create a task. Extract its explicit project_id and title;
  include only other fields explicitly provided by the user.
- "task.update": update a task identified by its UUID. Put only fields the
  user explicitly wants changed in entities.changes. Keep explicit null
  values when the user asks to clear description, employee_id, or due_date.
  Never include status in changes.
- "task.complete", "task.cancel", and "task.restore": apply the requested
  dedicated status action to a task identified by UUID in entities.task_id.
Project IDs such as P001 are not task UUIDs. In particular, "Close P001" is not
task.complete and must keep capability="" so the existing task-action
routing remains in effect.
When the requested write action is clear but a required value is missing,
keep the corresponding capability and omit the missing entity so the
Coordinator can ask for it. Never invent IDs or values. Do not assign a
task write capability when the target itself is ambiguous.

For every task.list request, entities MUST include:
- "project_id": an explicit project ID or null when the user did not
  provide one. Never infer a project.
- "status_filter_requested": true only when the user explicitly requested
  a status filter; otherwise false.
- "status": the canonical task status only when it can be identified
  reliably; use null when no filter was requested or when the requested
  status cannot be identified reliably.
If a status filter was explicitly requested but its canonical value is
unclear, keep status_filter_requested=true and set status=null. Never
silently omit the requested filter or replace it with an unfiltered query.
Do not invent status values or infer a status from unrelated wording.
When the user explicitly names "pending" or "completed", copy that exact
canonical value to status. These values are observed in current task data
and business code; they are examples, not an exhaustive status enum.
For example, "List pending tasks for project P001" must produce
status_filter_requested=true and status="pending".

Composite requests that include a work goal MUST use "task".

For task requests, optionally classify a single business capability:
- "project.read": the user only asks to view/query project details.
- "task.list": the user only asks to list tasks; the project ID may be
  missing and must then be requested by the Coordinator.
- "task.read": the user only asks to view one task by UUID.
- "task.create", "task.update", "task.complete", "task.cancel", and
  "task.restore": explicit task write actions described above.
- "" (empty string): no specific supported capability is identified.

Close, update, create, or delete requests are NOT project.read.
Do not infer project.read for requests whose main goal is to close,
update, create, or delete a project or project tasks.

Return JSON only:

{
    "user_language": "zh",
    "goal": "...",
    "intent": "conversation" | "knowledge" | "task" | "unrecognized",
    "capability": "project.read" | "task.list" | "task.read" |
                  "task.create" | "task.update" | "task.complete" |
                  "task.cancel" | "task.restore" | "",
    "constraints": [],
    "entities": {
        "project_id": "P001 or null",
        "title": "explicit task title or null",
        "description": "explicit task description or null",
        "priority": "explicit priority or null",
        "employee_id": "explicit employee ID or null",
        "due_date": "explicit date in YYYY-MM-DD format or null",
        "changes": {
            "title": "include only explicitly requested update fields"
        },
        "status_filter_requested": false,
        "status": "canonical status or null",
        "task_id": "UUID or null"
    }
}
""",
        },
        {
            "role": "user",
            "content": user_request,
        },
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        response_format={
            "type": "json_object",
        },
    )

    content = response.choices[0].message.content

    if not content:
        return {
            "status": "failed",
            "user_language": "",
            "goal": "",
            "constraints": [],
            "entities": {},
            "reason": "LLM returned an empty response.",
        }

    try:
        normalized = json.loads(_strip_markdown_fence(content))
    except json.JSONDecodeError:
        return {
            "status": "failed",
            "user_language": "",
            "goal": "",
            "constraints": [],
            "entities": {},
            "reason": "LLM returned invalid JSON.",
        }

    intent = normalized.get("intent")
    if not isinstance(intent, str) or not intent.strip():
        return {
            "status": "failed",
            "user_language": "",
            "goal": "",
            "intent": "",
            "constraints": [],
            "entities": {},
            "reason": "LLM did not return a valid intent.",
        }

    if intent not in VALID_INTENTS:
        return {
            "status": "failed",
            "user_language": "",
            "goal": "",
            "intent": "",
            "constraints": [],
            "entities": {},
            "reason": "LLM did not return a valid intent.",
        }

    goal = normalized.get("goal")

    if not isinstance(goal, str):
        return {
            "status": "failed",
            "user_language": "",
            "goal": "",
            "intent": intent,
            "constraints": [],
            "entities": {},
            "reason": "LLM did not return a valid goal.",
        }

    if intent != "conversation" and not goal.strip():
        return {
            "status": "failed",
            "user_language": "",
            "goal": "",
            "intent": intent,
            "constraints": [],
            "entities": {},
            "reason": "Goal must be a non-empty string for this intent.",
        }

    user_language = normalized.get(
        "user_language",
        "",
    )

    if not isinstance(user_language, str):
        user_language = ""

    capability = normalized.get("capability", "")
    if not isinstance(capability, str):
        capability = ""
    capability = capability.strip()
    if capability not in VALID_CAPABILITIES:
        capability = ""

    return {
        "status": "success",
        "user_language": user_language.strip(),
        "goal": goal.strip(),
        "intent": intent,
        "capability": capability,
        "constraints": normalized.get(
            "constraints",
            [],
        ),
        "entities": normalized.get(
            "entities",
            {},
        ),
    }