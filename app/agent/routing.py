import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class RoutingDecision(dict):
    """
    Result of Agent Selection.

    A routing decision tells the Coordinator which Agent should
    receive the next delegation and why.
    """


# ------------------------------------------------------------------
# LLM-based agent routing (primary path).
# Falls back to keyword scoring (_keyword_select) when the LLM
# is unavailable or returns an invalid answer.
# ------------------------------------------------------------------


def _select_agent_llm_client():
    # Import inside the function to avoid a circular import at module
    # load.  Tests can monkeypatch ``app.agent.routing._select_agent_llm_client``
    # without changing the public routing contract.
    from app.agent.goal import client as GROQ_CLIENT, MODEL

    return GROQ_CLIENT, MODEL


def _select_agent_llm(
    goal: str,
    profiles: dict[str, dict[str, Any]],
    user_language: str = "",
) -> RoutingDecision | None:
    """
    Use an LLM to pick the correct agent based on the goal's
    semantic meaning.  Returns None on any failure so the caller
    can fall back to keyword scoring.
    """
    try:
        # Import here to avoid a circular import at module load.
        GROQ_CLIENT, MODEL = _select_agent_llm_client()

        profile_blocks: list[str] = []
        for name, profile in profiles.items():
            desc = profile.get("description", "").strip()
            caps = ", ".join(profile.get("capabilities", []))
            profile_blocks.append(
                f'- "{name}": {desc} (capabilities: [{caps}])'
            )

        system_prompt = (
            "You are the routing engine of an enterprise AI work "
            "assistant. Given a normalized goal, select the single "
            "most appropriate agent from the list below.\n\n"
            "Rules:\n"
            "1. Choose the agent whose capabilities best match the "
            "goal's primary intent.\n"
            "2. If the goal is chit-chat, a general question, or "
            "cannot be mapped to any agent, use null for agent.\n"
            "3. Return ONLY a JSON object, no extra text.\n\n"
            "Available agents:\n"
            + "\n".join(profile_blocks)
            + "\n\n"
            "Respond with EXACTLY one JSON object:\n"
            '{\n  "agent": "<name>" or null,\n'
            '  "reason": "<one sentence>"\n}\n'
            "Valid agent names: "
            + ", ".join(f'"{n}"' for n in profiles)
            + " or null."
        )

        response = GROQ_CLIENT.chat.completions.create(
            model=MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": goal},
            ],
        )

        raw = (response.choices[0].message.content or "").strip()
        # Extract JSON object (handle possible markdown wrapping)
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start == -1 or end == 0:
            logger.warning("LLM routing: no JSON in response: %s", raw)
            return None

        data = json.loads(raw[start:end])
        agent = data.get("agent")
        reason = data.get("reason", "")

        if agent is not None and agent not in profiles:
            logger.warning(
                "LLM routing: unknown agent '%s'; falling back to keyword.",
                agent,
            )
            return None

        return {
            "status": "selected" if agent else "unresolved",
            "agent": agent,
            "reason": reason or (
                "LLM routing" if agent else "No agent matched (LLM)."
            ),
            "scores": {
                n: (1 if n == agent else 0) for n in profiles
            },
        }

    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "LLM routing failed (%s); falling back to keyword.",
            repr(exc),
        )
        return None


# ------------------------------------------------------------------
# Intent (entity) filter — does this goal reference a real
# enterprise object the SubAgents can actually operate on?
#
# Routing alone (keyword scoring) is too greedy: a generic
# conversational request like "list of tasks you can help with"
# contains the word "task" and would pick the planning agent
# even though there is no enterprise entity to plan for.
#
# We therefore require at LEAST one enterprise entity signal
# before returning a positive `selected` decision:
#   * an enterprise id pattern  (P\d+, E\d+, T\d+, PROJECT-...)
#   * a quoted entity id anywhere in the goal
#   * a "plan/schedule/arrange/organize/create a meeting" verb
#     + a named participant (proper noun / capitalized word)
#
# If none of those signals are present, routing returns
# `unresolved` and the Coordinator's `respond` branch handles
# the request.  This is a *guard* on top of the keyword score —
# it never downgrades a positive score to 0 on its own; it only
# forces `unresolved` when the keyword score would otherwise be
# positive *and* no entity signal exists.
# ------------------------------------------------------------------

# Enterprise id patterns (mirrors the existing app.tools conventions).
_ENTERPRISE_ID_PATTERNS = (
    "p0", "e0", "t0",          # P001, E001, T0001, ... (lowercase — goal is .lower()'d)
    "project-", "employee-",
)

# Verbs whose short-form enterprise references (e.g. "Close P003.")
# should be treated as actionable enterprise targets even when no
# explicit "project" word is present in the sentence.
_CLOSE_PROJECT_SHORT_VERBS = (
    "close", "closes", "closed",
    "shut", "shuts", "shut down",
    "end",
)

# Verbs that signal an enterprise *action* (not chit-chat).
_ENTERPRISE_ACTION_VERBS = (
    "plan", "schedule", "arrange", "organize",
    "create a meeting", "create a plan",
    "book a meeting", "set up a meeting",
    "notify", "assign", "recruit",
)


def _has_enterprise_entity(goal: str) -> bool:
    """Return True if the goal references at least one concrete
    enterprise object the SubAgents could act on.

    Only consulted by `select_agent` — when False, even a
    keyword-positive score is demoted to `unresolved` so the
    Coordinator can fall back to `respond`.
    """
    if not goal:
        return False

    goal_lower = goal.lower()

    # 1) Explicit enterprise id (P0xx / E0xx / T0xxx / PROJECT-...).
    #    For short close / shut / end sentences, only project-like ids
    #    are treated as enterprise entity signals so that
    #    "Close P003." is not dropped as a non-enterprise request.
    has_project_id = False
    has_employee_id = False
    has_task_id = False
    for token in _ENTERPRISE_ID_PATTERNS:
        if token not in goal_lower:
            continue
        if token == "p0":
            has_project_id = True
        elif token == "e0":
            has_employee_id = True
        elif token == "t0":
            has_task_id = True

    if has_project_id:
        return True

    # 2) Quoted id (user typed "P001" / 'E001' with quotes).
    if any(c in goal for c in ("\u201c", "\u201d", '"', "'")):
        # Treat any quoted token as an enterprise reference.
        return True

    if has_employee_id or has_task_id:
        return True

    # 3) Action verb + a capitalized word (likely a person name
    #    or project title).  We look at the *raw* goal, so
    #    "Alice"/"Bob"/"Carol" still reference real people.
    tokens = goal.split()
    has_verb = any(v in goal_lower for v in _ENTERPRISE_ACTION_VERBS)
    has_selected_entity_verb = any(
        v in goal_lower for v in _CLOSE_PROJECT_SHORT_VERBS
    )
    has_named_entity = any(
        len(t) > 2 and t[0].isupper() and t.isalpha()
        for t in tokens
    )

    return (has_verb or has_selected_entity_verb) and has_named_entity


def select_agent(
    goal: str,
    profiles: dict[str, dict[str, Any]],
    user_language: str = "",
    *,
    allow_task_gate_bypass: bool = False,
) -> RoutingDecision:
    """
    Select the most appropriate Agent for a goal.

    Primary path: LLM-based semantic routing.
    Fallback path: deterministic keyword-score routing (the
    original implementation), used when the LLM is unavailable
    or returns an invalid answer.

    The entity guard (_has_enterprise_entity) is applied as a
    final check: even if the keyword score is positive, a goal
    with no enterprise signal is forced to `unresolved` so the
    Coordinator can fall back to `respond`.

    Intent gate (pre-LLM filter):
        When `allow_task_gate_bypass` is True (Coordinator sets it
        only for `intent == "task"`), the pre-LLM entity gate is
        skipped so the LLM/keyword pass can still pick an agent
        for task-style goals that do not carry an explicit
        enterprise id (e.g. "Draft and send an email to a
        colleague."). The LLM/keyword pass itself still runs and
        can return `unresolved` when no agent genuinely matches;
        this flag never forces a "selected" outcome.  The flag is
        intentionally a keyword-only parameter so existing call
        sites (e.g. `select_agent(goal, AGENT_PROFILES)`) keep the
        old contract untouched, and no intent string leaks into
        the RoutingDecision payload.
    """

    goal_lower = goal.lower()

    # Intent gate: without an enterprise signal, don't even try
    # LLM routing — go straight to unresolved (respond path).
    # Bypassed ONLY when the caller (Coordinator) vets the intent
    # as an explicit "task" and opts into `allow_task_gate_bypass`.
    if not (allow_task_gate_bypass or _has_enterprise_entity(goal)):
        return {
            "status": "unresolved",
            "agent": None,
            "reason": (
                "No enterprise entity or action target detected "
                "in the goal; routed to conversational responder."
            ),
            "scores": {name: 0 for name in profiles},
        }
    # (When either flag or entity is present, execution continues
    # straight to the LLM/keyword scoring below — no separate pass
    # branch is needed.)

    # LLM routing (primary path, semantic).
    try:
        llm_decision = _select_agent_llm(goal, profiles, user_language)
    except Exception:
        llm_decision = None
    if llm_decision is not None:
        return llm_decision

    # Keyword fallback (original deterministic scoring).
    scores: dict[str, int] = {}

    for agent_name, profile in profiles.items():
        score = 0

        # Agent name
        if agent_name.lower() in goal_lower:
            score += 3

        # Description
        description = profile.get(
            "description",
            "",
        ).lower()

        for word in description.split():
            if len(word) > 3 and word in goal_lower:
                score += 1

        # Capabilities
        capabilities = profile.get(
            "capabilities",
            [],
        )

        for capability in capabilities:
            capability_text = capability.replace(
                "_",
                " ",
            ).lower()

            for word in capability_text.split():
                if len(word) > 3 and word in goal_lower:
                    score += 2

        scores[agent_name] = score

    if not scores:
        return {
            "status": "failed",
            "agent": None,
            "reason": "No Agent Profiles are available.",
        }

    selected_agent = max(
        scores,
        key=scores.get,
    )

    if scores[selected_agent] == 0:
        return {
            "status": "unresolved",
            "agent": None,
            "reason": "No Agent matched the goal.",
            "scores": scores,
        }

    return {
        "status": "selected",
        "agent": selected_agent,
        "reason": (
            f"Selected '{selected_agent}' "
            f"based on profile capability matching."
        ),
        "scores": scores,
    }