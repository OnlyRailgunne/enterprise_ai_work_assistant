import json
import logging
from typing import Any, Callable, TypedDict

from app.agent.hitl_policy import requires_human
from app.agent.runtime.action import LLMAction
from app.agent.runtime.provider import (
    GroqProvider,
    LLMProvider,
)

logger = logging.getLogger(__name__)

# Human-facing wording for actions that require approval. v1 only has
# send_email; fall back to the generic message for anything unknown.
_HITL_REASON_BY_TOOL = {
    "send_email": "Sending an email creates an external side effect.",
}

_HITL_MESSAGE_BY_TOOL = {
    "send_email": "是否发送这封邮件？",
}


class ExecutionResult(TypedDict):
    """
    Result returned by the Agent Execution Runtime.

    Runtime -> SubAgent contract.

    Runtime reports execution facts.

    It does not decide whether the SubAgent's business goal
    has been completed.
    """

    status: str
    messages: list[dict[str, Any]]
    observations: list[dict[str, Any]]
    final_response: str
    # HITL pause context. Both are None on every non-paused path
    # (completed / failed / max_iterations) so the outer shape is
    # always consistent and the graph layer never hits a KeyError.
    pending_action: dict[str, Any] | None
    human_request: dict[str, Any] | None


class AgentRuntime:
    """
    Generic execution runtime for one SubAgent.

    Responsibilities:
    - ask an LLM Provider for the next runtime action
    - validate the action against the Runtime tool contract
    - execute valid tools
    - feed observations back to the LLM
    - stop on a final response or execution limit

    The Runtime does not know:
    - which SubAgent is using it
    - the SubAgent's business goal
    - Coordinator state
    - whether the business goal has been completed
    """

    def __init__(
        self,
        provider: LLMProvider | None = None,
    ):
        self.provider = provider or GroqProvider()

    def complete_json(
        self,
        messages: list[dict[str, Any]],
    ) -> str:
        """
        Request one structured JSON response through the Provider.

        This does not execute tools.

        It allows a SubAgent to generate its own structured business
        result without reaching into a concrete LLM client.
        """

        response = self.provider.complete_json(
            messages
        )

        return response["content"]

    def execute(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_functions: dict[str, Callable[..., Any]],
        max_iterations: int = 8,
        empty_content_limit: int = 2,
        invalid_action_limit: int = 2,
    ) -> ExecutionResult:
        """
        Execute one generic LLM/tool execution loop.

        Runtime owns execution mechanics.

        SubAgent owns business interpretation of the result.
        """

        execution_messages = list(messages)
        available_tools = self._build_tool_contract(
            tools=tools,
            tool_functions=tool_functions,
        )

        return self._run_loop(
            execution_messages=execution_messages,
            tools=tools,
            available_tools=available_tools,
            observations=[],
            final_response="",
            max_iterations=max_iterations,
            empty_content_limit=empty_content_limit,
            invalid_action_limit=invalid_action_limit,
        )

    def resume(
        self,
        messages: list[dict[str, Any]],
        pending_action: dict[str, Any],
        decision: dict[str, str],
        tools: list[dict[str, Any]],
        tool_functions: dict[str, Callable[..., Any]],
        observations: list[dict[str, Any]],
        max_iterations: int = 8,
    ) -> ExecutionResult:
        """
        Resume execution after a human decision on a paused action.

        Two v1 verdicts:

        - "approve": the stored tool call is executed once (bypassing
          the HITL gate for this specific call only) and the result is
          fed back to the LLM as an observation. Execution continues.

        - "reject": the tool is NOT executed. A human_decision
          observation is fed back to the LLM, which then decides the
          next business step on its own. This is NOT a failure.

        All subsequent tool calls in the continued loop still pass
        through the shared HITL gate.
        """

        execution_messages = list(messages)
        observations = list(observations)

        available_tools = self._build_tool_contract(
            tools=tools,
            tool_functions=tool_functions,
        )

        decision_str = str(decision.get("decision", "")).lower()

        if decision_str == "approve":
            observation = self._execute_tool(
                tool_name=pending_action.get("tool", ""),
                tool_args=pending_action.get("arguments", {}),
                tool_functions=available_tools,
            )
        elif decision_str == "reject":
            observation = {
                "type": "human_decision",
                "decision": "reject",
                "tool": pending_action.get("tool", ""),
            }
        else:
            observation = {
                "type": "invalid_action",
                "error": (
                    "Unknown HITL decision: "
                    f"{decision.get('decision')}."
                ),
            }

        observations.append(observation)
        self._append_observation(execution_messages, observation)

        return self._run_loop(
            execution_messages=execution_messages,
            tools=tools,
            available_tools=available_tools,
            observations=observations,
            final_response="",
            max_iterations=max_iterations,
            empty_content_limit=2,
            invalid_action_limit=2,
        )

    def _run_loop(
        self,
        execution_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        available_tools: dict[str, Callable[..., Any]],
        observations: list[dict[str, Any]],
        final_response: str,
        max_iterations: int,
        empty_content_limit: int = 2,
        invalid_action_limit: int = 2,
    ) -> ExecutionResult:
        """
        Shared LLM/tool reasoning loop used by ``execute`` and the
        post-HITL continuation. The HITL gate is implemented exactly
        once here. Every return path carries the full 6-field
        ExecutionResult shape.
        """
        consecutive_empty_content = 0
        consecutive_invalid_action = 0

        for step in range(max_iterations):
            print(
                f"Agent Runtime reasoning step "
                f"{step + 1}/{max_iterations}"
            )

            provider_response = self.provider.complete(
                messages=execution_messages,
                tools=tools,
            )

            raw_content = provider_response["content"]

            if not raw_content.strip():
                observation = {
                    "type": "empty_provider_content",
                    "error": "LLM provider returned empty content.",
                    "raw": "",
                }

                observations.append(observation)
                self._append_observation(
                    execution_messages,
                    observation,
                )

                consecutive_empty_content += 1
                consecutive_invalid_action = 0

                if consecutive_empty_content >= empty_content_limit:
                    return {
                        "status": "failed",
                        "messages": execution_messages,
                        "observations": observations,
                        "final_response": final_response,
                        "pending_action": None,
                        "human_request": None,
                    }

                execution_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "The previous provider response was empty. "
                            "Retry now and return exactly one JSON "
                            "runtime action."
                        ),
                    }
                )
                continue

            consecutive_empty_content = 0

            action = self._parse_action(raw_content)

            # -------------------------------------------------
            # Final response
            # -------------------------------------------------

            if action["type"] == "final_response":
                final_response = action["content"]

                execution_messages.append(
                    {
                        "role": "assistant",
                        "content": raw_content,
                    }
                )

                print()
                print("Agent Runtime finished execution.")

                return {
                    "status": "completed",
                    "messages": execution_messages,
                    "observations": observations,
                    "final_response": final_response,
                    "pending_action": None,
                    "human_request": None,
                }

            # -------------------------------------------------
            # Invalid LLM action
            # -------------------------------------------------

            if action["type"] == "invalid_action":
                observation = {
                    "type": "invalid_action",
                    "error": action["error"],
                    "raw": action["raw"],
                }

                observations.append(observation)
                self._append_observation(
                    execution_messages,
                    observation,
                )

                consecutive_invalid_action += 1
                consecutive_empty_content = 0

                if consecutive_invalid_action >= invalid_action_limit:
                    return {
                        "status": "failed",
                        "messages": execution_messages,
                        "observations": observations,
                        "final_response": final_response,
                        "pending_action": None,
                        "human_request": None,
                    }

                continue

            # -------------------------------------------------
            # Tool call
            # -------------------------------------------------

            tool_name = action["tool"]
            consecutive_invalid_action = 0
            consecutive_empty_content = 0

            if tool_name not in available_tools:
                observation = {
                    "type": "invalid_tool_call",
                    "tool": tool_name,
                    "arguments": action["arguments"],
                    "error": "Unknown tool.",
                    "available_tools": list(available_tools),
                }

                observations.append(observation)
                self._append_observation(
                    execution_messages,
                    observation,
                )

                continue

            # HITL gate: pause before execution if high_impact.
            if requires_human(tool_name):
                pending = {
                    "type": "tool_call",
                    "tool": tool_name,
                    "arguments": action["arguments"],
                }
                human_request = {
                    "type": "approval_required",
                    "reason": _HITL_REASON_BY_TOOL.get(
                        tool_name,
                        "This action has external or irreversible "
                        "side effects.",
                    ),
                    "message": _HITL_MESSAGE_BY_TOOL.get(
                        tool_name,
                        "Approve this action?",
                    ),
                    "action": pending,
                }

                return {
                    "status": "awaiting_human",
                    "messages": execution_messages,
                    "observations": observations,
                    "final_response": "",
                    "pending_action": pending,
                    "human_request": human_request,
                }

            execution_messages.append(
                {
                    "role": "assistant",
                    "content": raw_content,
                }
            )

            observation = self._execute_tool(
                tool_name=tool_name,
                tool_args=action["arguments"],
                tool_functions=available_tools,
            )

            observations.append(observation)
            self._append_observation(execution_messages, observation)

            if observation["type"] == "tool_error":
                self._append_observation(
                    execution_messages,
                    {
                        "type": "tool_error_continue",
                        "tool": tool_name,
                        "error": "The last tool call failed.",
                    },
                )
                continue

        print()
        print(
            "Agent Runtime reached the maximum "
            "number of reasoning iterations."
        )

        return {
            "status": "max_iterations",
            "messages": execution_messages,
            "observations": observations,
            "final_response": final_response,
            "pending_action": None,
            "human_request": None,
        }

    def _build_tool_contract(
        self,
        tools: list[dict[str, Any]],
        tool_functions: dict[str, Callable[..., Any]],
    ) -> dict[str, Callable[..., Any]]:
        """
        Build the Runtime's executable tool contract.

        A tool is executable only when:
        - its schema exists
        - its Python implementation exists
        """

        schema_names = {
            tool.get("function", {}).get("name")
            for tool in tools
        }

        return {
            name: function
            for name, function in tool_functions.items()
            if name in schema_names
        }

    def _extract_json_object(self, content: str) -> str:
        trimmed = content.strip()

        if trimmed.startswith("```"):
            lines = trimmed.splitlines()
            if lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            trimmed = "\n".join(lines).strip()

        first_open = trimmed.find("{")

        if first_open < 0:
            return trimmed

        start = first_open
        depth = 0
        in_string = False
        escape = False

        for index in range(start, len(trimmed)):
            char = trimmed[index]

            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return trimmed[start : index + 1]

        return trimmed[start:]

    def _parse_action(
        self,
        content: str,
    ) -> LLMAction:
        """
        Convert raw LLM output into the Runtime Action protocol.
        """

        candidate = self._extract_json_object(content)

        try:
            data = json.loads(candidate)

        except json.JSONDecodeError:
            return {
                "type": "invalid_action",
                "error": (
                    "LLM response is not valid JSON after "
                    "extracting the first JSON object."
                ),
                "raw": content,
            }

        if not isinstance(data, dict):
            return {
                "type": "invalid_action",
                "error": (
                    "LLM action must be "
                    "a JSON object."
                ),
                "raw": content,
            }

        action_type = data.get("type")

        # -----------------------------------------------------
        # Final response
        # -----------------------------------------------------

        if action_type == "final_response":
            response_content = data.get(
                "content"
            )

            if not isinstance(
                response_content,
                str,
            ):
                return {
                    "type": "invalid_action",
                    "error": (
                        "final_response.content "
                        "must be a string."
                    ),
                    "raw": content,
                }

            return {
                "type": "final_response",
                "content": response_content,
            }

        # -----------------------------------------------------
        # Tool call
        # -----------------------------------------------------

        if action_type == "tool_call":
            tool_name = data.get("tool")
            arguments = data.get(
                "arguments",
                {},
            )

            if (
                not isinstance(
                    tool_name,
                    str,
                )
                or not tool_name
            ):
                return {
                    "type": "invalid_action",
                    "error": (
                        "tool_call.tool must be "
                        "a non-empty string."
                    ),
                    "raw": content,
                }

            if not isinstance(
                arguments,
                dict,
            ):
                return {
                    "type": "invalid_action",
                    "error": (
                        "tool_call.arguments "
                        "must be an object."
                    ),
                    "raw": content,
                }

            return {
                "type": "tool_call",
                "tool": tool_name,
                "arguments": arguments,
            }

        # -----------------------------------------------------
        # Unknown action
        # -----------------------------------------------------

        return {
            "type": "invalid_action",
            "error": (
                "Unknown action type. "
                "Expected 'tool_call' "
                "or 'final_response'."
            ),
            "raw": content,
        }

    def _append_observation(
        self,
        messages: list[dict[str, Any]],
        observation: dict[str, Any],
    ) -> None:
        """
        Feed a Runtime observation back into the LLM context.
        """

        messages.append(
            {
                "role": "user",
                "content": (
                    "Runtime observation:\n"
                    + json.dumps(
                        observation,
                        ensure_ascii=False,
                        default=str,
                    )
                ),
            }
        )

        print(
            "Runtime observation:"
        )
        print(observation)

    def _execute_tool(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        tool_functions: dict[str, Callable[..., Any]],
    ) -> dict[str, Any]:
        """
        Execute a validated tool call.
        """

        print(
            "Agent Runtime requested tool: "
            f"{tool_name}({tool_args})"
        )

        tool = tool_functions.get(
            tool_name
        )

        if tool is None:
            return {
                "type": "tool_error",
                "tool": tool_name,
                "error": (
                    "Tool implementation "
                    "is not available."
                ),
            }

        try:
            result = tool(
                **tool_args
            )

        except Exception as exc:
            observation = {
                "type": "tool_error",
                "tool": tool_name,
                "arguments": tool_args,
                "error": str(exc),
            }

            print("Tool error:")
            print(observation)

            return observation

        if isinstance(
            result,
            dict,
        ) and "error" in result:
            observation = {
                "type": "tool_error",
                "tool": tool_name,
                "arguments": tool_args,
                "error": str(result["error"]),
            }

            print("Tool error:")
            print(observation)

            return observation

        observation = {
            "type": "tool_result",
            "tool": tool_name,
            "arguments": tool_args,
            "data": result,
        }

        print("Tool result:")
        print(result)

        return observation