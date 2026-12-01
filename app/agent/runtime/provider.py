import json
import os
from typing import Any, Protocol, TypedDict

import groq
from groq import Groq


MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


class LLMResponse(TypedDict):
    content: str


class LLMProvider(Protocol):
    """
    Provider -> Runtime contract.

    Runtime does not depend on a concrete LLM provider.
    """

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        ...

    def complete_json(
        self,
        messages: list[dict[str, Any]],
    ) -> LLMResponse:
        ...


class GroqProvider:
    """
    Groq implementation of the generic LLMProvider contract.

    Important:
    The Runtime does NOT use Groq's native tool-calling protocol.

    Instead, the model returns the Runtime's own JSON action protocol.
    This prevents the Provider from deciding whether a tool call is
    valid before the Runtime gets a chance to validate it.
    """

    def __init__(
        self,
        client: Groq | None = None,
        model: str = MODEL,
    ):
        self.client = client or Groq()
        self.model = model

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        runtime_instruction = _build_runtime_instruction(tools)

        request_messages = list(messages)

        if (
            request_messages
            and request_messages[0].get("role") == "system"
        ):
            request_messages[0] = {
                "role": "system",
                "content": (
                    runtime_instruction
                    + "\n\n"
                    + request_messages[0].get("content", "")
                ),
            }
        else:
            request_messages.insert(
                0,
                {
                    "role": "system",
                    "content": runtime_instruction,
                },
            )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=request_messages,
        )

        return {
            "content": response.choices[0].message.content or "",
        }

    def complete_json(
        self,
        messages: list[dict[str, Any]],
    ) -> LLMResponse:
        """
        Request a structured JSON response without executing tools.

        Used by a SubAgent when it needs to generate its own structured
        business result after Runtime execution.
        """

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
        )

        return {
            "content": response.choices[0].message.content or "",
        }


def _build_runtime_instruction(
    tools: list[dict[str, Any]],
) -> str:
    tool_definitions = []

    for tool in tools:
        function = tool.get("function", {})

        tool_definitions.append(
            {
                "name": function.get("name"),
                "description": function.get(
                    "description",
                    "",
                ),
                "parameters": function.get(
                    "parameters",
                    {},
                ),
            }
        )

    return (
        "You are operating inside an Agent Execution Runtime.\n"
        "You must return exactly one JSON object and no other text.\n\n"
        "If you need to execute an available tool, return:\n"
        '{"type":"tool_call","tool":"TOOL_NAME","arguments":{}}\n\n'
        "If you have enough information and want to finish this "
        "runtime execution, return:\n"
        '{"type":"final_response","content":"..."}\n\n'
        "Do not invent tool names.\n"
        "Only these tools are available:\n"
        + json.dumps(
            tool_definitions,
            ensure_ascii=False,
        )
    )