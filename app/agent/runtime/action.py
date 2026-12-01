from typing import Any, Literal, TypedDict


class ToolCallAction(TypedDict):
    type: Literal["tool_call"]
    tool: str
    arguments: dict[str, Any]


class FinalResponseAction(TypedDict):
    type: Literal["final_response"]
    content: str


class InvalidAction(TypedDict):
    type: Literal["invalid_action"]
    error: str
    raw: str


LLMAction = ToolCallAction | FinalResponseAction | InvalidAction