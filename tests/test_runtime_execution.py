"""
Offline unit tests for the Agent execution Runtime.

These tests do not touch the network. They drive
``AgentRuntime.execute`` through a ``FakeProvider`` whose
``complete`` method returns a scripted sequence of raw LLM
payloads (strings), and inspect the resulting ``ExecutionResult``
as well as the Runtime's internal helpers
(``_parse_action`` / ``_build_tool_contract``).

Run with:
    .venv/bin/python -m pytest tests/test_runtime_execution.py -v
"""

import json
import unittest

from app.agent.runtime.execution import AgentRuntime
from app.agent.runtime.provider import GroqProvider, LLMProvider  # noqa: F401


def _tool(name: str) -> dict:
    """Build one OpenAI-style tool schema."""
    return {"function": {"name": name, "parameters": {}}}


class FakeProvider:
    """
    Stub LLM provider.

    ``self.response_queue`` is consumed one item per call; the last
    item is reused forever once the queue is exhausted.
    """

    def __init__(self, responses):
        if not responses:
            raise ValueError("responses must be non-empty")
        self.response_queue = list(responses)
        self.calls = 0

    def complete(self, messages, tools):
        self.calls += 1
        if len(self.response_queue) > 1:
            content = self.response_queue.pop(0)
        else:
            content = self.response_queue[0]
        return {"content": content}

    def complete_json(self, messages):
        return {"content": "{}"}


def _ok_tool(**kwargs):
    return {"ok": True}


def _raise_tool(**kwargs):
    raise RuntimeError("boom")


class TestExecution(unittest.TestCase):
    def test_final_response_completes(self):
        provider = FakeProvider(
            [json.dumps({"type": "final_response", "content": "done"})]
        )
        runtime = AgentRuntime(provider=provider)
        result = runtime.execute(
            messages=[{"role": "user", "content": "hi"}],
            tools=[_tool("add")],
            tool_functions={"add": _ok_tool},
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "done")

    def test_tool_error_then_final_completes(self):
        provider = FakeProvider(
            [
                json.dumps(
                    {"type": "tool_call", "tool": "add", "arguments": {}}
                ),
                json.dumps({"type": "final_response", "content": "ok"}),
            ]
        )
        runtime = AgentRuntime(provider=provider)
        result = runtime.execute(
            messages=[{"role": "user", "content": "hi"}],
            tools=[_tool("add")],
            tool_functions={"add": _raise_tool},
        )
        # One tool_error should NOT immediately fail.
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "ok")

    def test_repeated_tool_error_stops_at_max_iterations(self):
        provider = FakeProvider(
            [
                json.dumps(
                    {"type": "tool_call", "tool": "add", "arguments": {}}
                )
            ]
        )
        runtime = AgentRuntime(provider=provider)
        result = runtime.execute(
            messages=[{"role": "user", "content": "hi"}],
            tools=[_tool("add")],
            tool_functions={"add": _raise_tool},
            max_iterations=5,
        )
        # Tool errors are observations fed back to the LLM, not immediate
        # failures; execution stops only when the iteration limit is reached.
        self.assertEqual(result["status"], "max_iterations")

    def test_invalid_action_then_final_completes(self):
        provider = FakeProvider(
            [
                "this is not json",
                json.dumps({"type": "final_response", "content": "ok"}),
            ]
        )
        runtime = AgentRuntime(provider=provider)
        result = runtime.execute(
            messages=[{"role": "user", "content": "hi"}],
            tools=[_tool("add")],
            tool_functions={"add": _ok_tool},
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "ok")

    def test_max_iterations(self):
        provider = FakeProvider(
            [
                json.dumps(
                    {"type": "tool_call", "tool": "add", "arguments": {}}
                )
            ]
        )
        runtime = AgentRuntime(provider=provider)
        # A successful tool_call records a tool_result observation and
        # continues until the configured iteration limit is reached.
        result = runtime.execute(
            messages=[{"role": "user", "content": "hi"}],
            tools=[_tool("add")],
            tool_functions={"add": _ok_tool},
            max_iterations=2,
        )
        self.assertEqual(result["status"], "max_iterations")


class TestParseAction(unittest.TestCase):
    def setUp(self):
        self.runtime = AgentRuntime(provider=FakeProvider(["{}"]))

    def test_invalid_json(self):
        action = self.runtime._parse_action("not json {")
        self.assertEqual(action["type"], "invalid_action")

    def test_non_dict(self):
        action = self.runtime._parse_action("[1, 2, 3]")
        self.assertEqual(action["type"], "invalid_action")

    def test_final_response_content_not_str(self):
        action = self.runtime._parse_action(
            json.dumps({"type": "final_response", "content": 123})
        )
        self.assertEqual(action["type"], "invalid_action")

    def test_unknown_type(self):
        action = self.runtime._parse_action(
            json.dumps({"type": "wat"})
        )
        self.assertEqual(action["type"], "invalid_action")

    def test_valid_tool_call(self):
        action = self.runtime._parse_action(
            json.dumps(
                {"type": "tool_call", "tool": "add", "arguments": {"a": 1}}
            )
        )
        self.assertEqual(action["type"], "tool_call")
        self.assertEqual(action["tool"], "add")

    def test_valid_final_response(self):
        action = self.runtime._parse_action(
            json.dumps({"type": "final_response", "content": "hi"})
        )
        self.assertEqual(action["type"], "final_response")
        self.assertEqual(action["content"], "hi")


class TestBuildToolContract(unittest.TestCase):
    def setUp(self):
        self.runtime = AgentRuntime(provider=FakeProvider(["{}"]))

    def test_schema_without_implementation_excluded(self):
        tools = [_tool("add"), _tool("missing_impl")]
        contract = self.runtime._build_tool_contract(
            tools=tools,
            tool_functions={"add": _ok_tool},
        )
        self.assertIn("add", contract)
        self.assertNotIn("missing_impl", contract)

    def test_no_none_key(self):
        tools = [{"function": {}}]  # name -> None
        contract = self.runtime._build_tool_contract(
            tools=tools,
            tool_functions={"add": _ok_tool},
        )
        self.assertNotIn(None, contract)


if __name__ == "__main__":
    unittest.main()
