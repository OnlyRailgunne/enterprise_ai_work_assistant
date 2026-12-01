import io
import json
import sys
import unittest
from contextlib import redirect_stdout

from app.agent.runtime.execution import AgentRuntime


def _tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "stub",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    }


class FakeProvider:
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


def _run(runtime, tools, tool_functions, max_iterations, empty_content_limit=None):
    with redirect_stdout(io.StringIO()):
        if empty_content_limit is None:
            return runtime.execute(
                messages=[{"role": "user", "content": "hi"}],
                tools=tools,
                tool_functions=tool_functions,
                max_iterations=max_iterations,
            )
        return runtime.execute(
            messages=[{"role": "user", "content": "hi"}],
            tools=tools,
            tool_functions=tool_functions,
            max_iterations=max_iterations,
            empty_content_limit=empty_content_limit,
        )


class Layer2RuntimeProviderBoundaryTest(unittest.TestCase):
    def test_normal_final_response(self):
        provider = FakeProvider(
            [json.dumps({"type": "final_response", "content": "done"})]
        )
        runtime = AgentRuntime(provider=provider)

        result = _run(runtime, [_tool("add")], {"add": _ok_tool}, max_iterations=4)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "done")
        self.assertNotIn(
            "empty_provider_content",
            [obs["type"] for obs in result["observations"]],
        )

    def test_normal_tool_call_then_final(self):
        provider = FakeProvider(
            [
                json.dumps(
                    {"type": "tool_call", "tool": "add", "arguments": {}}
                ),
                json.dumps({"type": "final_response", "content": "ok"}),
            ]
        )
        runtime = AgentRuntime(provider=provider)

        result = _run(runtime, [_tool("add")], {"add": _ok_tool}, max_iterations=4)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "ok")
        self.assertEqual(
            [obs["type"] for obs in result["observations"]],
            ["tool_result"],
        )
        self.assertEqual(provider.calls, 2)

    def test_first_empty_content_does_not_fail(self):
        provider = FakeProvider(
            [
                "",
                json.dumps({"type": "final_response", "content": "ok"}),
            ]
        )
        runtime = AgentRuntime(provider=provider)

        result = _run(runtime, [_tool("add")], {"add": _ok_tool}, max_iterations=4)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "ok")
        self.assertEqual(
            [obs["type"] for obs in result["observations"]],
            ["empty_provider_content"],
        )
        self.assertEqual(provider.calls, 2)

    def test_two_consecutive_empty_content_fails(self):
        provider = FakeProvider([""])
        runtime = AgentRuntime(provider=provider)

        result = _run(runtime, [_tool("add")], {"add": _ok_tool}, max_iterations=4)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["final_response"], "")
        self.assertEqual(
            [obs["type"] for obs in result["observations"]],
            ["empty_provider_content", "empty_provider_content"],
        )

    def test_first_invalid_json_does_not_fail(self):
        provider = FakeProvider(
            [
                "this is not json",
                json.dumps({"type": "final_response", "content": "ok"}),
            ]
        )
        runtime = AgentRuntime(provider=provider)

        result = _run(runtime, [_tool("add")], {"add": _ok_tool}, max_iterations=4)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "ok")
        self.assertEqual(
            [obs["type"] for obs in result["observations"]],
            ["invalid_action"],
        )

    def test_two_consecutive_invalid_json_fails(self):
        provider = FakeProvider(["this is not json"])
        runtime = AgentRuntime(provider=provider)

        result = _run(runtime, [_tool("add")], {"add": _ok_tool}, max_iterations=4)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["final_response"], "")
        self.assertEqual(
            [obs["type"] for obs in result["observations"]],
            ["invalid_action", "invalid_action"],
        )

    def test_alternating_empty_and_invalid_does_not_fail_on_total_observation_count(self):
        provider = FakeProvider(
            [
                "",
                "this is not json",
                json.dumps({"type": "final_response", "content": "ok"}),
            ]
        )
        runtime = AgentRuntime(provider=provider)

        result = _run(runtime, [_tool("add")], {"add": _ok_tool}, max_iterations=4)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "ok")
        self.assertEqual(
            [obs["type"] for obs in result["observations"]],
            ["empty_provider_content", "invalid_action"],
        )

    def test_execute_can_control_empty_content_limit(self):
        provider = FakeProvider(
            [
                "",
                json.dumps({"type": "final_response", "content": "ok"}),
            ]
        )
        runtime = AgentRuntime(provider=provider)

        result = _run(
            runtime,
            [_tool("add")],
            {"add": _ok_tool},
            max_iterations=4,
            empty_content_limit=1,
        )

        self.assertEqual(result["status"], "failed")
        self.assertEqual(
            [obs["type"] for obs in result["observations"]],
            ["empty_provider_content"],
        )

    def test_execute_can_allow_more_empty_content_before_failure(self):
        provider = FakeProvider(
            [
                "",
                "",
                json.dumps({"type": "final_response", "content": "ok"}),
            ]
        )
        runtime = AgentRuntime(provider=provider)

        result = _run(
            runtime,
            [_tool("add")],
            {"add": _ok_tool},
            max_iterations=4,
            empty_content_limit=3,
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_response"], "ok")
        self.assertEqual(
            [obs["type"] for obs in result["observations"]],
            ["empty_provider_content", "empty_provider_content"],
        )


if __name__ == "__main__":
    unittest.main()
