import json
import re
import unittest

from app.agent.planning_agent import (
    _CLOSE_PROJECT_GOAL_RE,
    _build_agent_result,
)


def _state(goal: str, status: str = "completed") -> dict:
    return {
        "goal": goal,
        "context": {"constraints": [], "entities": {}},
        "messages": [],
        "observations": [],
        "plan": None,
        "pending_action": None,
        "status": status,
        "result": None,
    }


def _execution_result(observations, status="completed", final_response=""):
    return {
        "status": status,
        "messages": [],
        "observations": observations,
        "final_response": final_response,
        "pending_action": None,
        "human_request": None,
    }


def _tool_result(tool: str, data, arguments=None):
    return {
        "type": "tool_result",
        "tool": tool,
        "arguments": arguments or {},
        "data": data,
    }


class Layer3PlanningFixedMappingTest(unittest.TestCase):
    def test_project_not_found_maps_to_standard_error(self):
        state = _state("Close all tasks for P003")
        observations = [
            _tool_result(
                "list_projects",
                [{"id": 1, "project_id": "P001", "name": "Alpha Project"}],
            ),
            {
                "type": "invalid_action",
                "error": "Project 'P003' not found.",
                "raw": "Project 'P003' not found.",
            },
        ]
        result = _build_agent_result(state, _execution_result(observations))

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["result"]["type"], "work_plan")
        self.assertEqual(result["result"]["data"], {"error": "Project 'P003' not found."})

    def test_project_exists_but_no_tasks_maps_to_no_tasks_error(self):
        state = _state("Close all tasks for P001")
        observations = [
            _tool_result(
                "list_projects",
                [{"id": 1, "project_id": "P001", "name": "Alpha Project"}],
            ),
            _tool_result(
                "list_tasks",
                [],
                arguments={"project_id": "P001"},
            ),
        ]
        result = _build_agent_result(state, _execution_result(observations))

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["result"]["type"], "work_plan")
        self.assertEqual(result["result"]["data"], {"error": "No tasks to close."})

    def test_project_exists_with_tasks_does_not_map_to_no_tasks_error(self):
        state = _state("Close all tasks for P001")
        observations = [
            _tool_result(
                "list_projects",
                [{"id": 1, "project_id": "P001", "name": "Alpha Project"}],
            ),
            _tool_result(
                "list_tasks",
                [
                    {
                        "id": 10,
                        "task_id": "T001",
                        "project_id": "P001",
                        "title": "Demo",
                        "status": "open",
                    }
                ],
                arguments={"project_id": "P001"},
            ),
        ]
        result = _build_agent_result(state, _execution_result(observations))

        data = result["result"].get("data", {})
        self.assertNotEqual(data.get("error"), "No tasks to close.")

    def test_not_found_text_does_not_override_structured_project_existence(self):
        state = _state("Close all tasks for P001")
        observations = [
            _tool_result(
                "list_projects",
                [{"id": 1, "project_id": "P001", "name": "Alpha Project"}],
            ),
            {
                "type": "invalid_action",
                "error": "Project 'P001' not found.",
                "raw": "Project 'P001' not found.",
            },
            _tool_result(
                "list_tasks",
                [],
                arguments={"project_id": "P001"},
            ),
        ]
        result = _build_agent_result(state, _execution_result(observations))

        data = result["result"].get("data", {})
        self.assertNotEqual(
            data.get("error"),
            "Project 'P001' not found.",
        )

    def test_other_project_task_results_do_not_override_target_project(self):
        state = _state("Close all tasks for P001")
        observations = [
            _tool_result(
                "list_projects",
                [{"id": 1, "project_id": "P001", "name": "Alpha Project"}],
            ),
            _tool_result(
                "list_tasks",
                [],
                arguments={"project_id": "P099"},
            ),
        ]
        result = _build_agent_result(state, _execution_result(observations))

        data = result["result"].get("data", {})
        self.assertNotEqual(data.get("error"), "No tasks to close.")
        self.assertNotEqual(
            data.get("error"),
            "Project 'P001' not found.",
        )

    def test_target_project_task_query_failure_is_not_treated_as_empty_list(self):
        state = _state("Close all tasks for P001")
        observations = [
            _tool_result(
                "list_projects",
                [{"id": 1, "project_id": "P001", "name": "Alpha Project"}],
            ),
            _tool_result(
                "list_tasks",
                {"error": "Failed to list tasks: DB timeout"},
                arguments={"project_id": "P001"},
            ),
        ]
        result = _build_agent_result(state, _execution_result(observations))

        data = result["result"].get("data", {})
        self.assertNotEqual(data.get("error"), "No tasks to close.")
        self.assertNotEqual(
            data.get("error"),
            "Project 'P001' not found.",
        )

    def test_employee_not_found_maps_to_standard_error_and_no_fake_participant(self):
        state = _state("Schedule a project progress meeting with Zed")
        observations = [
            _tool_result(
                "search_employee_by_name",
                {"error": "Employee 'Zed' not found."},
            ),
        ]
        result = _build_agent_result(state, _execution_result(observations))

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["result"]["type"], "work_plan")
        self.assertEqual(result["result"]["data"]["error"], "Employee 'Zed' not found.")
        self.assertNotIn("participants", result["result"]["data"])

    def test_employee_ambiguous_maps_to_standard_error_and_no_candidate_selection(self):
        state = _state("Schedule a project progress meeting with Alice")
        observations = [
            _tool_result(
                "search_employee_by_name",
                {
                    "error": (
                        "Employee name 'Alice' is ambiguous. "
                        "Please confirm the exact employee or choose from: "
                        "E011 (Alice Chen), E012 (Alice Wu)."
                    )
                },
            ),
        ]
        result = _build_agent_result(state, _execution_result(observations))

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["result"]["type"], "work_plan")
        self.assertEqual(
            result["result"]["data"]["error"],
            (
                "Employee name 'Alice' is ambiguous. "
                "Please confirm the exact employee or choose from: "
                "E011 (Alice Chen), E012 (Alice Wu)."
            ),
        )
        self.assertNotIn("participants", result["result"]["data"])

    def test_valid_employee_lookup_allows_verified_employee_id_not_name(self):
        state = _state("Schedule a project progress meeting with E001")
        observations = [
            _tool_result(
                "search_employee_by_name",
                {
                    "employee_id": "E001",
                    "name": "Alice",
                    "department": "Platform",
                },
            ),
        ]
        final_response = json.dumps(
            {
                "project_id": "P001",
                "project_name": "Alpha Project",
                "meeting_title": "Project Progress Meeting",
                "participants": ["E001"],
                "reason": "Progress update",
            }
        )
        result = _build_agent_result(
            state,
            _execution_result(observations, status="completed", final_response=final_response),
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["result"]["type"], "work_plan")
        self.assertEqual(result["result"]["data"]["participants"], ["E001"])

    def test_short_close_project_phrase_is_recognized_as_close_project_intent(self):
        self.assertIsNotNone(_CLOSE_PROJECT_GOAL_RE.search("Close P001."))
        self.assertIsNotNone(_CLOSE_PROJECT_GOAL_RE.search("Close all tasks for P001."))

    def test_non_project_close_phrase_is_not_recognized_as_close_project_intent(self):
        self.assertIsNone(_CLOSE_PROJECT_GOAL_RE.search("Close ticket T0001."))
        self.assertIsNone(_CLOSE_PROJECT_GOAL_RE.search("Close the open ticket."))


if __name__ == "__main__":
    unittest.main()
