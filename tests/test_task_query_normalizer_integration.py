import os

import pytest

from app.agent.goal import normalize_goal


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_TASK_QUERY_LLM_INTEGRATION") != "1",
        reason="set RUN_TASK_QUERY_LLM_INTEGRATION=1 to call the live Normalizer",
    ),
]


@pytest.mark.parametrize(
    "user_request,expected_status_requested,expected_status",
    [
        ("List pending tasks for project P001", True, "pending"),
        ("List completed tasks for project P001", True, "completed"),
        ("List tasks for project P001 with a status I can't remember", True, None),
        ("List tasks", False, None),
    ],
)
def test_live_normalizer_preserves_task_list_filters(
    user_request, expected_status_requested, expected_status
):
    normalized = normalize_goal(user_request)

    assert normalized["status"] == "success"
    assert normalized["intent"] == "task"
    assert normalized["capability"] == "task.list"

    entities = normalized["entities"]
    assert entities["status_filter_requested"] is expected_status_requested
    assert entities["status"] == expected_status

    if user_request == "List tasks":
        assert entities["project_id"] is None
    else:
        assert entities["project_id"] == "P001"
