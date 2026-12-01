import os
from typing import Any


_LOCAL_ENVIRONMENTS = frozenset({"development", "test"})


def _configured_dev_actor(variable: str, default: str) -> dict[str, Any] | None:
    environment = os.getenv("APP_ENV", "production").strip().lower()
    if environment not in _LOCAL_ENVIRONMENTS:
        return None
    actor_id = os.getenv(variable, default).strip()
    if not actor_id:
        return None
    return {"actor_id": actor_id, "roles": ["platform_admin"]}


def task_requester_context() -> dict[str, Any] | None:
    """Return a trusted development identity; production has no auth provider."""
    return _configured_dev_actor(
        "TASK_DEV_REQUESTER_ID",
        "local-task-requester",
    )


def task_approver_context() -> dict[str, Any] | None:
    """Use a distinct local approver identity until real auth is integrated."""
    return _configured_dev_actor(
        "TASK_DEV_APPROVER_ID",
        "local-task-approver",
    )
