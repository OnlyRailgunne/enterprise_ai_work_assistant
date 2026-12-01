from app.db import get_connection
from app.task_service import (
    TaskOperationError,
    cancel_task as service_cancel_task,
    create_task as service_create_task,
    get_task as service_get_task,
    get_task_with_version as service_get_task_with_version,
    list_tasks as service_list_tasks,
    restore_task as service_restore_task,
    update_task as service_update_task,
    complete_task as service_complete_task,
)


def _get_employee_db_id(employee_id):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id
                FROM employees
                WHERE employee_id = %s
                """,
                (employee_id,),
            )

            row = cursor.fetchone()

    if row is None:
        return None

    return row[0]


def _get_project_db_id(project_id):
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id
                FROM projects
                WHERE project_id = %s
                """,
                (project_id,),
            )

            row = cursor.fetchone()

    if row is None:
        return None

    return row[0]


def create_task(
    title,
    project_id,
    request_id,
    actor_id,
    session_id,
    description=None,
    priority="medium",
    employee_id=None,
    due_date=None,
):
    assignee_id = None
    if project_id is None:
        raise TaskOperationError(
            "invalid_input", "A project_id is required to create a task"
        )

    if employee_id is not None:
        assignee_id = _get_employee_db_id(employee_id)

        if assignee_id is None:
            raise TaskOperationError("employee_not_found", "Employee not found")

    project_db_id = _get_project_db_id(project_id)

    if project_db_id is None:
        raise TaskOperationError("project_not_found", "Project not found")

    return service_create_task(
        title=title,
        request_id=request_id,
        actor_id=actor_id,
        session_id=session_id,
        description=description,
        priority=priority,
        assignee_id=assignee_id,
        project_id=project_db_id,
        due_date=due_date,
    )


def get_task(task_id):
    task = service_get_task(task_id)

    if task is None:
        return {
            "error": "Task not found",
        }

    return task


def get_task_with_version(task_id):
    task = service_get_task_with_version(task_id)
    if task is None:
        return {"error": "Task not found"}
    return task


def list_tasks(
    employee_id=None,
    project_id=None,
    status=None,
):
    assignee_id = None
    project_db_id = None

    if employee_id is not None:
        assignee_id = _get_employee_db_id(employee_id)

        if assignee_id is None:
            return {
                "error": "Employee not found",
            }

    if project_id is not None:
        project_db_id = _get_project_db_id(project_id)

        if project_db_id is None:
            return {
                "error": "Project not found",
            }

    max_retries = 2

    for attempt in range(max_retries + 1):
        try:
            return service_list_tasks(
                assignee_id=assignee_id,
                project_id=project_db_id,
                status=status,
            )

        except Exception as error:
            error_message = str(error).lower()
        
            retryable = (
                "connection" in error_message
                or "timeout" in error_message
            )
        
            if not retryable:
                return {
                    "error": f"Failed to list tasks: {error}",
                }
        
            print(
                f"list_tasks failed "
                f"(attempt {attempt + 1}/{max_retries + 1})"
            )
        
            if attempt == max_retries:
                return {
                    "error": f"Failed to list tasks: {error}",
                }


def update_task(
    task_id,
    changes,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
):
    if not isinstance(changes, dict):
        raise TaskOperationError("invalid_input", "changes must be an object")

    approval_snapshot_changes = (
        dict(changes) if approval_id is not None else None
    )
    normalized_changes = dict(changes)
    if "employee_id" in normalized_changes:
        if "assignee_id" in normalized_changes:
            raise TaskOperationError(
                "invalid_input",
                "use either employee_id or assignee_id, not both",
            )
        employee_id = normalized_changes.pop("employee_id")
        if employee_id is None:
            normalized_changes["assignee_id"] = None
        else:
            assignee_id = _get_employee_db_id(employee_id)
            if assignee_id is None:
                raise TaskOperationError(
                    "employee_not_found", "Employee not found"
                )
            normalized_changes["assignee_id"] = assignee_id

    if "project_id" in normalized_changes:
        project_id = normalized_changes["project_id"]
        if project_id is None:
            raise TaskOperationError(
                "invalid_input", "project_id cannot be cleared"
            )
        project_db_id = _get_project_db_id(project_id)
        if project_db_id is None:
            raise TaskOperationError("project_not_found", "Project not found")
        normalized_changes["project_id"] = project_db_id

    return service_update_task(
        task_id=task_id,
        changes=normalized_changes,
        expected_version=expected_version,
        request_id=request_id,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_id,
        execution_token=execution_token,
        approver_id=approver_id,
        approval_snapshot_changes=approval_snapshot_changes,
    )


def complete_task(
    task_id,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
):
    return service_complete_task(
        task_id,
        expected_version=expected_version,
        request_id=request_id,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_id,
        execution_token=execution_token,
        approver_id=approver_id,
    )


def cancel_task(
    task_id,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
):
    return service_cancel_task(
        task_id,
        expected_version=expected_version,
        request_id=request_id,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_id,
        execution_token=execution_token,
        approver_id=approver_id,
    )


def restore_task(
    task_id,
    expected_version,
    request_id,
    actor_id,
    session_id,
    approval_id=None,
    execution_token=None,
    approver_id=None,
):
    return service_restore_task(
        task_id,
        expected_version=expected_version,
        request_id=request_id,
        actor_id=actor_id,
        session_id=session_id,
        approval_id=approval_id,
        execution_token=execution_token,
        approver_id=approver_id,
    )