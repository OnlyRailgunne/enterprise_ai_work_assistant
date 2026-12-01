import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.tools.employee as employee_module
from app.agent.runtime.execution import AgentRuntime
from app.tools.employee import search_employee_by_name
from app.tools.employee import psycopg2 as _phase1_psycopg2


class FakeCursor:
    def __init__(self, rows=None, execute_error=None):
        self._rows = rows or []
        self._execute_error = execute_error
        self.closed = False
        self.executed = []

    def execute(self, query, params=None):
        self.executed.append((query, params))
        if self._execute_error is not None:
            raise self._execute_error

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def close(self):
        pass


def _install_fake_employee_db(rows=None, execute_error=None):
    cursor = FakeCursor(rows=rows, execute_error=execute_error)
    connection = FakeConnection(cursor)
    employee_module.psycopg2.connect = lambda _db_url: connection
    return connection


class _Phase1DbError(_phase1_psycopg2.Error):
    pass


class EmployeeContractTest(unittest.TestCase):
    def setUp(self):
        self.original_connect = employee_module.psycopg2.connect
        self.original_env = os.environ.get("DATABASE_URL")
        os.environ["DATABASE_URL"] = "postgresql://phase1-deterministic"

    def tearDown(self):
        employee_module.psycopg2.connect = self.original_connect
        if self.original_env is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = self.original_env

    def test_alice_returns_employee_id_and_name(self):
        _install_fake_employee_db(
            rows=[("E001", "Alice", "Engineering", "Software Engineer")]
        )

        result = search_employee_by_name("Alice")

        self.assertEqual(result["employee_id"], "E001")
        self.assertEqual(result["name"], "Alice")

    def test_missing_employee_returns_not_found(self):
        _install_fake_employee_db(rows=[])

        self.assertEqual(
            search_employee_by_name("Z"),
            {"error": "Employee 'Z' not found."},
        )

    def test_blank_name_returns_empty_error_without_database(self):
        def _must_not_connect(_db_url):
            raise AssertionError("Blank name must not open a database connection.")

        employee_module.psycopg2.connect = _must_not_connect

        self.assertEqual(
            search_employee_by_name("   "),
            {"error": "Employee name is empty."},
        )

    def test_ambiguous_name_returns_candidates_without_picking(self):
        _install_fake_employee_db(
            rows=[
                ("E004", "Dave", "Sales", "Account Manager"),
                ("E005", "Dave", "Sales", "Account Executive"),
            ]
        )

        result = search_employee_by_name("Dave")

        self.assertEqual(result["error"], "Ambiguous employee name 'Dave'.")
        self.assertEqual(
            [item["employee_id"] for item in result["candidates"]],
            ["E004", "E005"],
        )
        self.assertNotIn("employee_id", result)
        self.assertNotIn("name", result)

    def test_database_error_returns_error_payload_instead_of_raising(self):
        _install_fake_employee_db(rows=[], execute_error=_Phase1DbError("boom-db"))

        result = search_employee_by_name("Alice")

        self.assertIn("Database error while searching employee", result["error"])


class RuntimeParseContractTest(unittest.TestCase):
    def setUp(self):
        class _NoopProvider:
            def complete(self, messages, tools):
                raise AssertionError("Phase1 parse tests must not call provider.")

        self.runtime = AgentRuntime(provider=_NoopProvider())

    def test_plain_json(self):
        action = self.runtime._parse_action(
            '{"type":"final_response","content":"abc"}'
        )

        self.assertEqual(action, {"type": "final_response", "content": "abc"})

    def test_fenced_json(self):
        action = self.runtime._parse_action(
            "```json\n"
            '{"type":"final_response","content":"abc"}\n'
            "```"
        )

        self.assertEqual(action, {"type": "final_response", "content": "abc"})

    def test_noisy_json(self):
        action = self.runtime._parse_action(
            'Okay. {"type":"final_response","content":"abc"} Hope this helps.'
        )

        self.assertEqual(action, {"type": "final_response", "content": "abc"})

    def test_nested_json_string_content(self):
        payload = (
            '{"type":"final_response",'
            '"content":"{\\"project_id\\":\\"P001\\",'
            '\\\"participants\\\":[\\"E001\\\"]}"}'
        )

        action = self.runtime._parse_action(payload)

        self.assertEqual(action["type"], "final_response")
        self.assertEqual(
            action["content"],
            '{"project_id":"P001","participants":["E001"]}',
        )


if __name__ == "__main__":
    unittest.main()
