import os

import psycopg2


def search_employee(employee_id):
    database_url = os.getenv("DATABASE_URL")

    connection = psycopg2.connect(database_url)

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT employee_id, name, department, position
        FROM employees
        WHERE employee_id = %s
        """,
        (employee_id,),
    )

    row = cursor.fetchone()

    cursor.close()
    connection.close()

    if row is None:
        return {
            "error": "Employee not found"
        }

    return {
        "employee_id": row[0],
        "name": row[1],
        "department": row[2],
        "position": row[3],
    }


def search_employee_by_name(name):
    if name is None or not isinstance(name, str) or not name.strip():
        return {"error": "Employee name is empty."}

    trimmed_name = name.strip()

    try:
        database_url = os.getenv("DATABASE_URL")

        connection = psycopg2.connect(database_url)
    except psycopg2.Error as exc:
        return {
            "error": f"Database error while searching employee: {exc}"
        }

    cursor = connection.cursor()

    try:
        cursor.execute(
            """
            SELECT employee_id, name, department, position
            FROM employees
            WHERE lower(name) = lower(%s)
            ORDER BY employee_id
            LIMIT 2
            """,
            (trimmed_name,),
        )

        rows = cursor.fetchall()

        cursor.close()
        connection.close()
    except psycopg2.Error as exc:
        cursor.close()
        connection.close()
        return {
            "error": f"Database error while searching employee: {exc}"
        }

    if not rows:
        return {
            "error": f"Employee '{trimmed_name}' not found."
        }

    if len(rows) == 1:
        row = rows[0]
        return {
            "employee_id": row[0],
            "name": row[1],
            "department": row[2],
            "position": row[3],
        }

    candidates = [
        {
            "employee_id": row[0],
            "name": row[1],
            "department": row[2],
            "position": row[3],
        }
        for row in rows
    ]

    return {
        "error": f"Ambiguous employee name '{trimmed_name}'.",
        "candidates": candidates,
    }