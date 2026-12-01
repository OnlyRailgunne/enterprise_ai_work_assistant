"""Phase 3 tests: PostgresSaver checkpoint persistence.

Validates:
1. Basic graph execution stores a checkpoint in PostgreSQL.
2. Cross-process interrupt + resume (subprocess does interrupt, parent
   resumes with the same thread_id).
3. Simulated restart: close app, recreate, resume from checkpoint.
4. setup() idempotency.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import uuid

import psycopg
import pytest

from app import db as app_db


# ============================================================================
# DB / table probes
# ============================================================================

def _pg_reachable() -> bool:
    try:
        with app_db.get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone() is not None
    except Exception:
        return False


# Only run when PostgreSQL is reachable (same gate as other PG tests).
# Each test calls saver.setup() for tables (idempotent).
pytestmark = pytest.mark.skipif(
    not _pg_reachable(),
    reason="PostgreSQL not reachable.",
)


def _db_url() -> str:
    return app_db.DATABASE_URL


# ============================================================================
# Helpers
# ============================================================================

def _fresh_thread_id() -> str:
    return str(uuid.uuid4())


# ============================================================================
# Test 1: Basic graph invoke — checkpoint persisted to PG
# ============================================================================

def test_basic_invoke_stores_checkpoint():
    """Run a minimal StateGraph with PostgresSaver and verify the
    checkpoint was persisted to PostgreSQL's `checkpoints` table."""
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.graph import END, START, StateGraph
    from typing import TypedDict

    conn = psycopg.connect(
        _db_url(), autocommit=True, row_factory=dict_row, prepare_threshold=0
    )
    thread_id = _fresh_thread_id()
    try:
        saver = PostgresSaver(conn)
        saver.setup()

        class MinimalState(TypedDict):
            value: str

        def node_a(state):
            return {"value": "hello"}

        builder = StateGraph(MinimalState)
        builder.add_node("a", node_a)
        builder.add_edge(START, "a")
        builder.add_edge("a", END)
        g = builder.compile(checkpointer=saver)

        # Invoke — triggers saver.put() internally
        result = g.invoke({"value": ""}, {"configurable": {"thread_id": thread_id}})
        assert result["value"] == "hello"

        # Verify checkpoint was persisted and readable
        config = {"configurable": {"thread_id": thread_id}}
        tup = saver.get_tuple(config)
        assert tup is not None, "checkpoint not found after graph invoke"
        assert tup.config["configurable"]["thread_id"] == thread_id
        assert "checkpoint" in str(tup), f"tuple has no checkpoint: {tup!r}"
    finally:
        # Cleanup only this test's thread_id
        with conn.cursor() as cur:
            cur.execute("DELETE FROM checkpoint_blobs WHERE thread_id = %s", (thread_id,))
            cur.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (thread_id,))
            cur.execute("DELETE FROM checkpoints WHERE thread_id = %s", (thread_id,))
        conn.close()


# ============================================================================
# Test 2: Cross-process interrupt + resume via subprocess
# ============================================================================

def test_cross_process_interrupt_resume():
    """Process A (subprocess) runs a minimal graph that hits interrupt().
    Process B (this test) uses the same thread_id to resume.
    Both processes MUST use identical State TypedDict and node name/impl."""
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt
    from typing import TypedDict

    thread_id = _fresh_thread_id()

    # Process A: subprocess that hits interrupt and exits
    script = textwrap.dedent(f"""
        import sys, os
        sys.path.insert(0, ".")
        import psycopg
        from psycopg.rows import dict_row
        from typing import TypedDict
        from dotenv import load_dotenv
        load_dotenv()
        from langgraph.checkpoint.postgres import PostgresSaver
        from langgraph.graph import END, START, StateGraph
        from langgraph.types import interrupt

        conn = psycopg.connect(os.getenv("DATABASE_URL"),
                               autocommit=True, row_factory=dict_row,
                               prepare_threshold=0)
        try:
            saver = PostgresSaver(conn)
            saver.setup()

            class GateState(TypedDict):
                value: str
                decision: str

            def gate_node(state, config=None):
                decision = interrupt("Please approve")
                return {{"decision": str(decision)}}

            builder = StateGraph(GateState)
            builder.add_node("gate", gate_node)
            builder.add_edge(START, "gate")
            builder.add_edge("gate", END)
            graph = builder.compile(checkpointer=saver)

            config = {{"configurable": {{"thread_id": "{thread_id}"}}}}
            result = graph.invoke({{"value": "initial", "decision": ""}}, config)
            assert "__interrupt__" in result, f"expected interrupt: {{result.keys()}}"
            print("PROCESS_A_DONE")
        finally:
            conn.close()
    """)

    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True,
        cwd=os.path.abspath("."),
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "PROCESS_A_DONE" in proc.stdout

    # Process B: fresh connection, same graph structure, Command(resume=True)
    conn = psycopg.connect(
        _db_url(), autocommit=True, row_factory=dict_row, prepare_threshold=0
    )
    try:
        saver = PostgresSaver(conn)

        class GateState(TypedDict):
            value: str
            decision: str

        # MUST use identical node implementation to Process A:
        # interrupt() returns the resume value (True) on the 2nd call
        # (when graph is resumed via Command(resume=True))
        def gate_node(state, config=None):
            decision = interrupt("Please approve")
            return {"decision": str(decision)}

        builder2 = StateGraph(GateState)
        builder2.add_node("gate", gate_node)
        builder2.add_edge(START, "gate")
        builder2.add_edge("gate", END)
        graph2 = builder2.compile(checkpointer=saver)

        config = {"configurable": {"thread_id": thread_id}}
        result = graph2.invoke(Command(resume=True), config)
        # Must assert the SPECIFIC recovered value, not just absence of __interrupt__
        assert result["decision"] == "True", (
            f"expected decision='True' after resume, got: {result.get('decision')!r}"
        )
        assert "__interrupt__" not in result, f"unexpected interrupt: {result.keys()}"
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM checkpoint_blobs WHERE thread_id = %s", (thread_id,))
            cur.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (thread_id,))
            cur.execute("DELETE FROM checkpoints WHERE thread_id = %s", (thread_id,))
        conn.close()


# ============================================================================
# Test 3: Simulated app restart — two independent PG connections
# ============================================================================

def test_restart_resume_via_testclient():
    """Prove checkpoint persistence across 'restarts' using two independent
    PostgreSQL connections (no shared Python memory).

    Phase 1: conn1 → graph.invoke → hits interrupt → conn1.close()
    Phase 2: conn2 (new) → new PostgresSaver → same graph → Command(resume=True)
             → assert the recovered state, proving checkpoint was read from PG.
    """
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt
    from typing import TypedDict

    thread_id = _fresh_thread_id()

    class GateState(TypedDict):
        value: str
        decision: str

    def _build_gate_graph(saver):
        """Both phases MUST use the same node implementation.
        interrupt() returns the resume value on the 2nd (resumed) call."""
        def gate_node(state, config=None):
            decision = interrupt("Please approve")
            return {"decision": str(decision)}

        b = StateGraph(GateState)
        b.add_node("gate", gate_node)
        b.add_edge(START, "gate")
        b.add_edge("gate", END)
        return b.compile(checkpointer=saver)

    # --- Phase 1: interrupt (simulates first app instance) ---
    conn1 = psycopg.connect(
        _db_url(), autocommit=True, row_factory=dict_row, prepare_threshold=0
    )
    try:
        saver1 = PostgresSaver(conn1)
        saver1.setup()
        g1 = _build_gate_graph(saver1)
        config = {"configurable": {"thread_id": thread_id}}
        r1 = g1.invoke({"value": "initial", "decision": ""}, config)
        assert "__interrupt__" in r1, f"phase1: expected interrupt, got: {r1.keys()}"
    finally:
        conn1.close()  # CRITICAL: close first connection

    # --- Phase 2: resume (simulates second app instance) ---
    conn2 = psycopg.connect(
        _db_url(), autocommit=True, row_factory=dict_row, prepare_threshold=0
    )
    try:
        saver2 = PostgresSaver(conn2)
        g2 = _build_gate_graph(saver2)
        config = {"configurable": {"thread_id": thread_id}}
        r2 = g2.invoke(Command(resume=True), config)
        assert r2["decision"] == "True", (
            f"phase2: expected decision='True', got: {r2.get('decision')!r}"
        )
        assert "__interrupt__" not in r2, f"phase2: unexpected interrupt: {r2.keys()}"
    finally:
        with conn2.cursor() as cur:
            cur.execute("DELETE FROM checkpoint_blobs WHERE thread_id = %s", (thread_id,))
            cur.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (thread_id,))
            cur.execute("DELETE FROM checkpoints WHERE thread_id = %s", (thread_id,))
        conn2.close()


# ============================================================================
# Test 4: setup() idempotency
# ============================================================================

def test_setup_idempotent():
    """Verify setup() can be called repeatedly without error.
    NOTE: This does NOT prove multi-worker concurrent initialization safety."""
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver

    conn = psycopg.connect(
        _db_url(), autocommit=True, row_factory=dict_row, prepare_threshold=0
    )
    try:
        saver = PostgresSaver(conn)
        saver.setup()
        saver.setup()
        saver.setup()
    finally:
        conn.close()