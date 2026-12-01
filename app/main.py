import os
from contextlib import asynccontextmanager

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv
from fastapi import FastAPI
from langgraph.checkpoint.postgres import PostgresSaver

from app.api.chat import router as chat_router

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage PostgresSaver checkpointer lifecycle.

    On startup: open a dedicated psycopg connection, run idempotent
    setup(), and hand the PostgresSaver to the agent service so the
    LangGraph can be compiled with persistent checkpoint storage.

    On shutdown: close the connection cleanly.
    """
    conn = psycopg.connect(
        DATABASE_URL,
        autocommit=True,
        row_factory=dict_row,
        prepare_threshold=0,
    )
    try:
        saver = PostgresSaver(conn)
        # Setup must succeed; if it fails, propagate exception so FastAPI
        # startup fails loudly rather than running without checkpoint storage.
        saver.setup()

        app.state.pg_conn = conn
        app.state.checkpointer = saver

        # Rebuild the module-level graph with the persistent checkpointer.
        from app.agent import service as svc
        svc.rebuild_graph(saver)

        yield
    finally:
        conn.close()


app = FastAPI(
    title="Enterprise AI Work Assistant",
    lifespan=lifespan,
)

app.include_router(chat_router)


@app.get("/")
def root():
    return {"message": "Enterprise AI Work Assistant is running"}