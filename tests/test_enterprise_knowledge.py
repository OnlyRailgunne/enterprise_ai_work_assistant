from app.tools import knowledge


def test_enterprise_knowledge_hit_filters_and_deduplicates(monkeypatch):
    monkeypatch.setattr(
        knowledge,
        "embed_text",
        lambda _query: "embedding",
    )
    monkeypatch.setattr(
        knowledge,
        "search_chunks",
        lambda _embedding, limit=3: [
            ("remote_work.md", "# Remote Work Policy", 0.14),
            ("remote_work.md", "# Remote Work Policy", 0.14),
            ("leave_policy.md", "Leave chunk", 0.20),
        ],
    )

    result = knowledge.search_enterprise_knowledge("remote work")

    assert result["found"] is True
    assert result["results"] == [
        {"source": "remote_work.md", "content": "# Remote Work Policy"},
        {"source": "leave_policy.md", "content": "Leave chunk"},
    ]


def test_enterprise_knowledge_miss_above_distance_threshold(monkeypatch):
    monkeypatch.setattr(
        knowledge,
        "embed_text",
        lambda _query: "embedding",
    )
    monkeypatch.setattr(
        knowledge,
        "search_chunks",
        lambda _embedding, limit=3: [
            ("leave_policy.md", "Leave chunk", 0.852),
            ("leave_policy.md", "Another leave chunk", 0.840),
        ],
    )

    result = knowledge.search_enterprise_knowledge("What is MCP?")

    assert result == {"found": False, "results": []}
