from app.db import search_chunks
from app.rag.embedder import embed_text


_MAX_KNOWLEDGE_DISTANCE = 0.5


def search_enterprise_knowledge(query):
    query_embedding = embed_text(query)

    results = search_chunks(
        query_embedding,
        limit=3,
    )

    if not results:
        return {
            "found": False,
            "results": [],
        }

    knowledge = []
    seen = set()

    for filename, content, distance in results:
        try:
            distance_value = float(distance)
        except (TypeError, ValueError):
            continue
        if distance_value > _MAX_KNOWLEDGE_DISTANCE:
            continue

        key = (filename, content)
        if key in seen:
            continue
        seen.add(key)
        knowledge.append(
            {
                "source": filename,
                "content": content,
            }
        )

    if not knowledge:
        return {
            "found": False,
            "results": [],
        }

    return {
        "found": True,
        "results": knowledge,
    }