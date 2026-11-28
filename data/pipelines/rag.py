"""Retrieval and answer generation for the HealthCore knowledge base."""

from qdrant_client.models import ScoredPoint

from data.process.rag import COLLECTION_NAME, embed, qdrant_client


# Minimum cosine similarity a chunk needs to count as relevant.
# Tuned with text-embedding-3-small: on-topic top hits scored 0.39-0.62,
# off-topic questions at most 0.13. 0.3 keeps every relevant top hit
# (e.g. the insurer list for "Do you accept Kaiser?" at 0.39) with a wide
# margin above off-topic noise. Re-tune if the embedding model changes.
MIN_SCORE = 0.3


# Raw Qdrant call, kept separate so unit tests can mock it.
def _search(vector: list[float], k: int) -> list[ScoredPoint]:
    """Return the k nearest points (with payloads) to the given vector."""
    response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=k,
        with_payload=True,
    )
    return response.points


def retrieve(query: str, *, k: int = 5, min_score: float = MIN_SCORE) -> list[dict]:
    """Return the payloads of the top-k chunks whose score is >= min_score."""
    hits = _search(embed(query), k)
    results = []
    for hit in hits:
        if hit.score >= min_score and hit.payload:
            results.append(hit.payload)
    return results
