"""Unit tests for data/pipelines/rag.py. Qdrant, embeddings and the LLM are all mocked."""

from types import SimpleNamespace

import pytest

from data.pipelines import rag

CHUNK = {
    "company": "healthcore",
    "source_document": "appointment-policy",
    "section": "Cancellation policy",
    "language": "en",
    "chunk_index": 1,
    "text": "Cancelling less than 24 hours in advance: 50 USD (or 40 GBP in the UK).",
}


def hit(score: float, payload: dict | None = None) -> SimpleNamespace:
    """A fake Qdrant ScoredPoint: only the fields retrieve() reads."""
    return SimpleNamespace(score=score, payload=payload or CHUNK)


@pytest.fixture
def fake_embed(monkeypatch):
    """Replace embed() so no OpenAI embedding call is made."""
    monkeypatch.setattr(rag, "embed", lambda text: [0.1, 0.2, 0.3])


class FakeLLM:
    """Stands in for openai_client: records the request, returns a fixed answer."""

    def __init__(self, answer: str):
        self.answer = answer
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.answer)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# ---------- 5.1 retrieve() with a mocked Qdrant ----------


def test_retrieve_drops_hits_below_min_score(monkeypatch, fake_embed):
    low = {**CHUNK, "section": "Automated reminders"}
    monkeypatch.setattr(rag, "_search", lambda vector, k: [hit(0.9), hit(0.5, low)])

    results = rag.retrieve("cancellation fee?", min_score=0.75)

    assert results == [CHUNK]


def test_retrieve_can_return_fewer_than_k(monkeypatch, fake_embed):
    monkeypatch.setattr(rag, "_search", lambda vector, k: [hit(0.8), hit(0.2), hit(0.1)])

    results = rag.retrieve("cancellation fee?", k=5, min_score=0.3)

    assert len(results) == 1


def test_retrieve_returns_empty_list_when_nothing_is_relevant(monkeypatch, fake_embed):
    monkeypatch.setattr(rag, "_search", lambda vector, k: [hit(0.12), hit(0.05)])

    assert rag.retrieve("What is the capital of Mars?") == []


def test_retrieve_passes_embedding_and_k_to_search(monkeypatch, fake_embed):
    seen = {}

    def fake_search(vector, k):
        seen.update(vector=vector, k=k)
        return []

    monkeypatch.setattr(rag, "_search", fake_search)

    rag.retrieve("question", k=3)

    assert seen == {"vector": [0.1, 0.2, 0.3], "k": 3}


def test_retrieve_returns_plain_payload_dicts(monkeypatch, fake_embed):
    monkeypatch.setattr(rag, "_search", lambda vector, k: [hit(0.9)])

    [result] = rag.retrieve("cancellation fee?")

    assert isinstance(result, dict)
    assert result["source_document"] == "appointment-policy"


# ---------- 5.2 query() with mocked retrieve() and LLM ----------


def test_query_returns_the_model_answer_not_the_chunk_text(monkeypatch):
    llm = FakeLLM("According to our Appointment and Cancellation Policy, the fee is 50 USD.")
    monkeypatch.setattr(rag, "openai_client", llm)
    monkeypatch.setattr(rag, "retrieve", lambda question: [CHUNK])

    answer = rag.query("Is there a charge for cancelling 12 hours in advance?")

    assert answer == llm.answer
    assert answer != CHUNK["text"]


def test_query_sends_retrieved_chunks_to_the_model(monkeypatch):
    llm = FakeLLM("answer")
    monkeypatch.setattr(rag, "openai_client", llm)
    monkeypatch.setattr(rag, "retrieve", lambda question: [CHUNK])

    rag.query("Is there a charge for cancelling 12 hours in advance?")

    [call] = llm.calls
    user_message = call["messages"][-1]["content"]
    assert call["model"] == rag.LLM_MODEL
    assert call["messages"][0]["content"] == rag.SYSTEM_PROMPT
    assert "[Appointment and Cancellation Policy / Cancellation policy]" in user_message
    assert CHUNK["text"] in user_message


def test_query_with_empty_retrieval_still_asks_the_model(monkeypatch):
    llm = FakeLLM("There isn't enough information in the HealthCore knowledge base.")
    monkeypatch.setattr(rag, "openai_client", llm)
    monkeypatch.setattr(rag, "retrieve", lambda question: [])

    answer = rag.query("What is the capital of Mars?")

    assert answer == llm.answer
    assert len(llm.calls) == 1
    assert "no relevant context found" in llm.calls[0]["messages"][-1]["content"]
