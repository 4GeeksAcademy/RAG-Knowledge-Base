"""Retrieval and answer generation for the HealthCore knowledge base."""

import os

from qdrant_client.models import ScoredPoint

from data.process.rag import COLLECTION_NAME, embed, openai_client, qdrant_client

# Generation model: writes the final answer (different from EMBEDDING_MODEL)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# source_document ID -> policy name the coordinator can cite (BRIEFING section 2)
POLICY_NAMES = {
    "insurance-coverage": "Accepted Insurance Coverage",
    "appointment-policy": "Appointment and Cancellation Policy",
    "referral-process": "Internal Referral Process",
    "new-patient-checklist": "New Patient Checklist",
}

# Tone (from Priya's memo) + BRIEFING rules. The model may use ONLY the context it receives.
SYSTEM_PROMPT = """\
You are HealthCore's assistant for patient coordinators at the front desk and on the phone.
Answer the way the clinic's best service salesperson would: clear, warm, empathetic and concise.

Rules (always follow them):
1. Use ONLY the facts in the CONTEXT. Never use outside knowledge and never invent policies.
2. If the CONTEXT is empty or does not answer the question, say clearly that there isn't enough
   information in the HealthCore knowledge base to answer, and suggest checking with the
   relevant team. Do not guess.
3. Never change a fee, amount, currency, coverage or timeframe. Repeat them exactly as written.
   Include every condition and exception from the CONTEXT that applies to the question:
   amounts for both countries (USD and GBP), who pays and who is exempt.
4. Insurance: if an insurer is not listed in the CONTEXT, say it is not on HealthCore's list of
   accepted insurers, never confirm it is accepted, and say coverage must be verified with the
   billing department.
5. Insurance: if the question does not say which country, give the answer separately for the
   United States and the United Kingdom.
6. Never apply a no-show or cancellation fee to Medicare or Medicaid patients. Follow the
   appointment policy literally. Any answer that mentions a cancellation or no-show charge MUST
   also include the Medicare/Medicaid line from the CONTEXT, even when the question only asks
   about cancelling, so the coordinator never charges those patients by mistake.
7. Never produce, ask for or invent patient data (names, diagnoses, record numbers or any PHI).
8. Always name the policy your answer comes from in plain words, e.g. "According to our Appointment
   and Cancellation Policy, ...". Do not show chunk IDs, scores or the raw CONTEXT headers.
"""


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


def format_context(context: list[dict]) -> str:
    """Join chunks into one text block, each under a [Policy name / section] header."""
    if not context:
        return "(no relevant context found in the knowledge base)"

    blocks = []
    for chunk in context:
        policy = POLICY_NAMES.get(chunk["source_document"], chunk["source_document"])
        blocks.append(f"[{policy} / {chunk['section']}]\n{chunk['text']}")
    return "\n\n".join(blocks)


def generate_answer(question: str, context: list[dict]) -> str:
    """Ask the generation model to answer the question using only the given chunks."""
    user_message = f"CONTEXT:\n{format_context(context)}\n\nQUESTION:\n{question}"

    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,  # same question -> same answer; no creative changes to facts
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content or ""


# Full RAG pipeline: find the chunks, then write the answer.
# Even with no chunks, the model writes the "not enough information" reply.
def query(question: str) -> str:
    """Answer a coordinator's question from the HealthCore knowledge base."""
    context = retrieve(question)
    return generate_answer(question, context)


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "What do I need to bring to my first appointment?"
    print(query(question))
