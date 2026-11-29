# RAG Design — HealthCore Knowledge Base

How HealthCore's patient coordinators get answers from company policy documents: what happens to the documents, how a question is answered, and why each design choice was made.

**At a glance**

| Item | Value |
|---|---|
| Source documents | 4 policy docs in `docs/company-knowledge-base/` |
| Chunks / Qdrant points | 14 (collection `healthcore_knowledge`) |
| Embedding model | `text-embedding-3-small`, 1536 dimensions, cosine distance |
| Generation model | `gpt-4o-mini` (temperature 0) |
| `min_score` | **0.3** |
| Recall@3 | **15/16 = 94%** (target ≥ 80%) |

---

## 1. RAG process

### Indexing (run once, and again whenever the documents change)

1. **Copy the documents.** The four HealthCore policy files from the BRIEFING live in `docs/company-knowledge-base/` (`*.en.md`).
2. **Chunk.** `chunk_document()` in `data/process/rag.py` splits each file into semantic blocks and attaches metadata (section 2).
3. **Embed.** `embed()` turns each chunk's text into a 1536-number vector with `text-embedding-3-small`.
4. **Store.** `setup()` upserts every chunk into the Qdrant collection `healthcore_knowledge` with this payload:
   `company`, `source_document`, `section`, `language`, `chunk_index`, `text`.

Run it with: `uv run python data/process/rag.py` (prints `Indexed 14 chunks`).

### Answering a question

```
UI (Next.js, uis/backoffice)
  │  POST /knowledge/query {"question": "..."}
  ▼
FastAPI router (services/api/routers/knowledge.py)
  │  query(question)
  ▼
retrieve(question)          embed(question) → Qdrant top-5 → drop hits below min_score → payload dicts
  │
generate_answer(question, chunks)   system prompt (tone + rules) + chunks only → gpt-4o-mini
  │
  ▼
{"answer": "..."}   ← only the answer leaves the server: no chunks, scores or IDs
```

5. **Retrieve.** `retrieve()` in `data/pipelines/rag.py` embeds the question with the **same** `embed()` used at indexing, asks Qdrant for the 5 nearest chunks, and keeps only those scoring ≥ `min_score`. It can return fewer than 5 chunks, or none.
6. **Generate.** `generate_answer()` formats the kept chunks under `[Policy name / section]` headers and sends them with the question to `gpt-4o-mini`. The system prompt sets the tone Priya's memo asks for (clear, empathetic, "the clinic's best service salesperson") and the BRIEFING rules (section 4).
7. **Combine.** `query()` is exactly `retrieve()` + `generate_answer()`. When nothing passes `min_score`, it **still** calls the model with "no relevant context found", so the honest "not enough information" reply is written by the model, not hard-coded. `retrieve()` and `generate_answer()` stay separate public functions so the next milestone's agent can use them as separate steps.
8. **Serve.** `POST /knowledge/query` (FastAPI) takes `{"question": str}` and returns `{"answer": str}`. Empty questions get a 422; if OpenAI or Qdrant fails, the details are logged on the server and the browser gets a clean 503.
9. **Show.** The UI (`uis/backoffice`) has a question box and an Ask button, shows "Loading…" while waiting, and shows a clear error message if the API can't be reached.

---

## 2. Chunking strategy

### What the documents look like

Each document is short (about 150–170 words), has one `#` title and **no `##` sub-headings**. Content is grouped into labeled blocks ("Cancellation policy:", "United States (Texas, Florida, Georgia):"), numbered steps, and closing rule paragraphs, separated by blank lines.

### How they are split

1. **Split on blank lines** and drop the `#` title (`split_blocks`).
2. **Merge each intro line with its list.** A block that ends in `:` (e.g. "Cancellation policy:") is joined to the block that follows it, so a heading never ends up alone without its content (`merge_intro_blocks`).
3. **Label each chunk.** `SECTION_LABELS` gives every chunk a readable `section` name. Unlabeled paragraphs get a descriptive name, such as "Repeated no-shows" or "Unlisted insurers".
4. **Fail loudly.** If a document changes and the number of blocks no longer matches its labels, `chunk_document()` raises an error instead of silently mislabeling chunks.

### Why this approach

- **Splitting by heading would not work.** With no `##` headings, each document would become one chunk, which fails the BRIEFING's "at least 3 chunks per document" rule and makes retrieval too coarse.
- **Fixed-size chunks would cut rules apart from their conditions.** For example, "Medicare or Medicaid patients: not charged a no-show fee" must stay in the same chunk as the 50 USD / 40 GBP fee it is an exception to. A fixed word count could split them, and the model could then quote the fee without the exception.
- **One block = one policy topic.** Each chunk answers one kind of coordinator question (fees, reminders, escalation…), which keeps retrieval precise.

### Result

| Document | Chunks | Words per chunk |
|---|---|---|
| appointment-policy | 4 | 28–54 |
| insurance-coverage | 3 | 20–73 |
| new-patient-checklist | 3 | 34–78 |
| referral-process | 4 | 22–82 |
| **Total** | **14** | **20–82 (average 44)** |

Every document produces at least 3 chunks, and every point has all 6 payload fields.

### Idempotent indexing

Each point ID is a deterministic UUIDv5 of `source_document | section | chunk_index`. Running `setup()` again **overwrites** the same points instead of adding duplicates (verified: two runs → still 14 points). The collection is created only if it doesn't exist yet.

---

## 3. Embedding practices

- **Two different models.** `text-embedding-3-small` turns text into vectors; `gpt-4o-mini` writes answers. Both are OpenAI models, configured in `.env` (`EMBEDDING_MODEL`, `LLM_MODEL`).
- **Vector size 1536, cosine distance.** 1536 is the output size of `text-embedding-3-small` (measured with `len(embed("test"))`). Cosine compares the direction of vectors, i.e. meaning, not text length.
- **Same `embed()` at index and query time.** Documents and questions go through the same function and model, so their vectors are comparable. Changing the model means re-running `setup()`.
- **Preprocessing.** Only light cleanup: blocks are stripped of extra whitespace and the `#` title is removed. The chunk text is embedded as written, with no lowercasing or stemming, because the embedding model handles natural language directly.

### Choosing `min_score` = 0.3

Qdrant gives each chunk a similarity score from 0 (unrelated) to 1 (identical meaning). `min_score` decides which chunks count as relevant.

**How it was chosen:** scores were printed for on-topic and off-topic questions:

| Questions | Best score |
|---|---|
| On-topic (cancellation fee, first appointment, Medicaid, Kaiser) | 0.39 – 0.62 |
| Off-topic (capital of Mars, sourdough bread, World Cup) | ≤ 0.13 |

- It must be **below 0.39**, otherwise "Do you accept Kaiser?" loses the insurer list, and the model can no longer say "Kaiser isn't on the list, check with billing".
- It must be **well above 0.13**, so off-topic questions get no context and the answer is "not enough information".
- **0.3** sits in that gap.

The reference value of 0.75 was rejected: `text-embedding-3-small` produces lower scores overall, and 0.75 would have rejected every chunk.

**Confirmed by the evaluation:** across all 16 eval questions, the lowest score of a correct chunk was **0.400**, so the threshold never drops a right answer.

---

## 4. Prompt rules (generation)

`generate_answer()` sends a system prompt containing the tone from Priya's memo plus these rules from the BRIEFING:

1. Use **only** the retrieved context; never invent policies.
2. Empty or unrelated context → say there isn't enough information.
3. Never change a fee, currency, coverage or timeframe; include every condition and exception (USD and GBP, who is exempt).
4. Insurer not listed → say it isn't on the list and must be verified with billing.
5. Insurance question with no country → answer separately for the US and the UK.
6. Never apply a no-show or cancellation fee to Medicare/Medicaid patients; always mention that rule when fees come up.
7. Never produce patient data (PHI).
8. Name the policy the answer comes from ("According to our Appointment and Cancellation Policy…"), which makes answers traceable to their source.

**Tuned by testing.** The first version left out the 40 GBP amount, answered "not enough info" for Kaiser instead of "not listed", and skipped the Medicare/Medicaid exemption for late cancellations. Rules 3, 4 and 6 were tightened until all smoke-test questions passed.

---

## 5. Evaluation and tests

### Retrieval evaluation (Recall@3)

- `data/eval/test-queries.json`: 16 coordinator-style questions covering all 14 sections of the 4 documents. Each names its expected `source_document` + `section`.
- `data/eval/recall.py`: a question is a hit if the expected chunk is in the top 3 results.
- Run with: `uv run python -m data.eval.recall`

**Result: 15/16 = 94%** (target ≥ 80%). 13 questions found the right chunk at rank 1 and 2 at rank 2.

**The one miss:** "What discount do uninsured patients get if they pay on the day?" The 20% self-pay discount is one line inside the long "United States" insurance chunk (73 words, mostly a list of insurers), so the cancellation-fee chunk ranked higher. A possible improvement is splitting the US block into "insurers" and "self-pay" chunks.

### Unit tests

`tests/pipelines/test_rag.py`: 8 tests with Qdrant, embeddings and the LLM all mocked, so they run without Docker or an API key. They cover the `min_score` filter, fewer-than-k results, empty retrieval, payload dicts, and `query()` returning the model's answer (not raw chunk text), including the empty-retrieval case.

Run with: `uv run pytest`

---

## 6. Limitations

- **Small evaluation set.** 16 questions are enough to check the BRIEFING target, but `min_score` should be re-checked with more questions over time.
- **Hand-maintained labels.** `SECTION_LABELS` must be updated when a document's structure changes. The loud error in `chunk_document()` makes this hard to miss.
- **Model wording varies slightly.** `temperature=0` keeps answers stable, but phrasing can still change between model versions, so the smoke-test questions should be re-run after model changes.
- **English only.** All documents and chunks are `language: "en"`.
