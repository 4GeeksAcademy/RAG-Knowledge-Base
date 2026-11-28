"""Chunking and indexing for the HealthCore knowledge base (Qdrant)."""

import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# Read LLM_API_KEY, LLM_API_URL, EMBEDDING_MODEL ... from .env
load_dotenv()

# Embedding model: must be different from the generation model (LLM_MODEL)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# One OpenAI client, reused for every embed() call
openai_client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_API_URL", "https://api.openai.com/v1"),
)

# Qdrant collection (name required by the BRIEFING)
COLLECTION_NAME = "healthcore_knowledge"

# Length of a text-embedding-3-small vector (measured with len(embed("test")))
VECTOR_SIZE = 1536

# One Qdrant client, reused for every call
qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

# Folder with the HealthCore source documents (repo root / docs / company-knowledge-base)
KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[2] / "docs" / "company-knowledge-base"

# Fixed payload values for every chunk
COMPANY = "healthcore"
LANGUAGE = "en"

# File name in docs/company-knowledge-base/ -> source_document ID (BRIEFING section 3).
SOURCE_DOCUMENTS = {
    "healthcore-insurance-coverage.en.md": "insurance-coverage",
    "healthcore-appointment-policy.en.md": "appointment-policy",
    "healthcore-referral-process.en.md": "referral-process",
    "healthcore-new-patient-checklist.en.md": "new-patient-checklist",
}

# source_document ID -> section label of each chunk, in document order.
# Unlabeled blocks in the source get a descriptive name.
SECTION_LABELS = {
    "insurance-coverage": [
        "United States (Texas, Florida, Georgia)",
        "United Kingdom (London and Manchester)",
        "Unlisted insurers",
    ],
    "appointment-policy": [
        "Booking appointments",
        "Cancellation policy",
        "Automated reminders",
        "Repeated no-shows",
    ],
    "referral-process": [
        "Standard referral process",
        "Target completed-referral time",
        "Escalation",
        "Out-of-network referrals",
    ],
    "new-patient-checklist": [
        "Before the first appointment",
        "Documents the patient should bring on the day of the appointment",
        "Incomplete medical history form",
    ],
}

# Split the document into individual blocks.
def split_blocks(text: str) -> list[str]:
    """Split a document into blocks separated by blank lines, without the '# ' title."""
    chunks = []

    # Step 1: Split document by blank lines
    blocks = text.split("\n\n")

    # Step 2: Process each block
    for block in blocks:
        cleaned_block = block.strip()

        if cleaned_block and not cleaned_block.startswith("# "):
            chunks.append(cleaned_block)

    return chunks

# Merge introductions with their corresponding content.
def merge_intro_blocks(blocks: list[str]) -> list[str]:
    """Join a block ending in ':' with the block after it (intro + its list)."""
    final_chunks = [] #stores both combined and unchanged blocks.
    pending = "" #stores introductions waiting to be combined.

    for block in blocks:
        # An intro sentence ends with ':' -> hold it until its list arrives
        if block.endswith(":"):
            pending = f"{pending}\n\n{block}" if pending else block
            continue

        # Put the held intro in front of the list it introduces
        if pending:
            block = f"{pending}\n\n{block}"
            pending = ""

        # Add blocks that do not end with ':'
        final_chunks.append(block)

    # Safety: keep any remaining intro blocks
    if pending:
        final_chunks.append(pending)

    return final_chunks

# It takes a knowledge-base file's name and text, splits the text into chunks, and assigns metadata to each chunk.
def chunk_document(filename: str, text: str) -> list[dict]:
    """Turn one knowledge-base file into labeled chunks."""
    source_document = SOURCE_DOCUMENTS[filename]
    labels = SECTION_LABELS[source_document]
    final_chunks = []

    blocks = merge_intro_blocks(split_blocks(text))

    # Fail loudly if the document changed and the labels no longer line up
    if len(blocks) != len(labels):
        raise ValueError(
            f"{filename}: got {len(blocks)} chunks but {len(labels)} section labels"
        )

    for index, (block, label) in enumerate(zip(blocks, labels)):

        chunk = {
            "source_document": source_document,
            "section": label,
            "chunk_index": index,
            "text": block,
        }

        final_chunks.append(chunk)

    return final_chunks



# Convert text into a vector. Used for both indexing and queries.
def embed(text: str) -> list[float]:
    """Return the embedding vector of a text, using the embedding model."""
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding

# It prepares the Qdrant database before storing HealthCore document embeddings.
# Create the Qdrant collection, replacing it if it already exists.
def create_collection() -> None:
    """(Re)create the collection with the embedding size and cosine distance."""
    if qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.delete_collection(COLLECTION_NAME)

    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )


# Same chunk -> same ID, so running setup() again overwrites instead of duplicating.
def point_id(chunk: dict) -> str:
    """Deterministic UUIDv5 from source_document + section + chunk_index."""
    key = f"{chunk['source_document']}|{chunk['section']}|{chunk['chunk_index']}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


# Index the knowledge base: load -> chunk -> embed -> upsert.
def setup() -> int:
    """Index every *.en.md file in the knowledge base folder. Returns the number of points."""
    # Create the collection only the first time; later runs keep it and upsert
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        create_collection()

    points = []

    for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.en.md")):
        text = path.read_text(encoding="utf-8")

        for chunk in chunk_document(path.name, text):
            points.append(
                PointStruct(
                    id=point_id(chunk),
                    vector=embed(chunk["text"]),
                    payload={
                        "company": COMPANY,
                        "source_document": chunk["source_document"],
                        "section": chunk["section"],
                        "language": LANGUAGE,
                        "chunk_index": chunk["chunk_index"],
                        "text": chunk["text"],
                    },
                )
            )

    qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)

if __name__ == "__main__":
    print(f"Indexed {setup()} chunks")