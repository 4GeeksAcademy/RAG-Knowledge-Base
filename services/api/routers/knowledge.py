"""Knowledge base endpoint: coordinators ask a question, get an answer."""

import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from data.pipelines.rag import query

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/knowledge", 
    tags=["knowledge"]
    )


class QueryRequest(BaseModel):
    question: str = Field(
        min_length=1, 
        max_length=1000
        )


class QueryResponse(BaseModel):
    answer: str


# Sync def: FastAPI runs it in a worker thread, so the blocking
# OpenAI/Qdrant calls inside query() don't freeze the server.
@router.post("/query", response_model=QueryResponse)
def ask(request: QueryRequest) -> QueryResponse:
    """Answer a question from the HealthCore knowledge base (answer only, no chunks)."""
    try:
        return QueryResponse(answer=query(request.question))
    except Exception:
        # Log the details on the server; never send them to the browser.
        logger.exception("Knowledge query failed")
        raise HTTPException(status_code=503, detail="The knowledge service is unavailable. Please try again.")
