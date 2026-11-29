"""HealthCore API. Run from the repo root: uv run uvicorn services.api.main:app --reload"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from services.api.routers import knowledge

app = FastAPI(title="HealthCore API")

# Let the query UI (served on localhost:3000) call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

app.include_router(knowledge.router)
