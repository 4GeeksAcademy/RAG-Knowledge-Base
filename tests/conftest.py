"""Shared test setup: no real secrets or services are needed to run the tests."""

import os

# data.process.rag builds an OpenAI client at import time, which requires an API key.
# A dummy key lets the tests import it on machines without a .env (e.g. CI).
# Every OpenAI / Qdrant call is mocked in the tests, so this key is never used.
os.environ.setdefault("LLM_API_KEY", "test-key")
