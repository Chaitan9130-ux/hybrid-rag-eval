# Python Testing with pytest

## FastAPI TestClient
Use `starlette.testclient.TestClient` (backed by `httpx`) to test FastAPI routes in-process without starting a live Uvicorn server. Assert status codes, JSON structure, and edge-case errors.

## Monkeypatching Environment Variables
Use `monkeypatch.setenv` and `monkeypatch.delenv` to test fallback behavior when optional API keys such as `GEMINI_API_KEY` are missing or invalid.

## Regression Benchmarks
Keep a labeled JSON evaluation set of questions and expected sources so retrieval changes can be benchmarked automatically in CI before merging.
