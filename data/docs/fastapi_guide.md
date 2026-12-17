# FastAPI Production Patterns

## Request Validation with Pydantic v2
FastAPI uses Pydantic v2 models to validate request payloads, query parameters, and response envelopes at runtime. Using `model_validate_json` rejects malformed types before business logic runs.

## File Uploads and Size Limits
Multipart file endpoints use `UploadFile` and `File(...)`. Always enforce a maximum byte limit (for example 10 MB) and return HTTP 413 when exceeded, or HTTP 415 for unsupported media types.

## Async vs Sync Endpoints
Use `async def` for I/O-bound network calls and `def` for CPU-bound tasks so FastAPI runs blocking work in its threadpool without stalling the event loop.
