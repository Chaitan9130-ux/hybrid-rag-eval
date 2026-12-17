# Docker Container Hardening

## Minimal Base Images
Prefer `python:3.12-slim` over full Debian images to shrink attack surface and image size. Remove apt package lists after installing system packages such as `tesseract-ocr`.

## Dependency Caching
Copy `requirements.txt` and run `pip install --no-cache-dir -r requirements.txt` before copying `app/` source files so Docker layer caching skips re-installing packages on code-only edits.

## Non-Root Execution and Secrets
Never bake `.env` files or API keys into image layers. Pass secrets at runtime via environment variables and run the Uvicorn process under a non-root user when deploying to production.
