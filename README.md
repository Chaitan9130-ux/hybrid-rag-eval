# Hybrid RAG Engine + Automated Eval Suite

A lightweight, dependency-minimal **Hybrid RAG** pipeline combining **Okapi BM25** lexical search and **dense semantic vectors** (TF-IDF + TruncatedSVD) fused via **Reciprocal Rank Fusion (RRF)**, paired with an automated `pytest` evaluation suite.

## Architecture
- **Section-aware overlapping chunker** (`rag/chunker.py`) — Preserves Markdown headings and source filenames.
- **Hybrid retriever** (`rag/retriever.py`) — Runs BM25 + dense vector search and fuses rankings via RRF (`1 / (60 + rank)`), with optional Gemini `generateContent` grounded synthesis.
- **Automated evaluator** (`rag/evaluator.py`) — Scores **Recall@k**, **MRR** (Mean Reciprocal Rank), and **Faithfulness** across `bm25`, `dense`, and `hybrid` modes.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe eval_cli.py
.\.venv\Scripts\python.exe -m pytest -v
```
