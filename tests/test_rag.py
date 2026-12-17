"""Automated tests and regression benchmarks for Hybrid RAG."""

from __future__ import annotations

import json
from pathlib import Path

from rag.chunker import chunk_markdown, load_corpus
from rag.evaluator import EvalCase, evaluate_retriever
from rag.retriever import HybridRetriever, synthesize_answer

ROOT = Path(__file__).resolve().parent.parent


def test_chunk_markdown_preserves_headings_and_overlap() -> None:
    md = "# Intro\n" + " ".join(f"w{i}" for i in range(120))
    chunks = chunk_markdown(md, source="sample.md", chunk_words=60, overlap_words=15)
    assert len(chunks) >= 2
    assert all(c.heading == "Intro" for c in chunks)
    assert all(c.source == "sample.md" for c in chunks)


def test_hybrid_retriever_returns_ranked_hits() -> None:
    chunks = load_corpus(ROOT / "data" / "docs")
    retriever = HybridRetriever(chunks)
    hits = retriever.search("HTTP 413 file size limit", top_k=3, mode="hybrid")
    assert len(hits) == 3
    assert hits[0].chunk.source == "fastapi_guide.md"
    assert hits[0].rank == 1


def test_synthesize_answer_extractive_fallback(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    chunks = load_corpus(ROOT / "data" / "docs")
    retriever = HybridRetriever(chunks)
    hits = retriever.search("Reciprocal Rank Fusion constant k", top_k=2, mode="hybrid")
    answer, mode = synthesize_answer("What is k?", hits)
    assert mode == "extractive"
    assert "[Source: rag_architecture.md]" in answer


def test_eval_suite_meets_quality_thresholds() -> None:
    chunks = load_corpus(ROOT / "data" / "docs")
    raw = json.loads((ROOT / "data" / "eval_set.json").read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(c) for c in raw]
    retriever = HybridRetriever(chunks)

    hybrid_report = evaluate_retriever(retriever, cases, mode="hybrid", top_k=3)
    assert hybrid_report.recall_at_k >= 0.85
    assert hybrid_report.mrr >= 0.70
    assert hybrid_report.faithfulness >= 0.85
