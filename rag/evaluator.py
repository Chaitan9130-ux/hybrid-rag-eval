"""Automated RAG evaluation harness computing Recall@k, MRR, and Faithfulness."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel

from rag.retriever import HybridRetriever, synthesize_answer, tokenize


class EvalCase(BaseModel):
    """Single labeled evaluation question."""

    question: str
    expected_source: str
    expected_keywords: list[str]


class EvalReport(BaseModel):
    """Aggregate evaluation metrics for one retrieval mode."""

    mode: Literal["bm25", "dense", "hybrid"]
    top_k: int
    total_cases: int
    recall_at_k: float
    mrr: float
    faithfulness: float


def _is_faithful(answer: str, context_texts: list[str], expected_source: str) -> float:
    """Measure how well answer tokens are grounded in retrieved context + citation."""
    ans_tokens = set(tokenize(answer))
    ctx_tokens = set(tokenize(" ".join(context_texts)))
    if not ans_tokens:
        return 0.0
    overlap = len(ans_tokens & ctx_tokens) / len(ans_tokens)
    has_citation = 1.0 if expected_source in answer or "[Source:" in answer else 0.7
    return min(1.0, overlap * has_citation)


def evaluate_retriever(
    retriever: HybridRetriever,
    cases: list[EvalCase],
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
    top_k: int = 3,
) -> EvalReport:
    """Run all EvalCases and compute Recall@k, MRR, and Faithfulness."""
    hits_found = 0
    rr_sum = 0.0
    faith_sum = 0.0

    for case in cases:
        hits = retriever.search(case.question, top_k=top_k, mode=mode)
        matched_rank = None
        for h in hits:
            text_l = h.chunk.text.lower()
            kw_match = any(kw.lower() in text_l for kw in case.expected_keywords)
            if h.chunk.source == case.expected_source and kw_match:
                matched_rank = h.rank
                break

        if matched_rank is not None:
            hits_found += 1
            rr_sum += 1.0 / matched_rank

        answer, _ = synthesize_answer(case.question, hits)
        faith_sum += _is_faithful(answer, [h.chunk.text for h in hits], case.expected_source)

    n = max(1, len(cases))
    return EvalReport(
        mode=mode,
        top_k=top_k,
        total_cases=len(cases),
        recall_at_k=round(hits_found / n, 4),
        mrr=round(rr_sum / n, 4),
        faithfulness=round(faith_sum / n, 4),
    )
