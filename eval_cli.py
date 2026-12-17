"""CLI benchmark comparing BM25, Dense LSA, and Hybrid RRF retrieval."""

from __future__ import annotations

import json
from pathlib import Path

from rag.chunker import load_corpus
from rag.evaluator import EvalCase, evaluate_retriever
from rag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent


def main() -> None:
    chunks = load_corpus(ROOT / "data" / "docs")
    raw_cases = json.loads((ROOT / "data" / "eval_set.json").read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(c) for c in raw_cases]

    retriever = HybridRetriever(chunks)
    print(f"Indexed {len(chunks)} chunks across {len(cases)} eval questions (top_k=3)\n")
    print(f"{'Mode':<10} {'Recall@3':>10} {'MRR':>10} {'Faithfulness':>14}")
    print("-" * 46)
    for mode in ("bm25", "dense", "hybrid"):
        rep = evaluate_retriever(retriever, cases, mode=mode, top_k=3)
        print(f"{rep.mode:<10} {rep.recall_at_k:>10.2%} {rep.mrr:>10.4f} {rep.faithfulness:>14.2%}")


if __name__ == "__main__":
    main()
