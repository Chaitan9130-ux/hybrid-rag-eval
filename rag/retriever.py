"""Hybrid retriever combining BM25 lexical scoring, LSA dense vectors, and RRF."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from typing import Literal

import numpy as np
from pydantic import BaseModel
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rag.chunker import Chunk

TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class SearchHit(BaseModel):
    """Ranked retrieval result with score and chunk metadata."""

    chunk: Chunk
    score: float
    rank: int


class BM25Index:
    """Lightweight Okapi BM25 lexical retriever."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_freqs: Counter[str] = Counter()
        for toks in self.doc_tokens:
            self.doc_freqs.update(set(toks))
        self.avg_len = (
            sum(len(t) for t in self.doc_tokens) / len(self.doc_tokens)
            if self.doc_tokens
            else 1.0
        )
        self.n_docs = len(self.doc_tokens)

    def _idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        q_terms = tokenize(query)
        scores: list[tuple[int, float]] = []
        for idx, toks in enumerate(self.doc_tokens):
            tf = Counter(toks)
            dl = len(toks) or 1
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                f = tf[term]
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_len))
                score += self._idf(term) * ((f * (self.k1 + 1.0)) / denom)
            scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [
            SearchHit(chunk=self.chunks[idx], score=round(sc, 6), rank=r + 1)
            for r, (idx, sc) in enumerate(scores[:top_k])
        ]


class DenseVectorIndex:
    """Dense semantic vector index using character+word TF-IDF projected via SVD."""

    def __init__(self, chunks: list[Chunk], n_components: int = 64) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        tfidf = self.vectorizer.fit_transform([c.text for c in chunks])
        max_dim = max(2, min(n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=max_dim, random_state=42)
        self.embeddings = normalize(self.svd.fit_transform(tfidf))

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        q_vec = normalize(self.svd.transform(self.vectorizer.transform([query])))
        sims = (self.embeddings @ q_vec.T).ravel()
        order = np.argsort(-sims)[:top_k]
        return [
            SearchHit(chunk=self.chunks[int(idx)], score=round(float(sims[int(idx)]), 6), rank=r + 1)
            for r, idx in enumerate(order)
        ]


class HybridRetriever:
    """Combines BM25 and DenseVectorIndex via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: list[Chunk], rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.bm25 = BM25Index(chunks)
        self.dense = DenseVectorIndex(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
    ) -> list[SearchHit]:
        if mode == "bm25":
            return self.bm25.search(query, top_k=top_k)
        if mode == "dense":
            return self.dense.search(query, top_k=top_k)

        pool = min(len(self.chunks), max(top_k * 3, 12))
        bm25_hits = self.bm25.search(query, top_k=pool)
        dense_hits = self.dense.search(query, top_k=pool)

        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for hit in bm25_hits:
            cid = hit.chunk.chunk_id
            by_id[cid] = hit.chunk
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + hit.rank)
        for hit in dense_hits:
            cid = hit.chunk.chunk_id
            by_id[cid] = hit.chunk
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + hit.rank)

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            SearchHit(chunk=by_id[cid], score=round(sc, 6), rank=r + 1)
            for r, (cid, sc) in enumerate(ranked)
        ]


def synthesize_answer(query: str, hits: list[SearchHit]) -> tuple[str, Literal["extractive", "gemini"]]:
    """Generate a grounded answer with citations, using Gemini if configured else extractive."""
    if not hits:
        return "Insufficient context in the knowledge base to answer this query.", "extractive"

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    context = "\n\n".join(f"[{h.chunk.source} | {h.chunk.heading}]\n{h.chunk.text}" for h in hits)
    if api_key:
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        prompt = (
            "Answer the question using ONLY the provided context. Cite sources in [filename] format. "
            "If the context does not support the answer, say so clearly.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {query}"
        )
        payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body["candidates"][0]["content"]["parts"][0]["text"].strip(), "gemini"
        except (urllib.error.URLError, KeyError, ValueError, json.JSONDecodeError):
            pass

    top = hits[0].chunk
    return f"{top.text} [Source: {top.source}]", "extractive"
