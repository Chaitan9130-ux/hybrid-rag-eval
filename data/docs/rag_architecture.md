# Hybrid RAG Architecture

## Why Hybrid Search Beats Single-Mode Retrieval
Lexical search such as Okapi BM25 excels at exact identifiers, error codes, and rare proper nouns. Dense vector embeddings capture semantic paraphrases and conceptual similarity. Combining both with Reciprocal Rank Fusion (RRF) avoids single-mode blind spots.

## Reciprocal Rank Fusion Formula
RRF merges ranked lists without requiring score calibration across models. Each document receives `1 / (k + rank)` per retriever (typically `k = 60`), and scores are summed across retrievers.

## Evaluation Metrics
Track Recall@k to verify the right chunk appears in the top k results, Mean Reciprocal Rank (MRR) to measure how high the first relevant chunk ranks, and Faithfulness to confirm generated answers stay grounded in retrieved context.
