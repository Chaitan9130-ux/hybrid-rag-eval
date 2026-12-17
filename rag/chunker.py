"""Section-aware overlapping text chunker for Markdown and plain text documents."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel


class Chunk(BaseModel):
    """Single indexed document chunk with source metadata."""

    chunk_id: str
    source: str
    heading: str
    text: str


def chunk_markdown(
    text: str,
    source: str,
    chunk_words: int = 90,
    overlap_words: int = 20,
) -> list[Chunk]:
    """Split markdown text into overlapping word-window chunks preserving headings."""
    if chunk_words <= overlap_words:
        raise ValueError("chunk_words must be greater than overlap_words")

    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buf: list[str] = []

    for line in text.splitlines():
        if line.startswith("#"):
            if buf:
                sections.append((current_heading, "\n".join(buf).strip()))
                buf = []
            current_heading = line.lstrip("# ").strip() or current_heading
        else:
            buf.append(line)
    if buf:
        sections.append((current_heading, "\n".join(buf).strip()))

    chunks: list[Chunk] = []
    step = chunk_words - overlap_words
    for heading, sec_text in sections:
        words = sec_text.split()
        if not words:
            continue
        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if not window:
                break
            cid = f"{Path(source).stem}#{len(chunks)}"
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    source=source,
                    heading=heading,
                    text=f"{heading}: {' '.join(window)}",
                )
            )
            if start + chunk_words >= len(words):
                break
    return chunks


def load_corpus(docs_dir: Path, chunk_words: int = 90, overlap_words: int = 20) -> list[Chunk]:
    """Load and chunk all .md and .txt files from docs_dir."""
    all_chunks: list[Chunk] = []
    for path in sorted(docs_dir.iterdir()):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            content = path.read_text(encoding="utf-8")
            all_chunks.extend(
                chunk_markdown(content, source=path.name, chunk_words=chunk_words, overlap_words=overlap_words)
            )
    return all_chunks
