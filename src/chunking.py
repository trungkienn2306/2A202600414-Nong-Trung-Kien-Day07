from __future__ import annotations

import math
import re


class FixedSizeChunker:
    """
    Split text into fixed-size chunks with optional overlap.

    Rules:
        - Each chunk is at most chunk_size characters long.
        - Consecutive chunks share overlap characters.
        - The last chunk contains whatever remains.
        - If text is shorter than chunk_size, return [text].
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        step = self.chunk_size - self.overlap
        chunks: list[str] = []
        for start in range(0, len(text), step):
            chunk = text[start : start + self.chunk_size]
            chunks.append(chunk)
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker:
    """
    Split text into chunks of at most max_sentences_per_chunk sentences.

    Sentence detection: split on ". ", "! ", "? " or ".\n".
    Strip extra whitespace from each chunk.
    """

    def __init__(self, max_sentences_per_chunk: int = 3) -> None:
        self.max_sentences_per_chunk = max(1, max_sentences_per_chunk)

    def chunk(self, text: str) -> list[str]:
        sentences = self._split_sentences(text)
        if not sentences:
            return []

        chunks: list[str] = []
        for i in range(0, len(sentences), self.max_sentences_per_chunk):
            group = sentences[i : i + self.max_sentences_per_chunk]
            merged = " ".join(s.strip() for s in group if s.strip())
            if merged:
                chunks.append(merged)
        return chunks

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split on '. ', '! ', '? ' or '.\\n' (see class docstring)."""
        t = text.strip()
        if not t:
            return []
        normalized = t.replace(".\n", ". ")
        parts = re.split(r"(?<=[.!?])\s+", normalized)
        return [p.strip() for p in parts if p.strip()]


class RecursiveChunker:
    """
    Recursively split text using separators in priority order.

    Default separator priority:
        ["\n\n", "\n", ". ", " ", ""]
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, separators: list[str] | None = None, chunk_size: int = 500) -> None:
        self.separators = self.DEFAULT_SEPARATORS if separators is None else list(separators)
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        pieces = self._split(text, self.separators)
        return self._merge_splits(pieces)

    def _split(self, current_text: str, remaining_separators: list[str]) -> list[str]:
        """
        Recursively break text using separators in order.
        Pieces longer than chunk_size are split again with the next separators,
        or hard-split when none remain.
        """
        if len(current_text) <= self.chunk_size:
            return [current_text] if current_text else []

        if not remaining_separators:
            return self._hard_split(current_text)

        sep = remaining_separators[0]
        rest = remaining_separators[1:]

        if sep == "":
            return self._hard_split(current_text)

        if sep not in current_text:
            return self._split(current_text, rest)

        out: list[str] = []
        for part in current_text.split(sep):
            if not part:
                continue
            if len(part) <= self.chunk_size:
                out.append(part)
            else:
                out.extend(self._split(part, rest))
        return out

    def _hard_split(self, text: str) -> list[str]:
        step = self.chunk_size
        return [text[i : i + step] for i in range(0, len(text), step)]

    def _merge_splits(self, splits: list[str]) -> list[str]:
        """Combine small adjacent pieces so chunks stay under chunk_size when possible."""
        if not splits:
            return []
        merged: list[str] = []
        current = splits[0]
        for nxt in splits[1:]:
            joiner = " "
            if len(current) + len(joiner) + len(nxt) <= self.chunk_size:
                current = current + joiner + nxt
            else:
                merged.append(current)
                current = nxt
        merged.append(current)
        return merged


class LegalStructureChunker:
    """
    Chunk legal text by structural markers (chapter/article), then cap chunk size.

    Priority markers:
      - Chapter: "Chương <roman|number>"
      - Article: "Điều <number>"
    If any block is still too long, it is split with RecursiveChunker.
    """

    CHAPTER_PATTERN = r"(?=^\s*Chương\s+[IVXLCDM0-9]+\b)"
    ARTICLE_PATTERN = r"(?=^\s*Điều\s+\d+[.:]?)"

    def __init__(self, chunk_size: int = 1200, include_heading: bool = True) -> None:
        self.chunk_size = chunk_size
        self.include_heading = include_heading
        self._fallback = RecursiveChunker(chunk_size=chunk_size)

    def chunk(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []

        stage1 = self._split_keep_separator(text, self.CHAPTER_PATTERN)
        if len(stage1) <= 1:
            stage1 = [text]

        stage2: list[str] = []
        for block in stage1:
            articles = self._split_keep_separator(block, self.ARTICLE_PATTERN)
            if len(articles) <= 1:
                stage2.append(block.strip())
            else:
                stage2.extend(a.strip() for a in articles if a.strip())

        out: list[str] = []
        for block in stage2:
            if len(block) <= self.chunk_size:
                out.append(block)
            else:
                out.extend(self._fallback.chunk(block))
        return [c.strip() for c in out if c and c.strip()]

    def _split_keep_separator(self, text: str, split_pattern: str) -> list[str]:
        parts = re.split(split_pattern, text, flags=re.MULTILINE)
        chunks = [p.strip() for p in parts if p and p.strip()]
        if self.include_heading:
            return chunks
        cleaned: list[str] = []
        for c in chunks:
            c = re.sub(r"^\s*(Chương\s+[IVXLCDM0-9]+\b|Điều\s+\d+[.:]?)\s*", "", c, flags=re.MULTILINE)
            if c:
                cleaned.append(c.strip())
        return cleaned


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    cosine_similarity = dot(a, b) / (||a|| * ||b||)

    Returns 0.0 if either vector has zero magnitude.
    """
    if not vec_a or not vec_b:
        return 0.0
    na = math.sqrt(sum(x * x for x in vec_a))
    nb = math.sqrt(sum(x * x for x in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return _dot(vec_a, vec_b) / (na * nb)


class ChunkingStrategyComparator:
    """Run all built-in chunking strategies and compare their results."""

    def compare(self, text: str, chunk_size: int = 200) -> dict:
        overlap = min(50, max(0, chunk_size // 5))

        def stats(chunks: list[str]) -> dict:
            count = len(chunks)
            avg_length = sum(len(c) for c in chunks) / count if count else 0.0
            return {"count": count, "avg_length": avg_length, "chunks": chunks}

        fixed = FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
        by_sent = SentenceChunker(max_sentences_per_chunk=3)
        recursive = RecursiveChunker(chunk_size=chunk_size)

        return {
            "fixed_size": stats(fixed.chunk(text)),
            "by_sentences": stats(by_sent.chunk(text)),
            "recursive": stats(recursive.chunk(text)),
        }
