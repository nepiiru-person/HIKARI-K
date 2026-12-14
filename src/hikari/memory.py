"""HIMA: hierarchical memory for inputs beyond the model's native 262k window.

This is explicitly *retrieval*, not full attention. It chunks a document, ranks
chunks with BM25 (and optional neighbor expansion), then asks the model to answer
from the selected evidence with citations. It keeps VRAM flat regardless of
document size.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from .client import LlamaClient

_WORD = re.compile(r"[A-Za-z0-9_]+")


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


@dataclass
class Chunk:
    index: int
    text: str
    tokens: int
    tf: dict[str, int] = field(default_factory=dict)
    length: int = 0


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.avg = sum(c.length for c in chunks) / max(1, len(chunks))
        df: dict[str, int] = {}
        for c in chunks:
            for w in c.tf:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (len(chunks) - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def score(self, query: str, idx: int) -> float:
        q = words(query)
        c = self.chunks[idx]
        s = 0.0
        for w in q:
            if w not in c.tf:
                continue
            idf = self.idf.get(w, 0.0)
            tf = c.tf[w]
            s += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * c.length / self.avg))
        return s

    def top(self, query: str, k: int = 6) -> list[int]:
        ranked = sorted(range(len(self.chunks)), key=lambda i: self.score(query, i), reverse=True)
        return [i for i in ranked[:k] if self.score(query, i) > 0] or ranked[:k]


class HikariMemory:
    def __init__(self, client: LlamaClient, chunk_chars: int = 4000, overlap: int = 300):
        self.client = client
        self.chunk_chars = chunk_chars
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self.title = ""

    def ingest(self, text: str, title: str = "document") -> None:
        """Character chunking keeps ingestion instant; token counts are estimates.

        This is intentional: HIMA is a retrieval layer, so exact token boundaries
        are not required. Native attention is used for inputs within 262k.
        """
        self.title = title
        self.chunks = []
        step = max(1, self.chunk_chars - self.overlap)
        for i, start in enumerate(range(0, len(text), step)):
            body = text[start : start + self.chunk_chars]
            if not body.strip():
                continue
            tf: dict[str, int] = {}
            ws = words(body)
            for w in ws:
                tf[w] = tf.get(w, 0) + 1
            self.chunks.append(Chunk(len(self.chunks), body, int(len(body) / 3.5), tf, len(ws)))

    def ingest_file(self, path: Path) -> None:
        self.ingest(path.read_text(encoding="utf-8", errors="replace"), title=path.name)

    def answer(self, question: str, top_k: int = 6, max_tokens: int = 512) -> dict:
        bm25 = BM25(self.chunks)
        picked = bm25.top(question, top_k)
        # Expand hits with neighbors, then keep the highest-scoring evidence first
        # until the context budget is full. Truncating in document order can drop
        # the very chunk that answers the question.
        scores: dict[int, float] = {}
        for i in picked:
            s = bm25.score(question, i)
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(self.chunks):
                    scores[j] = max(scores.get(j, 0.0), s)
        ordered = sorted(scores, key=lambda j: scores[j], reverse=True)
        budget = 150_000
        chosen = []
        used = 0
        for j in ordered:
            text = self.chunks[j].text
            if used + len(text) > budget and chosen:
                continue
            chosen.append(j)
            used += len(text)
        context = "\n\n".join(f"[chunk {self.chunks[j].index}]\n{self.chunks[j].text}" for j in chosen)
        prompt = (
            f"You are answering questions about a long document titled {self.title!r}.\n"
            f"Only use the evidence below. Cite chunk numbers like [chunk 3]. "
            f"If the answer is absent, say so.\n\nEVIDENCE:\n{context}\n\nQUESTION: {question}"
        )
        res = self.client.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=0.0, enable_thinking=False,
        )
        return {
            "answer": res.content,
            "chunks": chosen,
            "chunks_total": len(self.chunks),
            "doc_tokens": sum(c.tokens for c in self.chunks),
            "prompt_tokens": res.prompt_tokens,
            "elapsed_s": round(res.elapsed_s, 2),
        }

    def save_index(self, path: Path) -> None:
        import json
        path.write_text(json.dumps({
            "title": self.title,
            "chunk_chars": self.chunk_chars,
            "chunks": [{"index": c.index, "tokens": c.tokens, "text": c.text} for c in self.chunks],
        }, ensure_ascii=False), encoding="utf-8")
