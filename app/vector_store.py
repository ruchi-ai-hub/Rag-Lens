from __future__ import annotations

import json
import re
from pathlib import Path

import faiss
import numpy as np

from app.types import DocumentChunk, RetrievedChunk


class FaissVectorStore:
    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.index_path = index_dir / "faiss.index"
        self.metadata_path = index_dir / "metadata.json"
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def save(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if not embeddings:
            raise ValueError("Embeddings cannot be empty.")
        matrix = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(self.index_path))
        payload = [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source_path": chunk.source_path,
                "page_number": chunk.page_number,
                "metadata": chunk.metadata,
            }
            for chunk in chunks
        ]
        self.metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> tuple[faiss.Index, list[DocumentChunk]]:
        if not self.index_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError("Vector index not found. Run ingestion first.")
        index = faiss.read_index(str(self.index_path))
        raw_metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        chunks = [
            DocumentChunk(
                chunk_id=item["chunk_id"],
                text=item["text"],
                source_path=item["source_path"],
                page_number=item.get("page_number"),
                metadata=item.get("metadata", {}),
            )
            for item in raw_metadata
        ]
        return index, chunks

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        source_paths: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        index, chunks = self.load()
        query = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(query)
        search_k = index.ntotal if source_paths else top_k
        scores, positions = index.search(query, search_k)
        allowed_sources = set(source_paths or [])
        results: list[RetrievedChunk] = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            chunk = chunks[position]
            if allowed_sources and chunk.source_path not in allowed_sources:
                continue
            results.append(RetrievedChunk(chunk=chunk, score=float(score)))
            if len(results) >= top_k:
                break
        return results

    def search_text(
        self,
        query: str,
        top_k: int,
        source_paths: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        _, chunks = self.load()
        allowed_sources = set(source_paths or [])
        query_terms = [
            term.lower()
            for term in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{2,}", query)
            if term.lower()
            not in {
                "the",
                "what",
                "where",
                "when",
                "which",
                "about",
                "done",
                "did",
                "does",
                "has",
                "have",
                "had",
                "she",
                "her",
                "his",
                "him",
                "they",
                "them",
                "for",
                "with",
                "using",
            }
        ]
        if not query_terms:
            return []

        results: list[RetrievedChunk] = []
        for chunk in chunks:
            if allowed_sources and chunk.source_path not in allowed_sources:
                continue
            text = chunk.text.lower()
            matches = sum(1 for term in query_terms if term in text)
            if not matches:
                continue
            action_bonus = int(
                any(
                    term in text
                    for term in [
                        "guided",
                        "built",
                        "designed",
                        "implemented",
                        "trained",
                        "fine-tuning",
                        "fine tuning",
                    ]
                )
            )
            score = matches + (0.25 * action_bonus)
            results.append(RetrievedChunk(chunk=chunk, score=float(score)))

        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]

    def list_sources(self) -> list[dict[str, str]]:
        _, chunks = self.load()
        sources: dict[str, str] = {}
        for chunk in chunks:
            sources.setdefault(
                chunk.source_path,
                str(chunk.metadata.get("title") or Path(chunk.source_path).stem),
            )
        return [
            {"source_path": source_path, "title": title}
            for source_path, title in sorted(sources.items(), key=lambda item: item[1].lower())
        ]
