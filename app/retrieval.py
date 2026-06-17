from __future__ import annotations

from app.config import Settings
from app.model_clients import build_embeddings_client
from app.types import RetrievedChunk
from app.vector_store import FaissVectorStore


class Retriever:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embeddings_client = build_embeddings_client(settings)
        self.vector_store = FaissVectorStore(settings.rag_index_dir)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_paths: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        limit = top_k or self.settings.rag_top_k
        embedding = self.embeddings_client.embed_texts([query])[0]
        semantic_results = self.vector_store.search(
            embedding,
            limit,
            source_paths=source_paths,
        )
        lexical_results = self.vector_store.search_text(query, limit, source_paths=source_paths)
        merged: list[RetrievedChunk] = []
        seen_chunk_ids: set[str] = set()
        for result in [*lexical_results, *semantic_results]:
            if result.chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(result.chunk.chunk_id)
            merged.append(result)
        return merged[:limit]

    def list_sources(self) -> list[dict[str, str]]:
        return self.vector_store.list_sources()
