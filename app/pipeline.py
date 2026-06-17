from __future__ import annotations

import re
from pathlib import Path

from app.config import Settings
from app.ingestion import build_chunks, discover_documents
from app.logging_utils import configure_logging
from app.model_clients import build_embeddings_client, build_generation_client
from app.observability import MetricsCollector, new_trace_id, timed_metric
from app.retrieval import Retriever
from app.types import Citation, DocumentChunk, RAGResponse
from app.vector_store import FaissVectorStore


SYSTEM_PROMPT = """You are a local document retrieval assistant.
Answer only from the provided context.
If the context is insufficient, say that you do not have enough grounded information.
For every material claim, reference citation tags like [C1], [C2].
"""


RERANK_PROMPT = """Rank the evidence chunks by usefulness for answering the question.
Return only chunk numbers in best-to-worst order, separated by commas.
Do not explain your ranking.
Prefer chunks that directly answer the question over chunks that merely list related keywords.
For questions about what a person did, prefer action/accomplishment statements over skills lists.

Question: {question}

Chunks:
{chunks}

Ranking:"""


def parse_rerank_order(text: str, candidate_count: int) -> list[int]:
    order: list[int] = []
    for value in re.findall(r"\d+", text):
        index = int(value)
        if 1 <= index <= candidate_count and index not in order:
            order.append(index)
    return order


def build_query_aware_excerpt(text: str, question: str, max_chars: int = 900) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned

    query_terms = [
        term.lower()
        for term in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{3,}", question)
        if term.lower() not in {"what", "where", "when", "which", "done", "about"}
    ]
    lower_text = cleaned.lower()
    matched_positions = [
        lower_text.find(term)
        for term in query_terms
        if lower_text.find(term) >= 0
    ]
    if not matched_positions:
        return cleaned[:max_chars].strip()

    midpoint = min(matched_positions)
    start = max(0, midpoint - max_chars // 3)
    end = min(len(cleaned), start + max_chars)
    start = max(0, end - max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(cleaned) else ""
    return f"{prefix}{cleaned[start:end].strip()}{suffix}"


class IngestionPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embeddings_client = build_embeddings_client(settings)
        self.vector_store = FaissVectorStore(settings.rag_index_dir)
        self.logger = configure_logging(settings.rag_log_dir)
        self.metrics = MetricsCollector(settings.rag_log_dir)

    def run(self, source_dir: Path) -> int:
        documents = discover_documents(source_dir)
        if not documents:
            raise FileNotFoundError(f"No supported documents found under {source_dir}")

        all_chunks: list[DocumentChunk] = []
        for path in documents:
            all_chunks.extend(
                build_chunks(path, self.settings.rag_chunk_size, self.settings.rag_chunk_overlap)
            )

        if not all_chunks:
            raise ValueError("No chunks produced during ingestion.")

        with timed_metric(self.metrics, "ingestion.embedding_latency_ms", {"stage": "ingestion"}):
            embeddings = self.embeddings_client.embed_texts([chunk.text for chunk in all_chunks])

        self.vector_store.save(all_chunks, embeddings)
        self.logger.info(
            "Completed ingestion.",
            extra={
                "event": "ingestion_completed",
                "extra_fields": {"documents": len(documents), "chunks": len(all_chunks)},
            },
        )
        return len(all_chunks)


class RAGAssistant:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.retriever = Retriever(settings)
        self.generator = build_generation_client(settings)
        self.logger = configure_logging(settings.rag_log_dir)
        self.metrics = MetricsCollector(settings.rag_log_dir)

    def answer(self, question: str, source_paths: list[str] | None = None) -> RAGResponse:
        trace_id = new_trace_id()
        candidate_count = (
            max(self.settings.rag_top_k, self.settings.rag_rerank_candidates)
            if self.settings.rag_rerank_enabled
            else self.settings.rag_top_k
        )

        with timed_metric(self.metrics, "rag.retrieve_latency_ms", {"stage": "retrieve"}):
            retrieved = self.retriever.retrieve(
                question,
                candidate_count,
                source_paths=source_paths,
            )

        reranked = self._rerank(question, retrieved)
        citations = self._build_citations(
            question,
            reranked[: self.settings.rag_max_context_chunks],
        )
        prompt = self._build_prompt(question, citations)

        with timed_metric(self.metrics, "rag.generate_latency_ms", {"stage": "generate"}):
            answer = self.generator.generate(prompt)

        self.logger.info(
            "Answered question.",
            extra={
                "trace_id": trace_id,
                "event": "rag_answered",
                "extra_fields": {
                    "question": question,
                    "retrieved_chunks": len(retrieved),
                    "rerank_enabled": self.settings.rag_rerank_enabled,
                    "citations": len(citations),
                    "selected_sources": source_paths or [],
                },
            },
        )
        return RAGResponse(
            answer=answer,
            citations=citations,
            prompt=prompt,
            trace_id=trace_id,
            selected_sources=source_paths or [],
        )

    def list_sources(self) -> list[dict[str, str]]:
        return self.retriever.list_sources()

    def _rerank(self, question: str, chunks):
        if not self.settings.rag_rerank_enabled or len(chunks) <= 1:
            return chunks

        prompt = self._build_rerank_prompt(question, chunks)
        with timed_metric(self.metrics, "rag.rerank_latency_ms", {"stage": "rerank"}):
            raw_order = self.generator.generate(prompt, max_tokens=80, temperature=0.0)

        order = parse_rerank_order(raw_order, len(chunks))
        if not order:
            self.logger.warning(
                "Reranker returned no usable order.",
                extra={"event": "rerank_fallback", "extra_fields": {"raw_order": raw_order}},
            )
            return chunks

        by_rank = [chunks[index - 1] for index in order]
        ranked_ids = {index - 1 for index in order}
        by_rank.extend(chunk for index, chunk in enumerate(chunks) if index not in ranked_ids)
        return by_rank

    def _build_rerank_prompt(self, question: str, chunks) -> str:
        chunk_blocks = []
        for index, retrieved_chunk in enumerate(chunks, start=1):
            chunk = retrieved_chunk.chunk
            title = chunk.metadata.get("title") or chunk.source_path
            page_text = f", page {chunk.page_number}" if chunk.page_number else ""
            excerpt = chunk.text[:700].strip()
            chunk_blocks.append(
                f"{index}. title={title}{page_text}, score={retrieved_chunk.score:.3f}\n{excerpt}"
            )
        return RERANK_PROMPT.format(question=question, chunks="\n\n".join(chunk_blocks))

    def _build_citations(self, question: str, chunks) -> list[Citation]:
        citations: list[Citation] = []
        for index, retrieved_chunk in enumerate(chunks, start=1):
            excerpt = build_query_aware_excerpt(retrieved_chunk.chunk.text, question)
            citations.append(
                Citation(
                    chunk_id=f"C{index}",
                    source_path=retrieved_chunk.chunk.source_path,
                    excerpt=excerpt,
                    page_number=retrieved_chunk.chunk.page_number,
                    title=retrieved_chunk.chunk.metadata.get("title"),
                    score=retrieved_chunk.score,
                )
            )
        return citations

    def _build_prompt(self, question: str, citations: list[Citation]) -> str:
        context_blocks = []
        for citation in citations:
            page_text = f" page={citation.page_number}" if citation.page_number else ""
            title_text = f" title={citation.title}" if citation.title else ""
            context_blocks.append(
                f"[{citation.chunk_id}] source={citation.source_path}{title_text}{page_text}\n"
                f"{citation.excerpt}"
            )
        context = "\n\n".join(context_blocks)
        return f"{SYSTEM_PROMPT}\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
