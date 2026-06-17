from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source_path: str
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float


@dataclass
class Citation:
    chunk_id: str
    source_path: str
    excerpt: str
    page_number: int | None = None
    title: str | None = None
    score: float | None = None


@dataclass
class RAGResponse:
    answer: str
    citations: list[Citation]
    prompt: str
    trace_id: str
    selected_sources: list[str] = field(default_factory=list)


@dataclass
class EvaluationExample:
    question: str
    answer: str
    sources: list[str] = field(default_factory=list)


def normalize_source_path(path: str | Path) -> str:
    return Path(path).as_posix()
