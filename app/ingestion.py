from __future__ import annotations

import hashlib
import re
from pathlib import Path

from PyPDF2 import PdfReader
from docx import Document as DocxDocument

from app.types import DocumentChunk, normalize_source_path


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def title_from_path(path: Path) -> str:
    title = path.stem
    title = re.sub(r"^\d+[_\-\s]+", "", title)
    title = title.replace("_", " ").replace("-", " ")
    title = re.sub(r"\s+", " ", title).strip()
    return title or path.stem


def read_document(path: Path) -> list[tuple[int | None, str]]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return [(index + 1, page.extract_text() or "") for index, page in enumerate(reader.pages)]
    if suffix == ".docx":
        document = DocxDocument(str(path))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        return [(None, text)]
    raise ValueError(f"Unsupported file type: {path.suffix}")


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = max(0, end - chunk_overlap)
    return chunks


def build_chunks(path: Path, chunk_size: int, chunk_overlap: int) -> list[DocumentChunk]:
    chunk_records: list[DocumentChunk] = []
    for page_number, content in read_document(path):
        for ordinal, chunk_text_value in enumerate(chunk_text(content, chunk_size, chunk_overlap)):
            chunk_hash = hashlib.sha1(
                f"{path.as_posix()}::{page_number}::{ordinal}::{chunk_text_value}".encode("utf-8")
            ).hexdigest()[:16]
            chunk_records.append(
                DocumentChunk(
                    chunk_id=chunk_hash,
                    text=chunk_text_value,
                    source_path=normalize_source_path(path),
                    page_number=page_number,
                    metadata={
                        "ordinal": ordinal,
                        "title": title_from_path(path),
                        "file_name": path.name,
                    },
                )
            )
    return chunk_records


def discover_documents(source_dir: Path) -> list[Path]:
    documents: list[Path] = []
    for path in source_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents.append(path)
    return sorted(documents)
