from pathlib import Path

from app.ingestion import build_chunks, chunk_text, title_from_path
from app.pipeline import build_query_aware_excerpt, parse_rerank_order
from app.types import DocumentChunk
from app.uploads import UploadedDocument, build_upload_manifest, manifest_changed, write_manifest
from app.vector_store import FaissVectorStore


def test_chunk_text_preserves_overlap() -> None:
    chunks = chunk_text("a" * 50, chunk_size=20, chunk_overlap=5)
    assert len(chunks) == 3
    assert chunks[0][-5:] == chunks[1][:5]


def test_build_chunks_for_text_file(tmp_path: Path) -> None:
    source = tmp_path / "policy.txt"
    source.write_text("Enterprise retrieval systems need citations and observability.", encoding="utf-8")
    chunks = build_chunks(source, chunk_size=25, chunk_overlap=5)
    assert chunks
    assert chunks[0].source_path.endswith("policy.txt")


def test_title_from_numbered_research_paper_filename() -> None:
    title = title_from_path(Path("01_Original_RAG_Lewis_et_al_2020.pdf"))
    assert title == "Original RAG Lewis et al 2020"


def test_parse_rerank_order_deduplicates_and_bounds() -> None:
    assert parse_rerank_order("3, 1, 3, 99, 2", candidate_count=3) == [3, 1, 2]


def test_query_aware_excerpt_keeps_matching_evidence() -> None:
    text = "A" * 500 + " Guided customers using PyTorch and TensorFlow for model tuning."
    excerpt = build_query_aware_excerpt(text, "what did she do in TensorFlow", max_chars=120)
    assert "TensorFlow" in excerpt
    assert excerpt.startswith("...")


def test_upload_manifest_detects_content_changes(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    first = build_upload_manifest([UploadedDocument("../paper.pdf", b"first")])
    second = build_upload_manifest([UploadedDocument("../paper.pdf", b"second")])

    assert first[0]["file_name"] == "paper.pdf"
    assert manifest_changed(manifest_path, first)
    write_manifest(manifest_path, first)
    assert not manifest_changed(manifest_path, first)
    assert manifest_changed(manifest_path, second)


def test_text_search_prefers_action_context(tmp_path: Path) -> None:
    store = FaissVectorStore(tmp_path)
    chunks = [
        DocumentChunk(
            chunk_id="skills",
            text="AI frameworks include PyTorch and TensorFlow.",
            source_path="resume.pdf",
        ),
        DocumentChunk(
            chunk_id="action",
            text="Guided customers in training models using TensorFlow.",
            source_path="resume.pdf",
        ),
    ]
    store.save(chunks, [[1.0, 0.0], [0.0, 1.0]])
    results = store.search_text("what she did in TensorFlow", top_k=2)
    assert results[0].chunk.chunk_id == "action"
