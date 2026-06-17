from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.config import get_settings
from app.pipeline import IngestionPipeline, RAGAssistant
from app.uploads import (
    UploadedDocument,
    build_upload_manifest,
    manifest_changed,
    save_uploaded_documents,
    write_manifest,
)


settings = get_settings()
assistant = RAGAssistant(settings)
ingestion_pipeline = IngestionPipeline(settings)

st.set_page_config(page_title="RAGLens", page_icon="AI", layout="wide")

st.title("RAGLens")
st.caption("Local document search and question answering with citations")

with st.sidebar:
    st.subheader("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload source documents",
        type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        ingest_root = Path("data/raw/uploads")
        manifest_path = settings.rag_index_dir / "upload_manifest.json"
        documents = [
            UploadedDocument(uploaded_file.name, bytes(uploaded_file.getbuffer()))
            for uploaded_file in uploaded_files
        ]
        manifest = build_upload_manifest(documents)
        if manifest_changed(manifest_path, manifest):
            with st.spinner("Indexing uploaded documents..."):
                try:
                    save_uploaded_documents(documents, ingest_root)
                    chunk_count = ingestion_pipeline.run(ingest_root)
                    write_manifest(manifest_path, manifest)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.session_state.history = []
                    st.success(f"Ready. Indexed {chunk_count} chunks.")
        else:
            st.success("Ready. Uploaded documents are already indexed.")

    st.divider()
    st.subheader("Scope")
    try:
        indexed_sources = assistant.list_sources()
    except FileNotFoundError:
        indexed_sources = []
        st.caption("No index found yet. Ingest documents first.")
    source_options = {source["title"]: source["source_path"] for source in indexed_sources}
    selected_titles = st.multiselect(
        "Documents to search",
        options=list(source_options),
        placeholder="All indexed documents",
    )
    selected_source_paths = [source_options[title] for title in selected_titles]

    st.divider()
    st.write(f"Model provider: `{settings.model_provider}`")
    st.write(f"Index directory: `{settings.rag_index_dir}`")
    st.write(f"Reranking: `{'on' if settings.rag_rerank_enabled else 'off'}`")
    if settings.rag_rerank_enabled:
        st.write(f"Rerank candidates: `{settings.rag_rerank_candidates}`")
    if settings.model_provider.lower() == "local":
        st.write(f"Ollama URL: `{settings.ollama_base_url}`")
        st.write(f"Generation model: `{settings.ollama_generation_model_id}`")
        st.write(f"Embedding model: `{settings.ollama_embed_model_id}`")
    else:
        st.write(f"Generation model: `{settings.bedrock_generation_model_id}`")
        st.write(f"Embedding model: `{settings.bedrock_embed_model_id}`")

if "history" not in st.session_state:
    st.session_state.history = []

if st.session_state.history and st.button("Clear previous answers", use_container_width=True):
    st.session_state.history = []
    st.rerun()

question = st.text_area(
    "Ask a grounded question",
    height=120,
    placeholder="What does the onboarding policy say about access reviews?",
)

if st.button("Generate answer", type="primary", use_container_width=True):
    if not question.strip():
        st.warning("Enter a question before running retrieval.")
    else:
        with st.spinner("Retrieving evidence and generating answer..."):
            try:
                response = assistant.answer(question, source_paths=selected_source_paths)
            except Exception as exc:
                st.error(str(exc))
            else:
                st.session_state.history.insert(0, response)

for index, response in enumerate(st.session_state.history):
    st.subheader(f"Response {index + 1}")
    st.write(response.answer)
    st.caption(f"Trace ID: {response.trace_id}")
    if response.selected_sources:
        st.caption(f"Scoped to {len(response.selected_sources)} selected source(s).")
    st.markdown("**Citations**")
    for citation in response.citations:
        page_text = f" (page {citation.page_number})" if citation.page_number else ""
        score_text = f" score={citation.score:.3f}" if citation.score is not None else ""
        title = citation.title or citation.source_path
        preview = citation.excerpt[:900].strip()
        if len(citation.excerpt) > 900:
            preview = f"{preview}..."
        st.markdown(
            f"- `{citation.chunk_id}` **{title}**{page_text} `{citation.source_path}`"
            f"{score_text}: {preview}"
        )
    with st.expander("Prompt used"):
        st.code(response.prompt)
