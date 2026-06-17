# RAGLens

RAGLens is a fully local document question-answering assistant. It lets users upload documents, automatically indexes them, and answers questions with citations using Ollama, FAISS, and Streamlit.

The project is designed for private document exploration rather than a managed enterprise RAG platform. Documents, embeddings, retrieval, reranking, and answer generation all run locally by default.

## Features

- Local embeddings with Ollama `nomic-embed-text`
- Local answer generation and reranking with Ollama `llama3.1:8b`
- FAISS vector search for semantic retrieval
- Hybrid retrieval that combines vector search with exact keyword matching
- Query-aware evidence excerpts so important terms are not clipped out
- Automatic indexing when users upload documents
- Document-level filtering in the sidebar
- Citation-aware answers with source title, page, path, and retrieval score
- Optional Bedrock provider path for cloud-backed comparison
- Structured logs, metrics, and evaluation utilities

Supported document types:

```text
.pdf
.txt
.md
.docx
```

Text-based PDFs work best. Scanned PDFs need OCR before upload.

## Quick Start

Install Ollama and pull the local models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
```

Set up Python:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run RAGLens:

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

Then upload documents in the sidebar. RAGLens automatically indexes uploaded files and shows `Ready` when the knowledge base is searchable.

## Self-Serve Flow

```text
Upload documents
  -> save to data/raw/uploads/
  -> detect whether files changed
  -> parse, chunk, embed, and index
  -> write FAISS index and metadata
  -> ask questions with citations
```

Uploaded files become the active knowledge base. If the same files are uploaded again, RAGLens uses an upload manifest to avoid unnecessary re-indexing.

To manually index a folder instead:

```bash
python scripts/ingest.py --source-dir data/raw
```

## How The RAG Architecture Improved

The project evolved from a basic RAG prototype into a stronger local document assistant through these steps:

1. **Basic semantic RAG**
   The initial flow was document parsing, chunking, embedding, FAISS retrieval, and answer generation.

2. **Fully local model stack**
   Bedrock calls were replaced as the default path with Ollama models, keeping embeddings and generation on the local machine.

3. **Metadata-aware citations**
   Ingestion now stores source path, page number, title, file name, and chunk ordinal. This improves citations, source filtering, and prompt context.

4. **Document filtering**
   The UI can restrict retrieval to selected documents, reducing cross-document noise.

5. **LLM reranking**
   FAISS retrieves a wider candidate set, then the local LLM reranks chunks by usefulness before final answer generation.

6. **Automatic upload indexing**
   Users no longer need to run ingestion manually. Uploading documents triggers indexing behind the scenes.

7. **Hybrid retrieval**
   Semantic vector search is combined with exact keyword matching, which helps with specific terms such as framework names, product names, or acronyms.

8. **Query-aware evidence excerpts**
   Instead of blindly sending the first part of each chunk, RAGLens centers evidence around query terms. This prevents relevant sentences from being clipped out before generation.

9. **Cleaner session behavior**
   Previous answers can be cleared, and history is reset when uploads are re-indexed so stale citations do not confuse users.

Current retrieval flow:

```text
User question
  -> Ollama query embedding
  -> FAISS semantic candidates
  -> lexical keyword candidates
  -> merged candidate pool
  -> local LLM reranking
  -> query-aware evidence excerpts
  -> final grounded answer with citations
```

## Configuration

Local mode is the default:

```bash
MODEL_PROVIDER=local
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL_ID=nomic-embed-text
OLLAMA_GENERATION_MODEL_ID=llama3.1:8b
RAG_INDEX_DIR=data/processed
RAG_LOG_DIR=logs
RAG_CHUNK_SIZE=1200
RAG_CHUNK_OVERLAP=200
RAG_TOP_K=5
RAG_MAX_CONTEXT_CHUNKS=5
RAG_RERANK_ENABLED=true
RAG_RERANK_CANDIDATES=20
```

Copy `.env.example` to `.env` if you want to override defaults.

Set these only if you switch `MODEL_PROVIDER=bedrock`:

```bash
AWS_REGION=us-east-1
AWS_PROFILE=default
BEDROCK_EMBED_MODEL_ID=amazon.titan-embed-text-v2:0
BEDROCK_GENERATION_MODEL_ID=anthropic.claude-3-sonnet-20240229-v1:0
```

## Repository Structure

```text
raglens/
├── README.md
├── requirements.txt
├── app.py
├── architecture.md
├── app/
│   ├── config.py
│   ├── ingestion.py
│   ├── local_models.py
│   ├── model_clients.py
│   ├── pipeline.py
│   ├── retrieval.py
│   ├── types.py
│   ├── uploads.py
│   └── vector_store.py
├── scripts/
│   ├── ingest.py
│   └── evaluate.py
├── docs/
│   ├── architecture.md
│   └── deployment.md
├── data/
│   ├── raw/
│   └── processed/
├── logs/
└── tests/
    └── test_ingestion.py
```

Generated files are intentionally ignored:

```text
data/raw/*
data/processed/*
logs/*
.venv/
.pytest_cache/
__pycache__/
```

The `.gitkeep` files preserve empty runtime directories.

## Tests

```bash
python -m pytest
```

