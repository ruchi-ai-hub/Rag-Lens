# RAGLens Architecture

## Overview

RAGLens separates ingestion, retrieval, generation, evaluation, and observability so the same codebase can support local development and self-hosted deployment.

## Mermaid diagram

```mermaid
flowchart LR
    user["User"] --> ui["Streamlit App"]
    ui --> orchestrator["RAG Orchestrator"]

    subgraph ingest["Ingestion Path"]
        raw["Raw Documents"]
        parse["Parse + Chunk"]
        embed["Local Ollama Embeddings"]
        index["FAISS Index"]
        raw --> parse --> embed --> index
    end

    subgraph query["Online Query Path"]
        question["User Question"]
        retrieve["Semantic Retrieval"]
        prompt["Prompt Builder"]
        generate["Local Ollama Generation"]
        answer["Grounded Answer + Citations"]
        question --> retrieve --> prompt --> generate --> answer
    end

    subgraph ops["Operations"]
        logs["Structured Logs"]
        metrics["Metrics"]
        eval["Evaluation Runner"]
    end

    orchestrator --> question
    index --> retrieve
    orchestrator --> logs
    orchestrator --> metrics
    eval --> orchestrator
    answer --> ui
```

## Components

- `app/ingestion.py`: document loading, parsing, chunking
- `app/vector_store.py`: FAISS persistence and similarity search
- `app/retrieval.py`: embedding-backed retrieval interface
- `app/pipeline.py`: ingestion orchestration and citation-aware answer flow
- `app/evaluation.py`: dataset-driven evaluation runner
- `app.py`: repository entrypoint and Streamlit landing app
