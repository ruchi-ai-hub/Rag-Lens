# Architecture Diagram

```mermaid
flowchart TB
    source["Enterprise Documents"] --> parser["Document Parser"]
    parser --> chunker["Chunking + Metadata"]
    chunker --> embed["Local Ollama Embeddings"]
    embed --> faiss["FAISS Vector Index"]

    user["Streamlit User"] --> app["RAG Assistant Service"]
    app --> retrieve["Top-K Retrieval"]
    retrieve --> faiss
    retrieve --> prompt["Prompt Builder with Citation Tags"]
    prompt --> llm["Local Ollama Generation Model"]
    llm --> response["Grounded Answer"]
    response --> user

    app --> logs["Structured Logs"]
    app --> metrics["Metrics JSONL"]
    evaluator["Evaluation Runner"] --> app
```
