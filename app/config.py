from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    model_provider: str = Field(default="local", alias="MODEL_PROVIDER")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_embed_model_id: str = Field(
        default="nomic-embed-text",
        alias="OLLAMA_EMBED_MODEL_ID",
    )
    ollama_generation_model_id: str = Field(
        default="llama3.1:8b",
        alias="OLLAMA_GENERATION_MODEL_ID",
    )
    aws_region: str = Field(default="us-east-1", alias="AWS_REGION")
    aws_profile: str | None = Field(default=None, alias="AWS_PROFILE")
    bedrock_embed_model_id: str = Field(
        default="amazon.titan-embed-text-v2:0",
        alias="BEDROCK_EMBED_MODEL_ID",
    )
    bedrock_generation_model_id: str = Field(
        default="anthropic.claude-3-sonnet-20240229-v1:0",
        alias="BEDROCK_GENERATION_MODEL_ID",
    )
    rag_index_dir: Path = Field(default=Path("data/processed"), alias="RAG_INDEX_DIR")
    rag_log_dir: Path = Field(default=Path("logs"), alias="RAG_LOG_DIR")
    rag_chunk_size: int = Field(default=1200, alias="RAG_CHUNK_SIZE")
    rag_chunk_overlap: int = Field(default=200, alias="RAG_CHUNK_OVERLAP")
    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    rag_max_context_chunks: int = Field(default=5, alias="RAG_MAX_CONTEXT_CHUNKS")
    rag_rerank_enabled: bool = Field(default=True, alias="RAG_RERANK_ENABLED")
    rag_rerank_candidates: int = Field(default=20, alias="RAG_RERANK_CANDIDATES")


def get_settings() -> Settings:
    return Settings()
