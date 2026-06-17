from __future__ import annotations

from typing import Protocol

from app.config import Settings
from app.local_models import OllamaEmbeddingsClient, OllamaGenerationClient


class EmbeddingsClient(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class GenerationClient(Protocol):
    def generate(self, prompt: str, max_tokens: int = 700, temperature: float = 0.2) -> str:
        ...


def build_embeddings_client(settings: Settings) -> EmbeddingsClient:
    provider = settings.model_provider.lower()
    if provider == "local":
        return OllamaEmbeddingsClient(settings)
    if provider == "bedrock":
        from app.bedrock import BedrockEmbeddingsClient

        return BedrockEmbeddingsClient(settings)
    raise ValueError(f"Unsupported MODEL_PROVIDER: {settings.model_provider}")


def build_generation_client(settings: Settings) -> GenerationClient:
    provider = settings.model_provider.lower()
    if provider == "local":
        return OllamaGenerationClient(settings)
    if provider == "bedrock":
        from app.bedrock import BedrockGenerationClient

        return BedrockGenerationClient(settings)
    raise ValueError(f"Unsupported MODEL_PROVIDER: {settings.model_provider}")
