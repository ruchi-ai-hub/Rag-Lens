from __future__ import annotations

import json
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from app.config import Settings


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.ollama_base_url.rstrip("/")

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise OllamaError(
                "Could not reach Ollama. Start it locally and pull the configured models."
            ) from exc


class OllamaEmbeddingsClient(OllamaClient):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self._post(
            "/api/embed",
            {"model": self.settings.ollama_embed_model_id, "input": texts},
        )
        embeddings = response.get("embeddings")
        if not embeddings:
            raise OllamaError("Embedding vectors missing from Ollama response.")
        return embeddings


class OllamaGenerationClient(OllamaClient):
    def generate(self, prompt: str, max_tokens: int = 700, temperature: float = 0.2) -> str:
        response = self._post(
            "/api/generate",
            {
                "model": self.settings.ollama_generation_model_id,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                },
            },
        )
        text = response.get("response", "").strip()
        if not text:
            raise OllamaError("Generation output missing from Ollama response.")
        return text
