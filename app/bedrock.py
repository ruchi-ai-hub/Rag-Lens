from __future__ import annotations

import json
from typing import Any

from app.config import Settings


def build_bedrock_runtime(settings: Settings):
    import boto3
    from botocore.config import Config

    session_kwargs: dict[str, Any] = {"region_name": settings.aws_region}
    if settings.aws_profile:
        session_kwargs["profile_name"] = settings.aws_profile
    session = boto3.Session(**session_kwargs)
    return session.client(
        "bedrock-runtime",
        config=Config(retries={"max_attempts": 5, "mode": "standard"}),
    )


class BedrockEmbeddingsClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = build_bedrock_runtime(settings)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            response = self.client.invoke_model(
                modelId=self.settings.bedrock_embed_model_id,
                body=json.dumps({"inputText": text}),
            )
            payload = json.loads(response["body"].read())
            vector = payload.get("embedding") or payload.get("embeddingOutput", {}).get("embedding")
            if not vector:
                raise ValueError("Embedding vector missing from Bedrock response.")
            vectors.append(vector)
        return vectors


class BedrockGenerationClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = build_bedrock_runtime(settings)

    def generate(self, prompt: str, max_tokens: int = 700, temperature: float = 0.2) -> str:
        model_id = self.settings.bedrock_generation_model_id
        if "anthropic.claude-3" in model_id:
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            }
            response = self.client.invoke_model(modelId=model_id, body=json.dumps(request_body))
            payload = json.loads(response["body"].read())
            return "".join(block["text"] for block in payload["content"] if block["type"] == "text").strip()

        request_body = {
            "inputText": prompt,
            "textGenerationConfig": {
                "maxTokenCount": max_tokens,
                "temperature": temperature,
            },
        }
        response = self.client.invoke_model(modelId=model_id, body=json.dumps(request_body))
        payload = json.loads(response["body"].read())
        results = payload.get("results", [])
        if not results:
            raise ValueError("Generation output missing from Bedrock response.")
        return results[0]["outputText"].strip()
