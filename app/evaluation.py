from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from app.config import Settings
from app.pipeline import RAGAssistant
from app.types import EvaluationExample


@dataclass
class EvaluationResult:
    question: str
    expected_answer: str
    generated_answer: str
    expected_sources: list[str]
    retrieved_sources: list[str]
    source_recall: float
    citation_count: int
    grounded: bool


def load_dataset(dataset_path: Path) -> list[EvaluationExample]:
    examples: list[EvaluationExample] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        examples.append(
            EvaluationExample(
                question=payload["question"],
                answer=payload["answer"],
                sources=payload.get("sources", []),
            )
        )
    return examples


def evaluate_dataset(settings: Settings, dataset_path: Path) -> list[EvaluationResult]:
    assistant = RAGAssistant(settings)
    results: list[EvaluationResult] = []
    for example in load_dataset(dataset_path):
        response = assistant.answer(example.question)
        retrieved_sources = sorted({citation.source_path for citation in response.citations})
        expected_sources = sorted(example.sources)
        overlap = len(set(expected_sources) & set(retrieved_sources))
        source_recall = overlap / len(expected_sources) if expected_sources else 0.0
        grounded = bool(response.citations) and all(token in response.answer for token in ["[C1]"] if response.citations)
        results.append(
            EvaluationResult(
                question=example.question,
                expected_answer=example.answer,
                generated_answer=response.answer,
                expected_sources=expected_sources,
                retrieved_sources=retrieved_sources,
                source_recall=source_recall,
                citation_count=len(response.citations),
                grounded=grounded,
            )
        )
    return results


def write_report(results: list[EvaluationResult], output_path: Path) -> None:
    serializable = [asdict(result) for result in results]
    output_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
