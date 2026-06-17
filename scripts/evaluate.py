from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.evaluation import evaluate_dataset, write_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG evaluation on a JSONL dataset.")
    parser.add_argument("--dataset", required=True, help="Path to evaluation JSONL dataset.")
    parser.add_argument("--index-dir", default=None, help="Override index directory.")
    parser.add_argument(
        "--output",
        default="logs/evaluation_report.json",
        help="Path to save evaluation results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    if args.index_dir:
        settings.rag_index_dir = Path(args.index_dir)
    results = evaluate_dataset(settings, Path(args.dataset))
    write_report(results, Path(args.output))
    average_recall = sum(result.source_recall for result in results) / max(len(results), 1)
    grounded_rate = sum(1 for result in results if result.grounded) / max(len(results), 1)
    print(f"Evaluated {len(results)} examples")
    print(f"Average source recall: {average_recall:.2f}")
    print(f"Grounded response rate: {grounded_rate:.2f}")
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
