from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.pipeline import IngestionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest documents into the FAISS index.")
    parser.add_argument("--source-dir", default="data/raw", help="Directory containing source documents.")
    parser.add_argument("--index-dir", default=None, help="Override index directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    if args.index_dir:
        settings.rag_index_dir = Path(args.index_dir)
    pipeline = IngestionPipeline(settings)
    chunks = pipeline.run(Path(args.source_dir))
    print(f"Indexed {chunks} chunks into {settings.rag_index_dir}")


if __name__ == "__main__":
    main()
