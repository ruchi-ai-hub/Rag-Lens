from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class MetricsCollector:
    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics.jsonl"

    def emit(self, metric_name: str, value: float, dimensions: dict[str, str]) -> None:
        record = {
            "metric_name": metric_name,
            "value": value,
            "dimensions": dimensions,
            "timestamp_ms": int(time.time() * 1000),
        }
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def new_trace_id() -> str:
    return str(uuid.uuid4())


@contextmanager
def timed_metric(
    collector: MetricsCollector,
    metric_name: str,
    dimensions: dict[str, str],
) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        collector.emit(metric_name, elapsed_ms, dimensions)
