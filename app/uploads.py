from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class UploadedDocument:
    name: str
    content: bytes

    @property
    def safe_name(self) -> str:
        return Path(self.name).name


def build_upload_manifest(documents: list[UploadedDocument]) -> list[dict[str, Any]]:
    manifest = []
    for document in documents:
        manifest.append(
            {
                "file_name": document.safe_name,
                "size": len(document.content),
                "sha256": hashlib.sha256(document.content).hexdigest(),
            }
        )
    return sorted(manifest, key=lambda item: item["file_name"])


def save_uploaded_documents(documents: list[UploadedDocument], upload_dir: Path) -> None:
    upload_dir.mkdir(parents=True, exist_ok=True)
    for document in documents:
        (upload_dir / document.safe_name).write_bytes(document.content)


def manifest_changed(manifest_path: Path, manifest: list[dict[str, Any]]) -> bool:
    if not manifest_path.exists():
        return True
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    return existing != manifest


def write_manifest(manifest_path: Path, manifest: list[dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
