from __future__ import annotations

from pathlib import Path
from typing import Any

from api.intelligence import STORE, IntelligenceStore


def ingest_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    return STORE.ingest_batch(events)


def ingest_source_file(source_path: str | Path | None = None) -> dict[str, Any]:
    source = Path(source_path) if source_path else None
    return STORE.ingest_source_file(source)


__all__ = ["STORE", "IntelligenceStore", "ingest_events", "ingest_source_file"]
