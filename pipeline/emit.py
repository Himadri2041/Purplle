from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from pipeline.event_schema import Event


def emit_event(event: Event | dict[str, Any], target_file: str | Path) -> None:
    payload = asdict(event) if is_dataclass(event) else dict(event)
    path = Path(target_file)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


__all__ = ["Event", "emit_event"]
