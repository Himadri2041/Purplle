from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EventModel(BaseModel):
    event_id: str
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: str
    timestamp: str
    zone_id: str | None = None
    dwell_ms: int = 0
    is_staff: bool = False
    confidence: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
