from dataclasses import dataclass
from typing import Optional
from datetime import datetime


@dataclass
class Event:
    event_id: str
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: str
    timestamp: str

    zone_id: Optional[str]

    dwell_ms: int

    is_staff: bool

    confidence: float