from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, fields as dataclass_fields
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

try:
    from pipeline.event_schema import Event
except ImportError:  # pragma: no cover
    from pipeline.event_schema import Event

EVENTS_FILE = Path(__file__).resolve().parent / "events.jsonl"
SESSION_TIMEOUT = timedelta(minutes=30)
ACTIVE_QUEUE_WINDOW = timedelta(minutes=10)
HEATMAP_CONFIDENCE_MIN_SESSIONS = 20
ANOMALY_LOOKBACK_DAYS = 7

ENTRY_EVENTS = {"ENTRY", "ZONE_ENTER"}
EXIT_EVENTS = {"EXIT", "ZONE_EXIT"}
PURCHASE_EVENTS = {"PURCHASE", "CHECKOUT", "SALE_COMPLETE"}
BILLING_EVENTS = {"BILLING_QUEUE", "QUEUE_ENTER"}

REQUIRED_EVENT_FIELDS = tuple(field.name for field in dataclass_fields(Event))


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _event_type(event: dict[str, Any]) -> str:
    return str(event.get("event_type", "")).strip().upper()


def _is_staff(event: dict[str, Any]) -> bool:
    return bool(event.get("is_staff"))


def _is_purchase(event: dict[str, Any]) -> bool:
    event_type = _event_type(event)
    if event_type in PURCHASE_EVENTS:
        return True

    metadata = event.get("metadata") or {}
    return bool(metadata.get("purchase") or metadata.get("purchased"))


def _is_billing_queue(event: dict[str, Any]) -> bool:
    if str(event.get("zone_id", "")).upper() == "BILLING":
        return True

    event_type = _event_type(event)
    if event_type in BILLING_EVENTS:
        return True

    metadata = event.get("metadata") or {}
    stage = str(metadata.get("stage", "")).upper()
    return stage == "BILLING_QUEUE"


def _is_entry(event: dict[str, Any]) -> bool:
    return _event_type(event) in ENTRY_EVENTS


def _is_exit(event: dict[str, Any]) -> bool:
    return _event_type(event) in EXIT_EVENTS


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_event(raw_event: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw_event, dict):
        return None, "event must be a JSON object"

    missing_fields = [
        field for field in REQUIRED_EVENT_FIELDS if field not in raw_event
    ]
    if missing_fields:
        return None, f"missing required field(s): {', '.join(missing_fields)}"

    timestamp = _parse_timestamp(raw_event.get("timestamp"))
    if timestamp is None:
        return None, "invalid timestamp"

    event = Event(
        event_id=str(raw_event["event_id"]),
        store_id=str(raw_event["store_id"]),
        camera_id=str(raw_event["camera_id"]),
        visitor_id=str(raw_event["visitor_id"]),
        event_type=str(raw_event["event_type"]),
        timestamp=str(raw_event["timestamp"]),
        zone_id=raw_event.get("zone_id"),
        dwell_ms=_safe_int(raw_event.get("dwell_ms", 0), 0),
        is_staff=bool(raw_event.get("is_staff", False)),
        confidence=_safe_float(raw_event.get("confidence", 0.0), 0.0),
    )
    normalized = asdict(event)
    if raw_event.get("metadata") is not None:
        normalized["metadata"] = raw_event["metadata"]
    else:
        normalized["metadata"] = {}
    return normalized, None


@dataclass
class SessionSummary:
    visitor_id: str
    store_id: str
    start_ts: datetime
    end_ts: datetime
    has_entry: bool = False
    has_zone_visit: bool = False
    has_billing_queue: bool = False
    has_purchase: bool = False
    zones: set[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.zones is None:
            self.zones = set()


class IntelligenceStore:
    def __init__(self, events_file: Path = EVENTS_FILE):
        self.events_file = events_file
        self._lock = Lock()

    def _read_all_events(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []

        if not self.events_file.exists():
            return events

        with self.events_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue

                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if isinstance(payload, dict):
                    events.append(payload)

        return events

    def load_events(self, store_id: str | None = None) -> list[dict[str, Any]]:
        events = self._read_all_events()
        if store_id is None:
            return events
        return [event for event in events if str(event.get("store_id")) == store_id]

    def ingest_batch(
        self,
        raw_events: Any,
        persist: bool = True,
        skip_existing_ids: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(raw_events, list):
            return {
                "status": "error",
                "message": "request body must be a JSON array",
            }

        if len(raw_events) > 500:
            return {
                "status": "error",
                "message": "batch limit exceeded: max 500 events",
            }

        normalized_events: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        existing_ids: set[str] = set()
        if not skip_existing_ids:
            existing_events = self._read_all_events()
            existing_ids = {
                str(event.get("event_id"))
                for event in existing_events
                if event.get("event_id")
            }

        for index, raw_event in enumerate(raw_events):
            event, error = _normalize_event(raw_event)
            if error is not None or event is None:
                errors.append({"index": index, "reason": error or "invalid event"})
                continue

            event_id = str(event["event_id"])
            if event_id in existing_ids or event_id in seen_ids:
                errors.append(
                    {"index": index, "event_id": event_id, "reason": "duplicate"}
                )
                continue

            seen_ids.add(event_id)
            normalized_events.append(event)

        if normalized_events and persist:
            with self._lock:
                with self.events_file.open("a", encoding="utf-8") as handle:
                    for event in normalized_events:
                        handle.write(json.dumps(event) + "\n")

        store_ids = sorted(
            {
                str(event.get("store_id"))
                for event in normalized_events
                if event.get("store_id")
            }
        )

        return {
            "status": "ok" if not errors else "partial_success",
            "received": len(raw_events),
            "accepted": len(normalized_events),
            "rejected": len(errors),
            "duplicates": sum(
                1 for error in errors if error.get("reason") == "duplicate"
            ),
            "stores_affected": store_ids,
            "errors": errors,
        }

    def ingest_source_file(self, source_path: Path | None = None) -> dict[str, Any]:
        source = source_path or self.events_file
        if not source.exists():
            return {
                "status": "error",
                "message": f"source file not found: {source}",
            }

        raw_events: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        with source.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    if isinstance(payload, dict):
                        raw_events.append(payload)
                    else:
                        errors.append(
                            {"line": index, "reason": "event must be a JSON object"}
                        )
                except json.JSONDecodeError as exc:
                    errors.append(
                        {"line": index, "reason": f"JSON decode error: {exc.msg}"}
                    )

        same_source = source.resolve() == self.events_file.resolve()
        result = self.ingest_batch(
            raw_events,
            persist=not same_source,
            skip_existing_ids=same_source,
        )
        if errors:
            result["rejected"] += len(errors)
            result["errors"].extend(errors)
            result["status"] = "partial_success" if result["accepted"] else "error"
        result["source_file"] = str(source)
        result["persisted"] = False
        return result

    def _window_events(
        self, store_id: str
    ) -> tuple[list[dict[str, Any]], datetime | None]:
        events = self.load_events(store_id)
        parsed = [
            event
            for event in events
            if _parse_timestamp(event.get("timestamp")) is not None
        ]
        parsed.sort(
            key=lambda event: _parse_timestamp(event.get("timestamp")) or datetime.min
        )

        if not parsed:
            return [], None

        latest_ts = max(
            _parse_timestamp(event.get("timestamp"))
            for event in parsed
            if _parse_timestamp(event.get("timestamp")) is not None
        )
        if latest_ts is None:
            return [], None

        cutoff = latest_ts - timedelta(days=1)
        return [
            event
            for event in parsed
            if (_parse_timestamp(event.get("timestamp")) or latest_ts) >= cutoff
        ], latest_ts

    def _build_sessions(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        active_sessions: dict[str, dict[str, Any]] = {}
        closed_sessions: list[dict[str, Any]] = []

        sorted_events = sorted(
            events,
            key=lambda event: _parse_timestamp(event.get("timestamp")) or datetime.min,
        )

        for event in sorted_events:
            if _is_staff(event):
                continue

            visitor_id = str(event.get("visitor_id") or "")
            if not visitor_id:
                continue

            store_id = str(event.get("store_id") or "")
            timestamp = _parse_timestamp(event.get("timestamp"))
            if timestamp is None:
                continue

            session = active_sessions.get(visitor_id)
            if session is None or (timestamp - session["end_ts"]) > SESSION_TIMEOUT:
                if session is not None:
                    closed_sessions.append(session)

                session = {
                    "visitor_id": visitor_id,
                    "store_id": store_id,
                    "start_ts": timestamp,
                    "end_ts": timestamp,
                    "has_entry": False,
                    "has_zone_visit": False,
                    "has_billing_queue": False,
                    "has_purchase": False,
                    "zones": set(),
                    "events": [],
                }
                active_sessions[visitor_id] = session

            session["events"].append(event)
            session["end_ts"] = timestamp

            zone_id = event.get("zone_id")
            if zone_id:
                zone_name = str(zone_id)
                session["zones"].add(zone_name)
                session["has_zone_visit"] = True

            if _is_entry(event):
                session["has_entry"] = True

            if _is_billing_queue(event):
                session["has_billing_queue"] = True

            if _is_purchase(event):
                session["has_purchase"] = True

        closed_sessions.extend(active_sessions.values())
        closed_sessions.sort(key=lambda session: session["start_ts"])
        return closed_sessions

    def _zone_dwell(self, events: list[dict[str, Any]]) -> dict[str, list[int]]:
        dwell_by_zone: dict[str, list[int]] = defaultdict(list)

        for event in events:
            if _is_staff(event):
                continue

            if _event_type(event) != "ZONE_EXIT":
                continue

            zone_id = event.get("zone_id")
            if not zone_id:
                continue

            dwell_ms = _safe_int(event.get("dwell_ms", 0), 0)
            if dwell_ms > 0:
                dwell_by_zone[str(zone_id)].append(dwell_ms)

        return dwell_by_zone

    def metrics(self, store_id: str) -> dict[str, Any]:
        events, latest_ts = self._window_events(store_id)
        if not events or latest_ts is None:
            return {
                "store_id": store_id,
                "window_start": None,
                "window_end": None,
                "unique_visitors": 0,
                "conversion_rate": 0.0,
                "avg_dwell_by_zone": {},
                "queue_depth": 0,
                "abandonment_rate": 0.0,
                "current_occupancy": 0,
                "peak_occupancy": 0,
            }

        sessions = self._build_sessions(events)
        dwell_by_zone = self._zone_dwell(events)

        unique_visitors = {session["visitor_id"] for session in sessions}
        entry_sessions = [session for session in sessions if session["has_entry"]]
        purchase_sessions = [session for session in sessions if session["has_purchase"]]
        queue_sessions = [
            session for session in sessions if session["has_billing_queue"]
        ]

        queue_depth = sum(
            1
            for session in queue_sessions
            if not session["has_purchase"]
            and (latest_ts - session["end_ts"]) <= ACTIVE_QUEUE_WINDOW
        )

        exit_counts = 0
        occupancy = 0
        peak_occupancy = 0
        for event in sorted(
            events,
            key=lambda item: _parse_timestamp(item.get("timestamp")) or datetime.min,
        ):
            if _is_staff(event):
                continue
            if _is_entry(event):
                occupancy += 1
            elif _is_exit(event):
                occupancy = max(0, occupancy - 1)
                exit_counts += 1
            peak_occupancy = max(peak_occupancy, occupancy)

        avg_dwell_by_zone = {
            zone: round(sum(values) / len(values), 2)
            for zone, values in dwell_by_zone.items()
            if values
        }

        conversion_rate = (
            (len(purchase_sessions) / len(entry_sessions)) * 100.0
            if entry_sessions
            else 0.0
        )
        abandonment_rate = (
            ((len(queue_sessions) - len(purchase_sessions)) / len(queue_sessions))
            * 100.0
            if queue_sessions
            else 0.0
        )

        return {
            "store_id": store_id,
            "window_start": (latest_ts - timedelta(days=1)).isoformat(),
            "window_end": latest_ts.isoformat(),
            "unique_visitors": len(unique_visitors),
            "entries": len(entry_sessions),
            "exits": exit_counts,
            "conversion_rate": round(conversion_rate, 2),
            "avg_dwell_by_zone": avg_dwell_by_zone,
            "queue_depth": queue_depth,
            "abandonment_rate": round(abandonment_rate, 2),
            "current_occupancy": occupancy,
            "peak_occupancy": peak_occupancy,
            "purchase_sessions": len(purchase_sessions),
            "queue_sessions": len(queue_sessions),
        }

    def funnel(self, store_id: str) -> dict[str, Any]:
        events, latest_ts = self._window_events(store_id)
        if not events or latest_ts is None:
            return {
                "store_id": store_id,
                "window_start": None,
                "window_end": None,
                "sessions": 0,
                "stages": [],
                "drop_off": {},
            }

        sessions = self._build_sessions(events)
        stage_names = ["Entry", "Zone Visit", "Billing Queue", "Purchase"]
        stage_flags = [
            "has_entry",
            "has_zone_visit",
            "has_billing_queue",
            "has_purchase",
        ]
        stage_counts = [
            sum(1 for session in sessions if session[flag]) for flag in stage_flags
        ]

        stages: list[dict[str, Any]] = []
        for index, stage_name in enumerate(stage_names):
            count = stage_counts[index]
            prev_count = stage_counts[index - 1] if index > 0 else count
            drop_off = 0.0
            if index > 0 and prev_count > 0:
                drop_off = round(((prev_count - count) / prev_count) * 100.0, 2)
            stages.append(
                {"stage": stage_name, "count": count, "drop_off_pct": drop_off}
            )

        return {
            "store_id": store_id,
            "window_start": (latest_ts - timedelta(days=1)).isoformat(),
            "window_end": latest_ts.isoformat(),
            "sessions": len(sessions),
            "stages": stages,
        }

    def heatmap(self, store_id: str) -> dict[str, Any]:
        events, latest_ts = self._window_events(store_id)
        if not events or latest_ts is None:
            return {
                "store_id": store_id,
                "window_start": None,
                "window_end": None,
                "data_confidence": "low",
                "session_count": 0,
                "zones": {},
            }

        sessions = self._build_sessions(events)
        dwell_by_zone = self._zone_dwell(events)

        zone_sessions: dict[str, set[str]] = defaultdict(set)
        for session in sessions:
            if session["store_id"] != store_id:
                continue
            for zone in session["zones"]:
                zone_sessions[zone].add(session["visitor_id"])

        zone_data: dict[str, dict[str, Any]] = {}
        all_visit_counts = [len(visitor_ids) for visitor_ids in zone_sessions.values()]
        all_dwell_avgs = [
            round(sum(values) / len(values), 2)
            for values in dwell_by_zone.values()
            if values
        ]

        visit_min = min(all_visit_counts) if all_visit_counts else 0
        visit_max = max(all_visit_counts) if all_visit_counts else 0
        dwell_min = min(all_dwell_avgs) if all_dwell_avgs else 0
        dwell_max = max(all_dwell_avgs) if all_dwell_avgs else 0

        for zone, visitors in zone_sessions.items():
            visit_count = len(visitors)
            dwell_values = dwell_by_zone.get(zone, [])
            avg_dwell_ms = (
                round(sum(dwell_values) / len(dwell_values), 2) if dwell_values else 0.0
            )

            if visit_max == visit_min:
                visit_score = 100.0 if visit_count > 0 else 0.0
            else:
                visit_score = (
                    (visit_count - visit_min) / (visit_max - visit_min)
                ) * 100.0

            if dwell_max == dwell_min:
                dwell_score = 100.0 if avg_dwell_ms > 0 else 0.0
            else:
                dwell_score = (
                    (avg_dwell_ms - dwell_min) / (dwell_max - dwell_min)
                ) * 100.0

            heat_score = round((visit_score + dwell_score) / 2.0, 2)
            zone_data[zone] = {
                "zone": zone,
                "visit_count": visit_count,
                "avg_dwell_ms": avg_dwell_ms,
                "visit_score": round(visit_score, 2),
                "dwell_score": round(dwell_score, 2),
                "heat_score": heat_score,
            }

        return {
            "store_id": store_id,
            "window_start": (latest_ts - timedelta(days=1)).isoformat(),
            "window_end": latest_ts.isoformat(),
            "data_confidence": (
                "high" if len(sessions) >= HEATMAP_CONFIDENCE_MIN_SESSIONS else "low"
            ),
            "session_count": len(sessions),
            "zones": zone_data,
        }

    def anomalies(self, store_id: str) -> dict[str, Any]:
        events = self.load_events(store_id)
        parsed_events = [
            event
            for event in events
            if _parse_timestamp(event.get("timestamp")) is not None
        ]
        parsed_events.sort(
            key=lambda event: _parse_timestamp(event.get("timestamp")) or datetime.min
        )

        if not parsed_events:
            return {"store_id": store_id, "anomalies": []}

        latest_ts = max(
            _parse_timestamp(event.get("timestamp"))
            for event in parsed_events
            if _parse_timestamp(event.get("timestamp")) is not None
        )
        assert latest_ts is not None

        sessions = self._build_sessions(parsed_events)
        anomalies: list[dict[str, Any]] = []

        # Queue spike
        queue_sessions = [
            session for session in sessions if session["has_billing_queue"]
        ]
        current_queue_depth = sum(
            1
            for session in queue_sessions
            if not session["has_purchase"]
            and (latest_ts - session["end_ts"]) <= ACTIVE_QUEUE_WINDOW
        )
        historical_queue_depth = []
        for day in sorted({session["start_ts"].date() for session in sessions})[
            -ANOMALY_LOOKBACK_DAYS:
        ]:
            day_sessions = [
                session for session in sessions if session["start_ts"].date() == day
            ]
            historical_queue_depth.append(
                sum(
                    1
                    for session in day_sessions
                    if session["has_billing_queue"] and not session["has_purchase"]
                )
            )

        baseline_queue = (
            sum(historical_queue_depth[:-1]) / max(len(historical_queue_depth[:-1]), 1)
            if len(historical_queue_depth) > 1
            else 0.0
        )
        if current_queue_depth >= 3 and (
            baseline_queue == 0.0 or current_queue_depth >= baseline_queue * 1.5
        ):
            severity = "CRITICAL" if current_queue_depth >= 6 else "WARN"
            anomalies.append(
                {
                    "type": "queue_spike",
                    "severity": severity,
                    "current_value": current_queue_depth,
                    "baseline": round(baseline_queue, 2),
                    "suggested_action": "Open another checkout lane and reassign floor staff to billing.",
                }
            )

        # Conversion drop vs 7-day average
        sessions_by_day: dict[datetime.date, list[dict[str, Any]]] = defaultdict(list)
        for session in sessions:
            sessions_by_day[session["start_ts"].date()].append(session)

        sorted_days = sorted(sessions_by_day.keys())
        if sorted_days:
            today = sorted_days[-1]
            today_sessions = sessions_by_day[today]
            today_entry = sum(1 for session in today_sessions if session["has_entry"])
            today_purchase = sum(
                1 for session in today_sessions if session["has_purchase"]
            )
            today_conversion = (today_purchase / today_entry) if today_entry else 0.0

            baseline_days = [day for day in sorted_days if day < today][
                -ANOMALY_LOOKBACK_DAYS:
            ]
            if len(baseline_days) >= 2:
                baseline_rates = []
                for day in baseline_days:
                    day_sessions = sessions_by_day[day]
                    entry = sum(1 for session in day_sessions if session["has_entry"])
                    purchase = sum(
                        1 for session in day_sessions if session["has_purchase"]
                    )
                    if entry:
                        baseline_rates.append(purchase / entry)

                if baseline_rates:
                    baseline_conversion = sum(baseline_rates) / len(baseline_rates)
                    if (
                        baseline_conversion > 0
                        and today_conversion < baseline_conversion * 0.7
                    ):
                        drop_pct = round(
                            (1 - (today_conversion / baseline_conversion)) * 100.0, 2
                        )
                        anomalies.append(
                            {
                                "type": "conversion_drop",
                                "severity": "WARN" if drop_pct < 40 else "CRITICAL",
                                "current_value": round(today_conversion * 100.0, 2),
                                "baseline": round(baseline_conversion * 100.0, 2),
                                "suggested_action": "Check checkout friction, pricing changes, and out-of-stock items.",
                            }
                        )

        # Dead zone
        recent_cutoff = latest_ts - timedelta(minutes=30)
        recent_zone_visits: dict[str, int] = defaultdict(int)
        historical_zones: set[str] = set()
        for event in parsed_events:
            if _is_staff(event):
                continue
            zone_id = event.get("zone_id")
            if not zone_id:
                continue
            zone = str(zone_id)
            historical_zones.add(zone)
            event_ts = _parse_timestamp(event.get("timestamp"))
            if (
                event_ts
                and event_ts >= recent_cutoff
                and _event_type(event) in {"ZONE_ENTER", "ZONE_EXIT"}
            ):
                recent_zone_visits[zone] += 1

        for zone in sorted(historical_zones):
            if recent_zone_visits.get(zone, 0) == 0:
                anomalies.append(
                    {
                        "type": "dead_zone",
                        "severity": "INFO",
                        "zone": zone,
                        "current_value": 0,
                        "baseline": None,
                        "suggested_action": "Verify signage, camera angle, and floor staffing in this zone.",
                    }
                )

        return {"store_id": store_id, "anomalies": anomalies}

    def health(self) -> dict[str, Any]:
        events = self._read_all_events()
        parsed_events = [
            event
            for event in events
            if _parse_timestamp(event.get("timestamp")) is not None
        ]

        latest_by_store: dict[str, datetime] = {}
        for event in parsed_events:
            store_id = str(event.get("store_id") or "UNKNOWN")
            timestamp = _parse_timestamp(event.get("timestamp"))
            if timestamp is None:
                continue
            if store_id not in latest_by_store or timestamp > latest_by_store[store_id]:
                latest_by_store[store_id] = timestamp

        now = datetime.utcnow()
        stores: dict[str, Any] = {}
        for store_id, timestamp in latest_by_store.items():
            lag_seconds = max((now - timestamp).total_seconds(), 0.0)
            stores[store_id] = {
                "last_event_timestamp": timestamp.isoformat(),
                "lag_seconds": round(lag_seconds, 2),
                "status": "STALE_FEED" if lag_seconds > 600 else "OK",
            }

        return {
            "status": "healthy",
            "stores": stores,
            "warning_count": sum(
                1 for store in stores.values() if store["status"] == "STALE_FEED"
            ),
        }


STORE = IntelligenceStore()
