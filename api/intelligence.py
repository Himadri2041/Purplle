from __future__ import annotations

import json
import sqlite3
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
BILLING_EVENTS = {"BILLING_QUEUE", "QUEUE_ENTER", "QUEUE_COMPLETED", "QUEUE_ABANDONED"}

REQUIRED_EVENT_FIELDS = tuple(field.name for field in dataclass_fields(Event))


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None

    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
        return dt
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
    if event_type == "QUEUE_COMPLETED" and not event.get("abandoned"):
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


def normalize_store_id(sid: str) -> str:
    if not isinstance(sid, str):
        return sid
    sid_clean = sid.strip().upper()
    if sid_clean == "ST1008" or sid_clean == "STORE_1008" or sid_clean == "STORE_002":
        return "STORE_002"
    if sid_clean == "ST1001" or sid_clean == "STORE_1001" or sid_clean == "STORE_001":
        return "STORE_001"
    return sid_clean

def _normalize_event(raw_event: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw_event, dict):
        return None, "event must be a JSON object"

    mapped = dict(raw_event)

    # 1. Map event_id
    if "event_id" not in mapped:
        if "queue_event_id" in mapped:
            mapped["event_id"] = str(mapped["queue_event_id"])
        else:
            import uuid
            mapped["event_id"] = str(uuid.uuid4())

    # 2. Map store_id
    if "store_id" not in mapped and "store_code" in mapped:
        mapped["store_id"] = mapped["store_code"]
    
    if "store_id" in mapped:
        mapped["store_id"] = normalize_store_id(str(mapped["store_id"]))

    # 3. Map visitor_id
    if "visitor_id" not in mapped:
        if "id_token" in mapped:
            mapped["visitor_id"] = str(mapped["id_token"])
        elif "track_id" in mapped:
            mapped["visitor_id"] = f"TRK_{mapped['track_id']}"
        else:
            mapped["visitor_id"] = "UNKNOWN"

    # 4. Map event_type
    if "event_type" in mapped:
        et = str(mapped["event_type"]).strip().upper()
        if et == "ENTRY":
            mapped["event_type"] = "ENTRY"
        elif et == "EXIT":
            mapped["event_type"] = "EXIT"
        elif et == "ZONE_ENTERED":
            mapped["event_type"] = "ZONE_ENTER"
        elif et == "ZONE_EXITED":
            mapped["event_type"] = "ZONE_EXIT"
        elif et == "QUEUE_COMPLETED":
            mapped["event_type"] = "QUEUE_COMPLETED"
        elif et == "QUEUE_ABANDONED":
            mapped["event_type"] = "QUEUE_ABANDONED"
        else:
            mapped["event_type"] = et

    # 5. Map timestamp
    if "timestamp" not in mapped:
        if "event_timestamp" in mapped:
            mapped["timestamp"] = mapped["event_timestamp"]
        elif "event_time" in mapped:
            mapped["timestamp"] = mapped["event_time"]
        elif "queue_exit_ts" in mapped:
            mapped["timestamp"] = mapped["queue_exit_ts"]
        elif "queue_join_ts" in mapped:
            mapped["timestamp"] = mapped["queue_join_ts"]

    # 6. Map dwell_ms
    if "dwell_ms" not in mapped:
        if "wait_seconds" in mapped:
            mapped["dwell_ms"] = _safe_int(mapped["wait_seconds"]) * 1000
        else:
            mapped["dwell_ms"] = 0

    # 7. Map is_staff / confidence
    if "is_staff" not in mapped:
        mapped["is_staff"] = False
    else:
        mapped["is_staff"] = bool(mapped["is_staff"])

    if "confidence" not in mapped:
        mapped["confidence"] = 1.0

    # 8. Map zone_id
    if "zone_id" not in mapped or mapped["zone_id"] is None:
        et = mapped.get("event_type")
        if et == "ENTRY":
            mapped["zone_id"] = "ENTRY"
        elif et == "EXIT":
            mapped["zone_id"] = "EXIT"
        else:
            mapped["zone_id"] = None

    missing_fields = [
        field for field in REQUIRED_EVENT_FIELDS if field not in mapped
    ]
    if missing_fields:
        return None, f"missing required field(s): {', '.join(missing_fields)}"

    timestamp = _parse_timestamp(mapped.get("timestamp"))
    if timestamp is None:
        return None, "invalid timestamp"

    event = Event(
        event_id=str(mapped["event_id"]),
        store_id=str(mapped["store_id"]),
        camera_id=str(mapped["camera_id"]),
        visitor_id=str(mapped["visitor_id"]),
        event_type=str(mapped["event_type"]),
        timestamp=str(mapped["timestamp"]),
        zone_id=mapped.get("zone_id"),
        dwell_ms=_safe_int(mapped.get("dwell_ms", 0), 0),
        is_staff=bool(mapped.get("is_staff", False)),
        confidence=_safe_float(mapped.get("confidence", 0.0), 0.0),
    )
    normalized = asdict(event)
    
    normalized["metadata"] = {}
    for k, v in raw_event.items():
        if k not in REQUIRED_EVENT_FIELDS:
            if k == "metadata" and isinstance(v, dict):
                normalized["metadata"].update(v)
            else:
                normalized[k] = v
                normalized["metadata"][k] = v
            
    for k, v in mapped.items():
        if k not in normalized:
            normalized[k] = v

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
    def __init__(self, events_file: Path = EVENTS_FILE, db_file: Path | None = None):
        self.events_file = events_file
        self._custom_db_file = db_file
        self._lock = Lock()
        self._synced_jsonl_state: tuple[str, int, int] | None = None
        self._raw_cache_key: tuple[str, int, int] | None = None
        self._raw_cache_events: list[dict[str, Any]] = []
        self._loaded_cache_key: tuple[str, int, int] | None = None
        self._loaded_cache_events: list[dict[str, Any]] = []

        # POS transactions files
        workspace_dir = Path(__file__).resolve().parents[1]
        self.bills_file_primary = workspace_dir / "data" / "bills" / "bills.csv"
        self.bills_file_secondary = workspace_dir / "data" / "bills" / "bills.csv.csv"

    @property
    def db_file(self) -> Path:
        if self._custom_db_file is not None:
            return self._custom_db_file
        return self.events_file.with_suffix(".db")

    def _connect_db(self) -> sqlite3.Connection:
        db_path = self.db_file
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _jsonl_state(self) -> tuple[str, int, int] | None:
        if not self.events_file.exists():
            return None
        stat = self.events_file.stat()
        return (str(self.events_file.resolve()), stat.st_mtime_ns, stat.st_size)

    def _ensure_db(self) -> None:
        jsonl_state = self._jsonl_state()
        with self._lock:
            if jsonl_state is not None and jsonl_state == self._synced_jsonl_state and self.db_file.exists():
                return
            with self._connect_db() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS events (
                        event_id TEXT PRIMARY KEY,
                        store_id TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        payload TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_store_ts ON events(store_id, timestamp)"
                )
                if jsonl_state is not None and jsonl_state != self._synced_jsonl_state:
                    rows_to_insert = []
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
                                event, _ = _normalize_event(payload)
                                if event is not None:
                                    rows_to_insert.append(
                                        (
                                            str(event["event_id"]),
                                            str(event["store_id"]),
                                            str(event["timestamp"]),
                                            json.dumps(event),
                                        )
                                    )
                    conn.execute("DELETE FROM events")
                    if rows_to_insert:
                        conn.executemany(
                            "INSERT OR IGNORE INTO events (event_id, store_id, timestamp, payload) VALUES (?, ?, ?, ?)",
                            rows_to_insert,
                        )
                    self._raw_cache_key = None
                    self._loaded_cache_key = None
                conn.commit()
            self._synced_jsonl_state = jsonl_state

    def _file_cache_key(self) -> tuple[str, int, int] | None:
        target = self.db_file if self.db_file.exists() else self.events_file
        if not target.exists():
            return None
        stat = target.stat()
        return (str(target.resolve()), stat.st_mtime_ns, stat.st_size)

    def _load_pos_transactions(self) -> list[dict[str, Any]]:
        transactions = []
        path = self.bills_file_primary
        if not path.exists():
            path = self.bills_file_secondary
        if not path.exists():
            return transactions

        import csv
        try:
            with path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        date_str = row["order_date"].strip()
                        time_str = row["order_time"].strip()
                        store_id = row["store_id"].strip()
                        amount = float(row["total_amount"].strip())

                        dt_str = f"{date_str} {time_str}"
                        dt = None
                        for fmt in ("%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%m-%d-%Y %H:%M:%S"):
                            try:
                                dt = datetime.strptime(dt_str, fmt)
                                break
                            except ValueError:
                                continue

                        if dt is None:
                            continue

                        transactions.append({
                            "store_id": store_id,
                            "timestamp": dt,
                            "amount": amount,
                            "order_id": row["order_id"].strip(),
                        })
                    except Exception:
                        continue
        except Exception:
            pass
        return transactions

    def _correlate_pos(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Load transactions
        txs = self._load_pos_transactions()
        if not txs:
            return events

        # Group transactions by store (and map ST1008 to STORE_002)
        txs_by_store = defaultdict(list)
        for tx in txs:
            store_id = tx["store_id"]
            if store_id == "ST1008":
                store_id = "STORE_002"
            txs_by_store[store_id].append(tx)

        # Sort transactions by timestamp for chronological processing
        for store_id in txs_by_store:
            txs_by_store[store_id].sort(key=lambda x: x["timestamp"])

        # Group events by (store_id, visitor_id) to reconstruct sessions
        visitor_events = defaultdict(list)
        for event in events:
            store_id = str(event.get("store_id") or "")
            visitor_id = str(event.get("visitor_id") or "")
            if store_id and visitor_id:
                visitor_events[(store_id, visitor_id)].append(event)

        injected_events = []
        used_tx_ids = set()

        for (store_id, visitor_id), v_evs in visitor_events.items():
            # Skip staff visitors
            if any(_is_staff(e) for e in v_evs):
                continue

            # Sort events by timestamp
            v_evs.sort(key=lambda e: _parse_timestamp(e.get("timestamp")) or datetime.min)

            # Split into sessions based on timeout
            sessions = []
            current_session = []
            for event in v_evs:
                ts = _parse_timestamp(event.get("timestamp"))
                if not ts:
                    continue
                if not current_session:
                    current_session.append(event)
                else:
                    prev_ts = _parse_timestamp(current_session[-1].get("timestamp"))
                    if prev_ts and (ts - prev_ts) > SESSION_TIMEOUT:
                        sessions.append(current_session)
                        current_session = [event]
                    else:
                        current_session.append(event)
            if current_session:
                sessions.append(current_session)

            # Correlate each session
            for session in sessions:
                # Find if they entered the billing zone
                billing_enter = None
                billing_exit = None
                last_event = session[-1]

                for event in session:
                    ev_type = _event_type(event)
                    zone_id = str(event.get("zone_id") or "").upper()

                    if ev_type == "ZONE_ENTER" and (zone_id == "BILLING" or zone_id == "BILLING_QUEUE"):
                        billing_enter = event
                    elif ev_type == "ZONE_EXIT" and (zone_id == "BILLING" or zone_id == "BILLING_QUEUE"):
                        billing_exit = event

                if billing_enter:
                    t_join = _parse_timestamp(billing_enter.get("timestamp"))
                    if not t_join:
                        continue

                    t_exit = _parse_timestamp(billing_exit.get("timestamp")) if billing_exit else None
                    if not t_exit:
                        t_exit = _parse_timestamp(last_event.get("timestamp")) or t_join

                    # Look for matching POS transaction
                    matched_tx = None
                    store_txs = txs_by_store.get(store_id, [])
                    for tx in store_txs:
                        if tx["order_id"] in used_tx_ids:
                            continue
                        diff_sec = (tx["timestamp"] - t_join).total_seconds()
                        if 0 <= diff_sec <= 300:
                            matched_tx = tx
                            break

                    if matched_tx:
                        used_tx_ids.add(matched_tx["order_id"])
                        purchase_time_str = matched_tx["timestamp"].isoformat() + "Z"
                        wait_sec = int((matched_tx["timestamp"] - t_join).total_seconds())
                        
                        purchase_event = {
                            "event_id": f"purchase-{matched_tx['order_id']}",
                            "queue_event_id": f"purchase-{matched_tx['order_id']}",
                            "store_id": store_id,
                            "camera_id": billing_enter.get("camera_id"),
                            "visitor_id": visitor_id,
                            "event_type": "QUEUE_COMPLETED",
                            "timestamp": purchase_time_str,
                            "zone_id": billing_enter.get("zone_id", "BILLING"),
                            "dwell_ms": wait_sec * 1000,
                            "is_staff": False,
                            "confidence": 1.0,
                            "track_id": billing_enter.get("track_id", 101),
                            "zone_name": billing_enter.get("zone_name", "Billing Counter Queue"),
                            "zone_type": "BILLING",
                            "is_revenue_zone": "Yes",
                            "queue_join_ts": t_join.isoformat() + "Z",
                            "queue_served_ts": (t_join + timedelta(seconds=min(5, wait_sec))).isoformat() + "Z",
                            "queue_exit_ts": purchase_time_str,
                            "wait_seconds": wait_sec,
                            "queue_position_at_join": 2,
                            "abandoned": False,
                            "zone_hotspot_x": billing_enter.get("zone_hotspot_x", 600.0),
                            "zone_hotspot_y": billing_enter.get("zone_hotspot_y", 200.0),
                            "gender": billing_enter.get("gender", "F"),
                            "age": billing_enter.get("age", 28),
                            "age_bucket": billing_enter.get("age_bucket", "25-34"),
                            "metadata": {
                                "transaction_id": matched_tx["order_id"],
                                "amount": matched_tx["amount"]
                            }
                        }
                        injected_events.append(purchase_event)
                    else:
                        wait_sec = int((t_exit - t_join).total_seconds())
                        abandon_event = {
                            "event_id": f"abandon-{visitor_id}-{billing_enter.get('event_id')}",
                            "queue_event_id": f"abandon-{visitor_id}-{billing_enter.get('event_id')}",
                            "store_id": store_id,
                            "camera_id": billing_enter.get("camera_id"),
                            "visitor_id": visitor_id,
                            "event_type": "QUEUE_ABANDONED",
                            "timestamp": t_exit.isoformat() + "Z",
                            "zone_id": billing_enter.get("zone_id", "BILLING"),
                            "dwell_ms": wait_sec * 1000,
                            "is_staff": False,
                            "confidence": 1.0,
                            "track_id": billing_enter.get("track_id", 101),
                            "zone_name": billing_enter.get("zone_name", "Billing Counter Queue"),
                            "zone_type": "BILLING",
                            "is_revenue_zone": "Yes",
                            "queue_join_ts": t_join.isoformat() + "Z",
                            "queue_served_ts": None,
                            "queue_exit_ts": t_exit.isoformat() + "Z",
                            "wait_seconds": wait_sec,
                            "queue_position_at_join": 2,
                            "abandoned": True,
                            "zone_hotspot_x": billing_enter.get("zone_hotspot_x", 600.0),
                            "zone_hotspot_y": billing_enter.get("zone_hotspot_y", 200.0),
                            "gender": billing_enter.get("gender", "F"),
                            "age": billing_enter.get("age", 28),
                            "age_bucket": billing_enter.get("age_bucket", "25-34"),
                            "metadata": {}
                        }
                        injected_events.append(abandon_event)

        all_events = events + injected_events
        all_events.sort(key=lambda e: _parse_timestamp(e.get("timestamp")) or datetime.min)
        return all_events

    def _read_all_events(self) -> list[dict[str, Any]]:
        if not self.db_file.exists() and not self.events_file.exists():
            return []

        self._ensure_db()
        cache_key = self._file_cache_key()
        with self._lock:
            if cache_key is not None and cache_key == self._raw_cache_key:
                return self._raw_cache_events

            events: list[dict[str, Any]] = []
            with self._connect_db() as conn:
                cursor = conn.execute("SELECT payload FROM events ORDER BY timestamp ASC")
                for (payload_str,) in cursor:
                    try:
                        events.append(json.loads(payload_str))
                    except json.JSONDecodeError:
                        continue

            self._raw_cache_key = cache_key
            self._raw_cache_events = events
            return events

    def load_events(self, store_id: str | None = None) -> list[dict[str, Any]]:
        if store_id is not None:
            store_id = normalize_store_id(store_id)

        cache_key = self._file_cache_key()
        with self._lock:
            if cache_key is not None and cache_key == self._loaded_cache_key:
                cached = self._loaded_cache_events
                if store_id is None:
                    return cached
                return [event for event in cached if str(event.get("store_id")) == store_id]

        events = [dict(ev) for ev in self._read_all_events()]
        
        # Resolve track_id (TRK_xxx) to entry id_token using demographics and temporal matching
        entries_by_store = defaultdict(list)
        for ev in events:
            if ev.get("event_type") == "ENTRY" and not ev.get("visitor_id", "").startswith("TRK_"):
                sid = ev.get("store_id")
                entries_by_store[sid].append(ev)
                
        for sid in entries_by_store:
            entries_by_store[sid].sort(key=lambda x: _parse_timestamp(x.get("timestamp")) or datetime.min)
            
        track_mapping = {}
        for ev in events:
            vid = ev.get("visitor_id", "")
            if vid.startswith("TRK_"):
                sid = ev.get("store_id")
                track_id = vid[4:]
                key = (sid, track_id)
                if key in track_mapping:
                    continue
                    
                ev_ts = _parse_timestamp(ev.get("timestamp"))
                if not ev_ts:
                    continue
                    
                gender = ev.get("gender") or ev.get("gender_pred")
                age = _safe_int(ev.get("age") or ev.get("age_pred"))
                
                best_match = None
                min_time_diff = float("inf")
                
                for entry in entries_by_store.get(sid, []):
                    entry_ts = _parse_timestamp(entry.get("timestamp"))
                    if not entry_ts or (entry_ts - ev_ts).total_seconds() > 10:
                        continue
                        
                    e_gender = entry.get("gender") or entry.get("gender_pred")
                    e_age = _safe_int(entry.get("age") or entry.get("age_pred"))
                    
                    if gender and e_gender and gender.upper() != e_gender.upper():
                        continue
                    if age and e_age and abs(age - e_age) > 2:
                        continue
                        
                    diff = abs((ev_ts - entry_ts).total_seconds())
                    if diff < min_time_diff:
                        min_time_diff = diff
                        best_match = entry
                        
                if best_match:
                    track_mapping[key] = best_match["visitor_id"]
                    
        for ev in events:
            vid = ev.get("visitor_id", "")
            if vid.startswith("TRK_"):
                sid = ev.get("store_id")
                track_id = vid[4:]
                key = (sid, track_id)
                if key in track_mapping:
                    ev["visitor_id"] = track_mapping[key]
                    
        # Identify staff visitors per store and propagate staff status to all their events
        staff_visitors: set[tuple[str, str]] = set()
        for ev in events:
            if _is_staff(ev):
                sid = str(ev.get("store_id") or "")
                vid = ev.get("visitor_id")
                if vid:
                    staff_visitors.add((sid, str(vid)))

        for ev in events:
            sid = str(ev.get("store_id") or "")
            vid = ev.get("visitor_id")
            if vid and (sid, str(vid)) in staff_visitors:
                ev["is_staff"] = True
                    
        events = self._correlate_pos(events)
        with self._lock:
            self._loaded_cache_key = cache_key
            self._loaded_cache_events = events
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
        candidates: list[tuple[int, dict[str, Any]]] = []

        for index, raw_event in enumerate(raw_events):
            event, error = _normalize_event(raw_event)
            if error is not None or event is None:
                errors.append({"index": index, "reason": error or "invalid event"})
                continue
            candidates.append((index, event))

        existing_ids: set[str] = set()
        if not skip_existing_ids and candidates:
            self._ensure_db()
            candidate_ids = list({str(event["event_id"]) for _, event in candidates})
            placeholders = ",".join("?" for _ in candidate_ids)
            with self._connect_db() as conn:
                existing_ids = {
                    row[0]
                    for row in conn.execute(
                        f"SELECT event_id FROM events WHERE event_id IN ({placeholders})",
                        candidate_ids,
                    )
                }

        for index, event in candidates:
            event_id = str(event["event_id"])
            if event_id in existing_ids or event_id in seen_ids:
                errors.append(
                    {"index": index, "event_id": event_id, "reason": "duplicate"}
                )
                continue

            seen_ids.add(event_id)
            normalized_events.append(event)

        if normalized_events and persist:
            self._ensure_db()
            with self._lock:
                with self._connect_db() as conn:
                    conn.executemany(
                        "INSERT OR IGNORE INTO events (event_id, store_id, timestamp, payload) VALUES (?, ?, ?, ?)",
                        [
                            (
                                str(event["event_id"]),
                                str(event["store_id"]),
                                str(event["timestamp"]),
                                json.dumps(event),
                            )
                            for event in normalized_events
                        ],
                    )
                    conn.commit()
                with self.events_file.open("a", encoding="utf-8") as handle:
                    for event in normalized_events:
                        handle.write(json.dumps(event) + "\n")
                self._synced_jsonl_state = self._jsonl_state()
                self._raw_cache_key = None
                self._loaded_cache_key = None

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
        store_id = normalize_store_id(store_id)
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

            if _event_type(event) not in ("ZONE_EXIT", "QUEUE_COMPLETED", "QUEUE_ABANDONED"):
                continue

            zone_id = event.get("zone_id")
            if not zone_id:
                continue

            dwell_ms = _safe_int(event.get("dwell_ms", 0), 0)
            if dwell_ms > 0:
                dwell_by_zone[str(zone_id)].append(dwell_ms)

        return dwell_by_zone

    def metrics(self, store_id: str) -> dict[str, Any]:
        store_id = normalize_store_id(store_id)
        events, latest_ts = self._window_events(store_id)
        if not events or latest_ts is None:
            return {
                "store_id": store_id,
                "window_start": None,
                "window_end": None,
                "unique_visitors": 0,
                "conversion_rate": 0.0,
                "avg_dwell_by_zone": {},
                "avg_dwell_seconds": 0.0,
                "staff_sessions": 0,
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
        active_visitors_in_store = set()
        peak_occupancy = 0
        all_zones = set()
        for event in sorted(
            events,
            key=lambda item: _parse_timestamp(item.get("timestamp")) or datetime.min,
        ):
            if _is_staff(event):
                continue
            visitor_id = event.get("visitor_id")
            if visitor_id:
                visitor_id = str(visitor_id)
                z = event.get("zone_id")
                if z and z not in ("ENTRY", "EXIT"):
                    all_zones.add(str(z))
                if _is_entry(event):
                    active_visitors_in_store.add(visitor_id)
                elif _event_type(event) == "EXIT":
                    if visitor_id in active_visitors_in_store:
                        active_visitors_in_store.remove(visitor_id)
                        exit_counts += 1
            peak_occupancy = max(peak_occupancy, len(active_visitors_in_store))

        occupancy = len(active_visitors_in_store)

        avg_dwell_by_zone = {}
        all_dwell_values = []
        for zone in all_zones:
            values = dwell_by_zone.get(zone, [])
            if values:
                avg_dwell_by_zone[zone] = round(sum(values) / len(values), 2)
                all_dwell_values.extend(values)
            else:
                avg_dwell_by_zone[zone] = 0.0

        avg_dwell_seconds = (
            round((sum(all_dwell_values) / len(all_dwell_values)) / 1000.0, 2)
            if all_dwell_values
            else 0.0
        )
        staff_visitor_ids = {
            str(ev.get("visitor_id"))
            for ev in events
            if _is_staff(ev) and ev.get("visitor_id")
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
            "avg_dwell_seconds": avg_dwell_seconds,
            "staff_sessions": len(staff_visitor_ids),
            "queue_depth": queue_depth,
            "abandonment_rate": round(abandonment_rate, 2),
            "current_occupancy": occupancy,
            "peak_occupancy": peak_occupancy,
            "purchase_sessions": len(purchase_sessions),
            "queue_sessions": len(queue_sessions),
        }

    def funnel(self, store_id: str) -> dict[str, Any]:
        store_id = normalize_store_id(store_id)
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
        stage_counts = []
        for flag in stage_flags:
            unique_vids = {session["visitor_id"] for session in sessions if session[flag]}
            stage_counts.append(len(unique_vids))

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
        store_id = normalize_store_id(store_id)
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
        store_id = normalize_store_id(store_id)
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

    def list_stores(self) -> list[str]:
        events = self._read_all_events()
        stores = set()
        for ev in events:
            sid = ev.get("store_id") or ev.get("store_code")
            if sid:
                stores.add(normalize_store_id(str(sid)))
        return sorted(stores) if stores else ["STORE_001", "STORE_002"]

    def hourly(self, store_id: str) -> dict[str, Any]:
        events = self.load_events(store_id)
        hourly_counts: dict[int, dict[str, int]] = {
            h: {"hour": h, "visitors": 0, "entries": 0, "exits": 0, "zone_visits": 0, "purchases": 0}
            for h in range(24)
        }
        
        seen_visitors_by_hour: dict[int, set[str]] = defaultdict(set)
        
        for ev in events:
            ts = _parse_timestamp(ev.get("timestamp"))
            if not ts:
                continue
            h = ts.hour
            et = _event_type(ev)
            vid = ev.get("visitor_id")
            
            if vid and not _is_staff(ev):
                seen_visitors_by_hour[h].add(vid)
                
            if et == "ENTRY":
                hourly_counts[h]["entries"] += 1
            elif et == "EXIT":
                hourly_counts[h]["exits"] += 1
            elif et in {"ZONE_ENTER", "ZONE_EXIT"}:
                hourly_counts[h]["zone_visits"] += 1
            elif _is_purchase(ev):
                hourly_counts[h]["purchases"] += 1

        for h, vset in seen_visitors_by_hour.items():
            hourly_counts[h]["visitors"] = len(vset)

        # Filter to active window or return all 24 hours
        active_hours = [item for item in hourly_counts.values() if item["visitors"] > 0 or item["entries"] > 0 or item["zone_visits"] > 0]
        if not active_hours:
            active_hours = list(hourly_counts.values())

        return {
            "store_id": store_id,
            "hourly_data": active_hours,
            "peak_hour": max(hourly_counts.values(), key=lambda x: x["visitors"])["hour"] if hourly_counts else 12,
        }

    def zone_flow(self, store_id: str) -> dict[str, Any]:
        events = self.load_events(store_id)
        visitor_paths: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
        
        for ev in events:
            if _is_staff(ev):
                continue
            ts = _parse_timestamp(ev.get("timestamp"))
            if not ts:
                continue
            vid = ev.get("visitor_id")
            if not vid:
                continue
                
            et = _event_type(ev)
            zone = ev.get("zone_id")
            if _is_entry(ev) and not zone:
                zone = "ENTRY"
            elif _is_exit(ev) and not zone:
                zone = "EXIT"
            elif _is_purchase(ev) and not zone:
                zone = "PURCHASE"
            elif _is_billing_queue(ev) and not zone:
                zone = "BILLING"
                
            if zone:
                visitor_paths[vid].append((ts, str(zone).upper()))

        transitions: dict[tuple[str, str], int] = defaultdict(int)
        for vid, path in visitor_paths.items():
            path.sort(key=lambda x: x[0])
            # Deduplicate consecutive identical zones
            collapsed = []
            for _, z in path:
                if not collapsed or collapsed[-1] != z:
                    collapsed.append(z)
            for i in range(len(collapsed) - 1):
                from_z, to_z = collapsed[i], collapsed[i + 1]
                transitions[(from_z, to_z)] += 1

        flow_nodes = set()
        flow_links = []
        for (src, dst), count in transitions.items():
            flow_nodes.add(src)
            flow_nodes.add(dst)
            flow_links.append({"source": src, "target": dst, "value": count})

        flow_links.sort(key=lambda x: x["value"], reverse=True)
        return {
            "store_id": store_id,
            "nodes": [{"name": n} for n in sorted(flow_nodes)],
            "links": flow_links,
        }

    def export_summary(self, store_id: str) -> dict[str, Any]:
        metrics = self.metrics(store_id)
        funnel = self.funnel(store_id)
        heatmap = self.heatmap(store_id)
        anomalies = self.anomalies(store_id)
        events = self.load_events(store_id)
        
        return {
            "store_id": store_id,
            "generated_at": datetime.now().isoformat() + "Z",
            "metrics": metrics,
            "funnel": funnel,
            "heatmap": heatmap,
            "anomalies": anomalies,
            "total_events_count": len(events),
        }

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

