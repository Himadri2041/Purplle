from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import sys
import time
import uuid

try:
    from api.intelligence import STORE
except ImportError:  # pragma: no cover
    from .ingestion import STORE

import logging

# Configure structured logger
structured_logger = logging.getLogger("structured_api")
structured_logger.setLevel(logging.INFO)
if not structured_logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(message)s'))
    structured_logger.addHandler(handler)

app = FastAPI(title="Store Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def structured_logging_middleware(request: Request, call_next):
    trace_id = request.headers.get("X-Trace-ID") or request.headers.get("X-Request-ID") or str(uuid.uuid4())
    
    path = request.url.path
    parts = path.strip("/").split("/")
    store_id = None
    if len(parts) >= 2 and parts[0] == "stores":
        store_id = parts[1]
        
    event_count = None
    if path == "/events/ingest":
        body = await request.body()
        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}
        request._receive = receive
        
        try:
            if body:
                data = json.loads(body)
                if isinstance(data, list):
                    event_count = len(data)
                else:
                    event_count = len([line for line in body.decode("utf-8").splitlines() if line.strip()])
            else:
                event_count = 0
        except Exception:
            event_count = 0
            
    start_time = time.perf_counter()
    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception as exc:
        status_code = 500
        raise exc
    finally:
        latency_ms = (time.perf_counter() - start_time) * 1000
        log_payload = {
            "trace_id": trace_id,
            "store_id": store_id,
            "endpoint": path,
            "latency_ms": round(latency_ms, 2),
            "event_count": event_count,
            "status_code": status_code
        }
        structured_logger.info(json.dumps(log_payload))
        
    return response

@app.exception_handler(OSError)
async def db_unavailable_handler(request: Request, exc: OSError):
    return JSONResponse(
        status_code=503,
        content={
            "status": "error",
            "message": "Database or event store is temporarily unavailable.",
            "detail": str(exc)
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "message": exc.detail,
        }
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "An internal server error occurred.",
            "detail": str(exc)
        }
    )

app.mount("/dashboard", StaticFiles(directory="dashboard", html=True), name="dashboard")


@app.get("/")
def root():
    return {
        "message": "Store Intelligence API",
        "routes": [
            "/events/ingest",
            "/stores/{id}/metrics",
            "/stores/{id}/funnel",
            "/stores/{id}/heatmap",
            "/stores/{id}/anomalies",
            "/health",
        ],
    }


@app.post("/events/ingest")
async def ingest_events(request: Request, source_path: str | None = None):
    """Ingest a request payload or the repo's `api/events.jsonl` file."""
    body_bytes = await request.body()
    if not body_bytes or not body_bytes.strip():
        source_value = (source_path or "").strip().strip('"').strip("'")
        source = (
            Path(source_value)
            if source_value
            else Path(__file__).resolve().parents[1] / "api" / "events.jsonl"
        )
        result = STORE.ingest_source_file(source)
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result)
        return result

    body = body_bytes.decode("utf-8")

    try:
        parsed = json.loads(body)
        if not isinstance(parsed, list):
            raise ValueError("expected JSON array of events")
        events = parsed
    except Exception:
        lines = [line for line in body.splitlines() if line.strip()]
        events = []
        line_errors = []

        for index, line in enumerate(lines, start=1):
            try:
                events.append(json.loads(line))
            except Exception as exc:
                line_errors.append({"line": index, "error": str(exc)})

        if not events:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "could not parse body as JSON array or NDJSON",
                    "line_errors": line_errors,
                },
            )

    result = STORE.ingest_batch(events)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result)
    return result


@app.get("/stores")
def get_stores():
    return {"stores": STORE.list_stores()}


@app.get("/stores/{store_id}/metrics")
def store_metrics(store_id: str):
    return STORE.metrics(store_id)


@app.get("/stores/{store_id}/funnel")
def store_funnel(store_id: str):
    return STORE.funnel(store_id)


@app.get("/stores/{store_id}/heatmap")
def store_heatmap(store_id: str):
    return STORE.heatmap(store_id)


@app.get("/stores/{store_id}/anomalies")
def store_anomalies(store_id: str):
    return STORE.anomalies(store_id)


@app.get("/stores/{store_id}/hourly")
def store_hourly(store_id: str):
    return STORE.hourly(store_id)


@app.get("/stores/{store_id}/zone-flow")
def store_zone_flow(store_id: str):
    return STORE.zone_flow(store_id)


@app.get("/stores/{store_id}/export")
def store_export(store_id: str, format: str = "json"):
    data = STORE.export_summary(store_id)
    if format.lower() == "csv":
        import io
        import csv
        from fastapi.responses import Response

        output = io.StringIO()
        writer = csv.writer(output)
        
        # Section 1: Metrics
        writer.writerow(["--- METRICS SUMMARY ---"])
        writer.writerow(["Metric", "Value"])
        for k, v in data["metrics"].items():
            if not isinstance(v, (dict, list)):
                writer.writerow([k, v])
        
        writer.writerow([])
        # Section 2: Funnel
        writer.writerow(["--- FUNNEL STAGES ---"])
        writer.writerow(["Stage", "Count", "Conversion Rate (%)", "Drop-off Rate (%)"])
        for stage in data["funnel"].get("stages", []):
            writer.writerow([
                stage.get("stage"),
                stage.get("count"),
                stage.get("conversion_rate_pct"),
                stage.get("drop_off_pct"),
            ])
            
        writer.writerow([])
        # Section 3: Zones
        writer.writerow(["--- ZONE HEATMAP ---"])
        writer.writerow(["Zone ID", "Visits", "Avg Dwell (s)"])
        for zid, zdata in data["heatmap"].get("zones", {}).items():
            writer.writerow([
                zid,
                zdata.get("visit_count", 0),
                zdata.get("avg_dwell_seconds", round(zdata.get("avg_dwell_ms", 0.0) / 1000.0, 2)),
            ])

        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={store_id}_analytics.csv"},
        )
        
    return data


@app.get("/health")
def health():
    return STORE.health()


@app.get("/events/recent")
def get_recent_events(limit: int = 50, store_id: str | None = None, event_type: str | None = None):
    try:
        from api.intelligence import _parse_timestamp, normalize_store_id, _event_type
    except ImportError:
        def _parse_timestamp(v):
            from datetime import datetime
            return datetime.fromisoformat(str(v).replace("Z", "+00:00")).replace(tzinfo=None)
        def normalize_store_id(s):
            return str(s).upper()
        def _event_type(e):
            return str(e.get("event_type", "")).upper()
            
    events = STORE.load_events(normalize_store_id(store_id) if store_id and store_id.upper() != "ALL" else None)
    parsed = []
    
    filter_et = event_type.strip().upper() if event_type else None
    
    for ev in events:
        if filter_et and filter_et != "ALL" and _event_type(ev) != filter_et:
            continue
        ts_val = ev.get("timestamp") or ev.get("event_timestamp") or ev.get("event_time")
        if ts_val:
            try:
                dt = _parse_timestamp(ts_val)
                if dt:
                    parsed.append((dt, ev))
            except Exception:
                continue
                
    parsed.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in parsed[:limit]]


@app.get("/store-summary")
def store_summary():
    metrics = STORE.metrics("STORE_001")
    heatmap = STORE.heatmap("STORE_001")
    return {
        "store_id": "STORE_001",
        "total_visitors": metrics["unique_visitors"],
        "peak_occupancy": metrics["peak_occupancy"],
        "zones": heatmap["zones"],
    }


@app.get("/analytics")
def analytics():
    return STORE.metrics("STORE_001")


@app.get("/zones")
def zones():
    return STORE.heatmap("STORE_001")


@app.get("/top-zone")
def top_zone():
    heatmap = STORE.heatmap("STORE_001")
    zones = heatmap.get("zones", {})
    if not zones:
        return {}

    top_zone_id = max(zones.items(), key=lambda item: item[1].get("visit_count", 0))[0]
    return {"zone": top_zone_id, **zones[top_zone_id]}

