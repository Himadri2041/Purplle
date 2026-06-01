from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

try:
    from api.intelligence import STORE
except ImportError:  # pragma: no cover
    from .ingestion import STORE


app = FastAPI(title="Store Intelligence API")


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


@app.get("/health")
def health():
    return STORE.health()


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
