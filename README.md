# Purplle
# Store Intelligence

Store Intelligence is a computer-vision analytics workspace that turns CCTV footage into structured retail events and business metrics.

The system has two main parts:

1. A detection and tracking pipeline that reads camera video, tracks people, and writes JSONL events.
2. A FastAPI intelligence service that ingests those events and computes metrics, funnels, heatmaps, anomalies, and health data.

## Project Layout

- `pipeline/` detection, tracking, event generation, and staff filtering logic
- `app/` canonical FastAPI app and shared service wrappers
- `api/` compatibility shim, intelligence store, and local `events.jsonl`
- `docs/` design notes and engineering decisions
- `tests/` smoke and analytics tests

## Requirements

- Python 3.12 or compatible Python 3.x
- Dependencies from `requirements.txt`
- Windows PowerShell or any shell that can run `uvicorn`

## Setup

Create and activate the virtual environment, then install dependencies:

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you need to activate the virtual environment manually on Windows:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& .\venv\Scripts\Activate.ps1
```

## Run the API

Start the FastAPI app with the canonical entrypoint:

```powershell
venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Once running, the application is accessible at the following local URLs:
- **API Root**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **Interactive Dashboard**: [http://127.0.0.1:8000/dashboard/](http://127.0.0.1:8000/dashboard/)
- **API Documentation (Swagger UI)**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)


## Run the Detection Pipeline

The main pipeline entrypoint is:

```powershell
python detect_track.py
```

The pipeline uses YOLOv8 + ByteTrack and writes structured events into `api/events.jsonl`.

## Ingest Events

The ingest endpoint accepts either a JSON array, NDJSON payload, or a file-backed ingest when no body is sent.

```powershell
Invoke-RestMethod -Method Post `
	-Uri "http://127.0.0.1:8000/events/ingest?source_path=C:\Users\Himadri\Downloads\purple2\purple\api\events.jsonl"
```

You can also POST a JSON array directly:

```powershell
Invoke-RestMethod -Method Post `
	-Uri "http://127.0.0.1:8000/events/ingest" `
	-ContentType "application/json" `
	-Body (Get-Content .\api\events.jsonl -Raw)
```

## Available API Endpoints

- `POST /events/ingest`
- `GET /stores/{store_id}/metrics`
- `GET /stores/{store_id}/funnel`
- `GET /stores/{store_id}/heatmap`
- `GET /stores/{store_id}/anomalies`
- `GET /health`
- `GET /store-summary`
- `GET /analytics`
- `GET /zones`
- `GET /top-zone`

## What The System Does

- Detects people in store footage
- Tracks visitors across frames
- Generates structured events such as ENTRY, EXIT, ZONE_ENTER, ZONE_EXIT, BILLING_QUEUE, and PURCHASE
- Excludes staff from visitor analytics
- Computes conversion, dwell, queue, and occupancy metrics
- Detects queue spikes, conversion drops, dead zones, and stale feeds

## Notes

- `api/events.jsonl` is the local event log and source of truth for analytics.
- `app` is the canonical application package.
- `api` is kept for backward compatibility.
- Design details and trade-offs are documented in `docs/DESIGN.md` and `docs/CHOICES.md`.

## Quick Verification

```powershell
venv\Scripts\python.exe -c "from app.main import app; print(app.title)"
```
