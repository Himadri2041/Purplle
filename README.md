# Purplle
# Store Intelligence

Store Intelligence is a computer-vision analytics workspace that turns CCTV footage into structured retail events and business metrics.

The system has two main parts:

1. A detection and tracking pipeline that reads camera video, tracks people, and writes JSONL events.
2. A FastAPI intelligence service backed by **SQLite (`api/events.db`)** that ingests and deduplicates events (from `api/events.jsonl`) and computes metrics, funnels, heatmaps, anomalies, and health data.

## CCTV Detection & Tracking Previews

| Store 1 Entry (`CAM3`) | Store 2 Entry (`CAM_ENTRY1` / `CAM_ENTRY2`) |
| :---: | :---: |
| <img src="images/entry_store1.png" alt="Store 1 Entry Detection" width="420" /> | <img src="images/entry_strore2.png" alt="Store 2 Entry Detection" width="420" /> |

| Billing Queue Tracking (`BILLING`) | Staff Uniform Filtering |
| :---: | :---: |
| <img src="images/billing.png" alt="Billing Queue Detection" width="420" /> | <img src="images/staff.png" alt="Staff Uniform Detection" width="420" /> |

## Project Layout

- `pipeline/` detection, tracking, event generation, and staff filtering logic
- `app/` canonical FastAPI app and shared service wrappers
- `api/` intelligence store (`intelligence.py`), SQLite database (`events.db`), event log (`events.jsonl`), and compatibility shims
- `docs/` design notes, engineering decisions, and interview guides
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
- `GET /stores`
- `GET /stores/{store_id}/metrics`
- `GET /stores/{store_id}/funnel`
- `GET /stores/{store_id}/heatmap`
- `GET /stores/{store_id}/anomalies`
- `GET /stores/{store_id}/hourly`
- `GET /stores/{store_id}/zone-flow`
- `GET /stores/{store_id}/export` (`?format=json|csv`)
- `GET /events/recent`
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

- `api/events.db` is the primary SQLite event store ( updated on `POST /events/ingest` alongside `api/events.jsonl`).
- `app` is the canonical application package.
- `api` is kept for storage, analytics, and backward compatibility.
- Design details and trade-offs are documented in `docs/DESIGN.md` and `docs/CHOICES.md`.

## Quick Verification

```powershell
venv\Scripts\python.exe -c "from app.main import app; print(app.title)"
```
