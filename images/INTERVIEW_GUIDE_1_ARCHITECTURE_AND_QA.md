# Purplle Store Intelligence — Interview Guide (Part 1)
## Project Explanation, Architecture, Core Concepts & Technical Q&A

---

## 1. Project Explanation (How to Pitch It)

**Purplle Store Intelligence** is an end-to-end, event-driven computer vision and retail analytics platform that transforms raw multi-camera CCTV footage into structured behavioral events and actionable store metrics.

### The Business Problem
Physical retail stores lack the granular funnel visibility that e-commerce platforms have (e.g., *how many people walked in, which aisles they browsed, how long they waited in the billing queue, and how many abandoned checkout*). Raw CCTV video alone cannot answer these questions—and naive person-counting scripts wildly overcount by counting staff members, people already inside the store, or the same shopper across multiple cameras.

### The Solution
The system splits the problem into two decoupled layers connected by a structured JSONL event contract (`api/events.jsonl`):
1. **Computer Vision & Tracking Pipeline (`pipeline/detect_track.py`)**: Reads multi-camera store video (`STORE_001` and `STORE_002`), detects and tracks people using **YOLOv8n + ByteTrack**, filters out store staff, resolves cross-camera identities, and emits structured behavioral events (`ENTRY`, `EXIT`, `REENTRY`, `ZONE_ENTER`, `ZONE_DWELL`, `ZONE_EXIT`, `BILLING_QUEUE_JOIN`).
2. **FastAPI Intelligence Service (`app/main.py` & `api/intelligence.py`)**: Ingests and deduplicates events, fuses them with Point-of-Sale (POS) receipt data (`data/bills/bills.csv`), groups events into 30-minute visitor sessions, and computes live **metrics, conversion funnels, spatial heatmaps, hourly trends, zone-to-zone flows, health checks, and operational anomalies**, all served via REST APIs, Swagger (`/docs`), and an interactive Chart.js dashboard (`/dashboard`).

---

## 2. System Architecture & Module Map

```mermaid
flowchart LR
    V["Store CCTV Videos<br/>(Entry, Zone, Billing)"] --> CV["CV Pipeline<br/>pipeline/detect_track.py<br/>(YOLOv8n + ByteTrack)"]
    CV --> U["Staff Filter<br/>pipeline/uniform.py"]
    CV --> R["Cross-Cam ReID<br/>IdentityRegistry / reid_manager.py"]
    CV --> E["Event Log<br/>api/events.jsonl"]
    B["POS Receipts<br/>data/bills/bills.csv"] --> API
    E --> API["FastAPI Intelligence Service<br/>app/main.py + api/intelligence.py"]
    API --> D["Interactive Dashboard<br/>dashboard/index.html (/dashboard)"]
    API --> S["Swagger / REST / CSV Export<br/>(/docs, /stores/{id}/*)"]
```

### Repository Layout
| Path | Responsibility |
| :--- | :--- |
| `pipeline/detect_track.py` | Main multi-threaded CV pipeline (`process_entry_camera`, `process_zone_camera`, `IdentityRegistry`). |
| `pipeline/uniform.py` | Staff uniform detection (`detect_staff_uniform`, `detect_black_uniform`) tailored per store. |
| `pipeline/event_schema.py` | Canonical `Event` dataclass defining required fields (`event_id`, `store_id`, `camera_id`, `visitor_id`, `event_type`, `timestamp`, `zone_id`, `dwell_ms`, `is_staff`, `confidence`). |
| `reid_manager.py` | Deep-learning Re-ID module (`ReIDManager`) using `torchreid`'s `osnet_x1_0` with EMA gallery updates. |
| `app/main.py` | Canonical FastAPI entrypoint, structured JSON logging middleware, exception handlers, static dashboard mount, and REST endpoints. |
| `api/intelligence.py` | `IntelligenceStore`: event normalization, deduplication, `TRK_*` ID resolution, POS correlation (`_correlate_pos`), sessionization, metrics, funnel, heatmap, anomalies, hourly, zone flow, and health. |
| `dashboard/index.html` | Glassmorphism Chart.js UI consuming the FastAPI endpoints. |
| `data/bills/bills.csv` | POS transaction records (`order_id`, `order_date`, `order_time`, `store_id`, `total_amount`). |
| `Dockerfile` / `docker-compose.yml` | Containerized deployment on Python 3.10-slim exposing port `8000`. |

---

## 3. Deep-Dive: Core Concepts an Interviewer Will Ask About

### 3.1 Object Detection with YOLOv8n (`ultralytics`)
- **What it is**: YOLOv8n (nano) is a single-stage anchor-free object detector. In `detect_track.py`, each camera thread instantiates its own `YOLO("yolov8n.pt")` instance to prevent concurrent state mutation.
- **Filtering**: Detections are filtered to `class_id == 0` (COCO `person` class) and `confidence > 0.4`.
- **Frame Skipping (`--skip-frames 3`)**: Processing every 3rd frame triples throughput on CPU while keeping motion continuous enough for ByteTrack's Kalman filter to predict intermediate positions.

### 3.2 Multi-Object Tracking with ByteTrack (`supervision.ByteTrack`)
- **Why tracking is needed**: YOLO detects objects independently on each frame—it has no memory of who is who across frames.
- **How ByteTrack works**:
  1. Uses a **Kalman Filter** to predict where existing tracks should be in the current frame.
  2. Performs **two-stage association** (Hungarian algorithm on IoU): first matches high-confidence detections, then matches remaining **low-confidence detections** (e.g., partially occluded shoppers) to unmatched tracks.
- **Configured parameters in `detect_track.py`**:
  - `track_activation_threshold=0.25`
  - `lost_track_buffer=90` (keeps occluded tracks alive for 90 frames before dropping)
  - `minimum_matching_threshold=0.8`

### 3.3 Cross-Camera Re-Identification (Re-ID)
ByteTrack only maintains IDs *within a single camera*. To link a shopper moving from `CAM3` (Entry) to `CAM1` (Skincare) or `CAM5` (Billing), the project uses two approaches:
1. **Lightweight Appearance + Geometry (`IdentityRegistry` in `pipeline/detect_track.py`)**:
   - `build_signature()` extracts a **514-dimensional feature vector**: a normalized `8×8×8` HSV color histogram (512 dims) + bounding-box aspect ratio (1 dim) + normalized bbox area ratio (1 dim).
   - Matches against the in-memory `_gallery` using **cosine similarity** (`MATCH_THRESHOLD = 0.88`, relaxed to `0.82` or `0.75` when staff uniform is detected).
2. **Deep-Learning Re-ID (`ReIDManager` in `reid_manager.py`)**:
   - Uses `torchreid`'s **`osnet_x1_0`** (Omni-Scale Network) to extract L2-normalized appearance embeddings.
   - Matches via cosine similarity (`similarity_threshold = 0.80`) and updates the gallery embedding with an **Exponential Moving Average (EMA)**: `0.8 * stored + 0.2 * new` so the representation adapts smoothly to pose/lighting changes.

### 3.4 Entry/Exit Boundary Logic (Line Crossing & Entry Box)
- **Why not count first appearance as `ENTRY`?** CCTV clips often start with shoppers already inside the store. Counting first appearance inflates footfall and lowers conversion rate.
- **Store 1 (`CAM3`) — 2D Line Crossing (`get_side`)**:
  - Computes the 2D cross-product sign: `((x - x1) * (y2 - y1)) - ((y - y1) * (x2 - x1))`.
  - Positive = `"inside"`, Negative = `"outside"`.
  - Transitioning `outside → inside` emits `ENTRY` (or `REENTRY` if present in `_exited_visitors`), with a `1.0s` cooldown (`CAM3_LINE_COOLDOWN_SEC`) to prevent jitter-induced double triggers.
- **Store 2 (`CAM_ENTRY1`, `CAM_ENTRY2`) — Entry Box Hysteresis**:
  - Uses `entry_box = (300, 550, 900, 750)`. Above `by1` (550) is `"outside"`; below `by2` (750) is `"inside"`; between `by1` and `by2` preserves the previous state, acting as a dead-band hysteresis zone.

### 3.5 Two-Layer Staff Filtering
Counting staff as shoppers ruins conversion and dwell metrics. Staff are filtered using two complementary signals:
1. **Visual Uniform Detection (`pipeline/uniform.py`)**:
   - **`STORE_001` (`detect_black_uniform`)**: Checks the top 60% of the person crop in HSV space. If `>= 70%` of pixels have Value `V < 50`, flags as black uniform.
   - **`STORE_002` (`detect_staff_uniform`)**: Checks upper body (`15%–65%` height) for dark pink (`H: 140–165, S: 105–255, V: 45–180`, `>= 15%` pixels). On full-body crops (`h >= 1.7 * w`), it also checks lower body (`65%–95%`) with a wider pink range (`H: 135–178`) and **rejects the match if lower-body pink >= 10%**, preventing shoppers in pink dresses from being misclassified as staff.
2. **Behavioral Heuristics**:
   - Seen across `>= 2` cameras and `>= 2` zones with `>= 12` observations within `<= 90s` (`_estimate_staff`).
   - Dwelling in `BILLING` for `>= 60s` (`STAFF_BILLING_DWELL_SEC`).
   - In `IntelligenceStore.load_events()`, if *any* event for a `visitor_id` has `is_staff=True`, staff status is propagated to all events of that `visitor_id` and excluded from all visitor analytics.

### 3.6 Sessionization, POS Correlation & Analytics (`api/intelligence.py`)
- **24-Hour Rolling Window**: `_window_events()` anchors on the store's latest event timestamp and filters to `[latest_ts - 24h, latest_ts]`.
- **Sessionization (`_build_sessions`)**: Groups non-staff events per `visitor_id` into sessions, splitting into a new session if the gap between consecutive events exceeds `SESSION_TIMEOUT = 30 minutes`.
- **POS Correlation (`_correlate_pos`)**: Loads receipts from `data/bills/bills.csv`. For each non-staff session that enters `BILLING`, it looks for an unmatched receipt in the same store within **0 to 300 seconds** after queue join:
  - Match found → injects `QUEUE_COMPLETED` (purchase) with `order_id` and `amount`.
  - No match → injects `QUEUE_ABANDONED`.
- **Spatial Heatmap (`heatmap()`)**: Min-max normalizes `visit_count` (`visit_score`) and `avg_dwell_ms` (`dwell_score`) across zones, averages them into `heat_score` (0–100), and sets `data_confidence = "high"` when `sessions >= 20` (else `"low"`).
- **Anomaly Detection (`anomalies()`)**:
  - `queue_spike`: Active unpurchased queue in last 10 min (`ACTIVE_QUEUE_WINDOW`) is `>= 3` and `>= 1.5x` 7-day baseline (`CRITICAL` if `>= 6`).
  - `conversion_drop`: Today's conversion `< 70%` of 7-day baseline (`CRITICAL` if drop `>= 40%`).
  - `dead_zone`: Historical zone with `0` visits in the last 30 minutes.
  - `STALE_FEED` (`/health`): Latest event lag `> 600s`.

---

## 4. Technical Interview Questions & Answers

### Q1: Why did you decouple the CV pipeline from the FastAPI service using JSONL events instead of calling analytics directly from Python?
**Answer:** Decoupling via an explicit event contract (`Event` dataclass → `events.jsonl`) means:
1. **Independent evolution**: I can upgrade YOLOv8n to YOLOv9 or swap HSV Re-ID for OSNet without touching a single line of analytics or funnel code.
2. **Testability & Replay**: I can test conversion funnels, anomaly thresholds, and POS correlation deterministically by replaying `events.jsonl` or synthetic test payloads without needing GPU inference or video files.
3. **Fault isolation**: If the API restarts, camera workers don't crash; events remain buffered in the log.

### Q2: How do you prevent double-counting a visitor who walks back and forth across the store entrance?
**Answer:** Two mechanisms work together:
1. **Cooldown & Hysteresis**: `CAM3` enforces `CAM3_LINE_COOLDOWN_SEC = 1.0s` between transitions, and `STORE_002` uses an `entry_box` dead-band (`by1=550` to `by2=750`) so hovering on the threshold doesn't flip-flop `inside`/`outside`.
2. **Re-entry & Session Deduplication**: When a visitor exits, `IdentityRegistry.mark_exited()` records them so a return emits `REENTRY` instead of `ENTRY`. Downstream, `IntelligenceStore.funnel()` counts **unique `visitor_id`s per stage**, so even multiple visits in one session never inflate stage counts.

### Q3: Why did you choose ByteTrack over DeepSORT?
**Answer:** ByteTrack associates **both high- and low-confidence detections** using Kalman motion prediction + IoU, which handles brief retail occlusions (e.g., shoppers passing behind display racks) without running a heavy Re-ID CNN on every single frame. That keeps per-camera CPU inference fast, while we handle cross-camera identity separately in `IdentityRegistry` / `ReIDManager`.

### Q4: How does your `detect_staff_uniform` avoid false positives in Store 2?
**Answer:** Store 2 staff wear dark-pink shirts with jeans. A naive pink threshold would misclassify female shoppers wearing pink dresses. So in `pipeline/uniform.py`, we:
1. Restrict the shirt check to the upper body (`15%–65%` of bbox height) using a tight, saturated dark-pink HSV range (`H: 140–165, S: 105–255, V: 45–180`).
2. On full-body crops (`h >= 1.7 * w`), inspect the lower body (`65%–95%`) with a wider pink range (`H: 135–178`); if `>= 10%` of the lower body is also pink, it's rejected as a dress.

### Q5: How do you link an anonymous CV `track_id` to a real purchase without facial recognition?
**Answer:** Through **temporal-spatial POS correlation** (`_correlate_pos` in `api/intelligence.py`). We track when a non-staff visitor enters the `BILLING` camera zone (`t_join`) and match that against POS receipts in `data/bills/bills.csv` for the same store within a **0 to 300-second** forward window. Matched sessions emit `QUEUE_COMPLETED` (with `order_id` and `amount`); unmatched billing sessions emit `QUEUE_ABANDONED`.

### Q6: What happens if a camera only tags someone as staff halfway through their visit (e.g., after dwelling at the billing counter for 60 seconds)?
**Answer:** In `detect_track.py`, once `dwell >= 60s` in `BILLING` (or `>= 2` cameras/zones in `<= 90s`), `profile["is_staff"]` flips to `True`. Then, in `IntelligenceStore.load_events()`, a post-processing pass collects all `visitor_id`s that have *any* event with `is_staff=True` and **propagates `is_staff=True` retroactively** to all events for that `visitor_id`, ensuring their earlier `ENTRY` and `ZONE_ENTER` events are also excluded from visitor analytics.

### Q7: How does your ingestion endpoint handle malformed payloads, duplicates, and store ID variations?
**Answer:** `POST /events/ingest` accepts JSON arrays, NDJSON, or a `source_path` file. `_normalize_event()` maps aliases (`ST1001` → `STORE_001`, `ST1008` → `STORE_002`, `track_id` → `TRK_<id>`, `wait_seconds` → `dwell_ms`), validates required fields against `Event`, rejects batches `> 500` events, and deduplicates against `existing_ids` and in-batch `seen_ids` by `event_id`, returning `partial_success` with per-index error details if some events fail.

### Q8: How would you scale this from 2 stores on a single machine to 100+ stores in production?
**Answer:**
1. **Ingestion & Storage**: Replace `api/events.jsonl` with **Kafka** for event streaming, **PostgreSQL / TimescaleDB** for time-series event storage, and **Redis** for O(1) `event_id` deduplication and cached dashboard metrics.
2. **Compute**: Run YOLOv8 + ByteTrack + `osnet_x1_0` on **edge GPU nodes** (e.g., NVIDIA Jetson / TensorRT) at each store, pushing lightweight JSON events over HTTPS/MQTT to the central API rather than streaming raw video to the cloud.
3. **POS Sync**: Replace CSV polling with a webhook or CDC (Change Data Capture) stream from the POS system, and map specific billing sub-zones (`POS_1`, `POS_2`) to terminal IDs for multi-counter accuracy.
