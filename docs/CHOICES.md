# CHOICES.md

# Engineering Decisions and Trade-Offs

## Decision 1: Detection Model Selection

### Problem

The system must detect people reliably in CCTV footage containing occlusions, crowds, varying lighting conditions, and multiple camera perspectives.

### Options Considered

1. YOLOv8
2. YOLOv9
3. RT-DETR

### AI Recommendation

AI-assisted comparison suggested YOLOv8 because:

* Stable ecosystem
* Extensive community support
* Fast inference
* Simple deployment

### Choice Made

YOLOv8 + ByteTrack

### Reasoning

The challenge emphasizes end-to-end system delivery rather than maximizing benchmark accuracy.

YOLOv8 provides sufficient detection quality while minimizing engineering complexity.

ByteTrack complements YOLOv8 by maintaining stable identities across frames.

This combination allowed more time to focus on event generation and business logic.

### Trade-Off

Potentially lower accuracy than larger transformer-based detectors, but significantly faster development and debugging.

---

## Decision 2: Event Schema Design

### Problem

Computer vision outputs must be converted into business-relevant analytics.

### Options Considered

Option A:

Store raw detections directly.

Option B:

Generate structured behavioral events.

### AI Recommendation

AI suggested using event-based architecture because it decouples analytics from detection implementation.

### Choice Made

Structured event architecture.

Example events:

* ENTRY
* EXIT
* ZONE_ENTER
* ZONE_EXIT
* ZONE_DWELL
* BILLING_QUEUE
* QUEUE_ENTER
* PURCHASE

### Reasoning

Business metrics operate on behavior rather than bounding boxes.

A conversion funnel requires knowledge of visitor actions, not object coordinates.

Structured events create a stable interface between detection and analytics.

### Trade-Off

Additional implementation complexity, but substantially better maintainability and testability.

### Later Extension

The event model was later extended with:

* `is_staff` to exclude employees from visitor analytics
* `dwell_ms` for zone dwell calculations
* `confidence` for downstream scoring and debugging
* `metadata` for pipeline-specific enrichment

---

## Decision 3: API Architecture

### Problem

The system requires ingestion, analytics computation, health monitoring, and anomaly detection.

### Options Considered

1. Flask
2. FastAPI
3. Node.js Express

### AI Recommendation

FastAPI was recommended due to automatic validation, type safety, and OpenAPI support.

### Choice Made

FastAPI

### Reasoning

FastAPI provides:

* Automatic request validation
* Interactive API documentation
* Strong typing through Pydantic
* Excellent developer experience

The challenge scoring emphasizes correctness and production readiness, making FastAPI a strong fit.

### Trade-Off

Slightly more structured than Flask, but the validation benefits outweigh the learning curve.

The implemented endpoints include ingest, metrics, funnel, heatmap, anomalies, health, and a few legacy helper routes for backward compatibility.

---

## Additional Decision: Entry Detection Logic

### Problem

A person appearing in a frame does not necessarily mean they entered the store.

### Options Considered

1. First appearance equals ENTRY
2. Physical boundary crossing

### AI Recommendation

Initial AI suggestions included first appearance as ENTRY.

### Choice Made

Boundary crossing detection.

### Reasoning

Some videos begin with customers already inside the store.

Using first appearance would inflate visitor counts and reduce conversion accuracy.

A manually defined entrance boundary provides a more realistic approximation of actual visitor flow.

### Trade-Off

Requires calibration for each camera but produces more accurate business metrics.

---

## Decision 4: SQLite (`api/events.db`) + In-Memory Caching over Raw JSONL Reads

### Problem

Re-reading and normalizing `api/events.jsonl` from disk on every concurrent dashboard request caused high memory spikes on 512 MB cloud containers and $O(N)$ deduplication scans.

### Options Considered

1. Raw JSONL file reads on every request
2. SQLite (`api/events.db`, WAL mode) + `(mtime, size)` in-memory cache
3. External PostgreSQL + Redis

### Choice Made

SQLite, paired with `(mtime, size)` in-memory caching in `IntelligenceStore`.

### Reasoning

* Zero external infrastructure required (uses Python's built-in `sqlite3`)
* $O(1)$ `event_id` deduplication via `PRIMARY KEY`
* Eliminates redundant file parsing across parallel dashboard API calls
* Keeps `api/events.jsonl` in sync for easy inspection and test replay

### Trade-Off

Single-node local disk persistence (not horizontally shared across multiple API replicas), which can be swapped for PostgreSQL + Kafka behind `IntelligenceStore` when scaling to many stores.

---

## What I Would Improve With More Time

* Migrate from single-node SQLite (`api/events.db`) to PostgreSQL/TimescaleDB + Kafka if multi-instance concurrency or long-term retention grows
* Run `ReIDManager` (`osnet_x1_0`) on batched GPU workers in place of CPU HSV histograms for cross-camera re-identification
* Train a lightweight staff classification model using behavioral weak labels
* Map specific billing sub-zones (`POS_1`, `POS_2`) to POS terminal IDs
* Build a UI-based camera calibration tool for automated zone onboarding

These improvements would increase production readiness while preserving the existing architecture.
