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

## What I Would Improve With More Time

* Move from JSONL file storage to a database if concurrency or retention grows
* Cross-camera re-identification
* Staff classification model
* Queue depth estimation
* Real-time event streaming with Kafka
* PostgreSQL deployment
* Dashboard visualizations
* Automated zone discovery

These improvements would increase production readiness while preserving the existing architecture.
