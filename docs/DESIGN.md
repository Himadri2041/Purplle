# DESIGN.md

# Store Intelligence System Design

## Overview

The goal of this project is to transform raw CCTV footage into actionable retail analytics. The system processes video feeds from store cameras, generates structured behavioral events, ingests those events into a backend service, and computes business metrics such as visitor counts, conversion rates, funnel drop-offs, and operational anomalies.

The architecture follows an event-driven design where computer vision components are decoupled from business analytics. This separation allows improvements in detection quality without changing downstream analytics logic.

---

# System Architecture

Raw CCTV Video

↓

Detection & Tracking Layer

↓

Event Generation Layer

↓

Intelligence API

↓

Analytics & Dashboard

## Detection Layer

The detection layer processes CCTV footage and identifies people present in the scene.

Components:

* YOLOv8 for person detection
* ByteTrack for multi-object tracking
* Entrance boundary crossing logic
* Event generation module

The entry camera is used to determine visitor sessions. A slanted entrance boundary was manually defined based on the physical store entrance visible in the footage. A visitor crossing from the outside region to the inside region generates an ENTRY event. Crossing in the opposite direction generates an EXIT event.

This approach avoids incorrectly counting people who are already inside the store when the video begins.

---

## Tracking Layer

YOLO detections are passed into ByteTrack.

ByteTrack provides stable track IDs over time and handles temporary missed detections better than assigning IDs manually.

Each track ID becomes the basis for a visitor session identifier.

Example:

Track ID 12

↓

Visitor ID VIS_12

The system maintains state for every active visitor and tracks transitions across regions.

---

## Event Layer

The detection pipeline emits structured JSON events.

Example:

{
"event_id": "...",
"visitor_id": "VIS_12",
"event_type": "ENTRY"
}

The event layer acts as a contract between computer vision and analytics.

Benefits:

* Detection can evolve independently
* Analytics logic remains unchanged
* Events can be replayed for testing
* Historical analysis becomes possible

Events are written to JSONL format and later ingested by the API.

---

## Intelligence API

The backend is implemented using FastAPI.

Responsibilities:

* Event ingestion
* Event validation
* Deduplication
* Metrics computation
* Funnel computation
* Health monitoring
* Anomaly detection

FastAPI was selected because:

* High performance
* Automatic OpenAPI documentation
* Simple integration with Pydantic models
* Minimal development overhead

---

## Storage Layer

The current implementation uses a file-backed JSONL event store.

Reasons:

* Lightweight
* No external setup
* Sufficient for challenge scale
* Easy Docker integration
* Easy to replay events for testing and analytics recomputation

Events are validated and appended to `api/events.jsonl`, which becomes the source of truth for analytics calculations.

The API also supports ingesting the repository's event file directly when no request body is provided.

---

## Metrics Engine

The metrics engine computes:

* Unique visitors
* Conversion rate
* Average dwell time
* Queue depth
* Abandonment rate

Metrics are calculated from stored events rather than cached values to ensure consistency.

---

## Funnel Computation

The funnel endpoint aggregates visitor sessions:

ENTRY

↓

ZONE VISIT

↓

BILLING QUEUE

↓

PURCHASE

Each visitor session contributes only once to each stage to avoid double counting.

Re-entry events are linked back to the same visitor session whenever possible.

---

## Anomaly Detection

The anomaly engine continuously evaluates operational signals.

Implemented anomaly categories:

* Queue spike
* Conversion drop
* Dead zone
* Stale feed

Each anomaly includes:

* Severity level
* Description
* Suggested action

This transforms raw analytics into actionable operational insights.

Additional implemented behaviors include staff exclusion from visitor analytics, queue spike detection, conversion drop detection, dead-zone detection, and stale-feed health checks.

---

# Scalability Considerations

The challenge dataset is small, but the design supports future growth.

Potential upgrades:

* PostgreSQL instead of SQLite
* Kafka event streaming
* Redis caching
* Distributed detection workers
* Real-time dashboards

The event-driven architecture minimizes coupling and enables these upgrades with minimal changes.

---

# AI-Assisted Decisions

## Detection Model Selection

AI tools were used to compare YOLOv8, RT-DETR, and YOLOv9.

The recommendation was to use YOLOv8 because of its maturity, strong documentation, and straightforward integration with ByteTrack.

After testing, this recommendation was accepted because inference speed and ease of deployment were more important than marginal accuracy improvements.

---

## Entry Detection Strategy

An AI-assisted discussion suggested using first appearance as an ENTRY signal.

This recommendation was rejected because people can already be inside the store when footage begins.

Instead, boundary crossing logic was implemented using a manually defined entrance line.

This produced more reliable session creation.

## Staff Handling Strategy

The implementation also adds staff classification heuristics so staff are not counted as visitors.

Signals currently used include:

* Black-uniform detection on the person bounding box
* Repeated presence across cameras and zones
* Billing-area dwell behavior

Staff events are excluded from visitor counts, funnel stages, and zone analytics.

---

## System Architecture

AI tools suggested both tightly coupled and event-driven designs.

The event-driven architecture was selected because it separates computer vision concerns from business analytics and makes testing significantly easier through event replay.
