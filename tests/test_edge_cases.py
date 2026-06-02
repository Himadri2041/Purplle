# PROMPT: Create edge-case unit tests including empty store, all-staff clips, zero purchases, funnel re-entry, and error handling.
# CHANGES MADE: Implemented pytest test cases validating API behavior under zero events, staff-only events, POS mismatching, duplicate visitor entry/re-entry, and structured API error responses using TestClient.

import pytest
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import patch
from fastapi.testclient import TestClient

from api.intelligence import STORE
from app.main import app

@pytest.fixture
def temp_store_files(tmp_path):
    events_file = tmp_path / "events_test.jsonl"
    bills_file = tmp_path / "bills_test.csv"
    
    # Save original values
    orig_events = STORE.events_file
    orig_bills_p = STORE.bills_file_primary
    orig_bills_s = STORE.bills_file_secondary
    
    # Patch
    STORE.events_file = events_file
    STORE.bills_file_primary = bills_file
    STORE.bills_file_secondary = bills_file
    
    yield events_file, bills_file
    
    # Restore
    STORE.events_file = orig_events
    STORE.bills_file_primary = orig_bills_p
    STORE.bills_file_secondary = orig_bills_s


def test_empty_store(temp_store_files):
    events_file, bills_file = temp_store_files
    events_file.write_text("", encoding="utf-8")
    
    metrics = STORE.metrics("STORE_001")
    assert metrics["unique_visitors"] == 0
    assert metrics["conversion_rate"] == 0.0
    assert metrics["queue_depth"] == 0
    assert metrics["current_occupancy"] == 0
    assert metrics["peak_occupancy"] == 0
    assert metrics["avg_dwell_by_zone"] == {}
    
    funnel = STORE.funnel("STORE_001")
    assert funnel["sessions"] == 0
    assert funnel["stages"] == []
    
    heatmap = STORE.heatmap("STORE_001")
    assert heatmap["data_confidence"] == "low"
    assert heatmap["session_count"] == 0
    assert heatmap["zones"] == {}
    
    anomalies = STORE.anomalies("STORE_001")
    assert anomalies["anomalies"] == []


def test_all_staff_clip(temp_store_files):
    events_file, bills_file = temp_store_files
    events = [
        '{"event_id":"e1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"STAFF_1","event_type":"ENTRY","timestamp":"2026-06-01T12:00:00","zone_id":"ENTRY","dwell_ms":0,"is_staff":true,"confidence":0.95}',
        '{"event_id":"e2","store_id":"STORE_001","camera_id":"CAM2","visitor_id":"STAFF_1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T12:05:00","zone_id":"SKINCARE","dwell_ms":0,"is_staff":true,"confidence":0.95}',
        '{"event_id":"e3","store_id":"STORE_001","camera_id":"CAM2","visitor_id":"STAFF_1","event_type":"ZONE_EXIT","timestamp":"2026-06-01T12:10:00","zone_id":"SKINCARE","dwell_ms":300000,"is_staff":true,"confidence":0.95}',
        '{"event_id":"e4","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"STAFF_1","event_type":"EXIT","timestamp":"2026-06-01T12:15:00","zone_id":"EXIT","dwell_ms":0,"is_staff":true,"confidence":0.95}'
    ]
    events_file.write_text("\n".join(events) + "\n", encoding="utf-8")
    
    metrics = STORE.metrics("STORE_001")
    assert metrics["unique_visitors"] == 0
    assert metrics["current_occupancy"] == 0
    assert metrics["peak_occupancy"] == 0
    assert metrics["avg_dwell_by_zone"] == {}
    
    funnel = STORE.funnel("STORE_001")
    assert funnel["sessions"] == 0


def test_zero_purchases_pos_mismatch(temp_store_files):
    events_file, bills_file = temp_store_files
    
    # Customer visits billing queue but no bills.csv entry is found
    events = [
        '{"event_id":"c1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"CUST_1","event_type":"ENTRY","timestamp":"2026-06-01T12:00:00","zone_id":"ENTRY","dwell_ms":0,"is_staff":false,"confidence":0.95}',
        '{"event_id":"c2","store_id":"STORE_001","camera_id":"CAM3","visitor_id":"CUST_1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T12:05:00","zone_id":"BILLING","dwell_ms":0,"is_staff":false,"confidence":0.95}',
        '{"event_id":"c3","store_id":"STORE_001","camera_id":"CAM3","visitor_id":"CUST_1","event_type":"ZONE_EXIT","timestamp":"2026-06-01T12:15:00","zone_id":"BILLING","dwell_ms":600000,"is_staff":false,"confidence":0.95}',
        '{"event_id":"c4","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"CUST_1","event_type":"EXIT","timestamp":"2026-06-01T12:20:00","zone_id":"EXIT","dwell_ms":0,"is_staff":false,"confidence":0.95}'
    ]
    events_file.write_text("\n".join(events) + "\n", encoding="utf-8")
    
    # Empty bills CSV
    bills_file.write_text("order_id,store_id,order_date,order_time,total_amount\n", encoding="utf-8")
    
    metrics = STORE.metrics("STORE_001")
    assert metrics["unique_visitors"] == 1
    assert metrics["purchase_sessions"] == 0
    assert metrics["conversion_rate"] == 0.0
    # Queue abandonment rate is 100%
    assert metrics["abandonment_rate"] == 100.0


def test_funnel_reentry_deduplication(temp_store_files):
    events_file, bills_file = temp_store_files
    
    # Same visitor has two distinct sessions (separated by >30 mins timeout)
    # Session 1: Entry, Zone Visit, Billing Queue
    # Session 2: Entry, Zone Visit, Billing Queue, Purchase
    events = [
        # Session 1
        '{"event_id":"s1_1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"CUST_1","event_type":"ENTRY","timestamp":"2026-06-01T12:00:00","zone_id":"ENTRY","dwell_ms":0,"is_staff":false,"confidence":0.95}',
        '{"event_id":"s1_2","store_id":"STORE_001","camera_id":"CAM2","visitor_id":"CUST_1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T12:05:00","zone_id":"SKINCARE","dwell_ms":0,"is_staff":false,"confidence":0.95}',
        '{"event_id":"s1_3","store_id":"STORE_001","camera_id":"CAM3","visitor_id":"CUST_1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T12:10:00","zone_id":"BILLING","dwell_ms":0,"is_staff":false,"confidence":0.95}',
        '{"event_id":"s1_4","store_id":"STORE_001","camera_id":"CAM3","visitor_id":"CUST_1","event_type":"ZONE_EXIT","timestamp":"2026-06-01T12:15:00","zone_id":"BILLING","dwell_ms":300000,"is_staff":false,"confidence":0.95}',
        # Session 2 (35 minutes later)
        '{"event_id":"s2_1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"CUST_1","event_type":"ENTRY","timestamp":"2026-06-01T12:50:00","zone_id":"ENTRY","dwell_ms":0,"is_staff":false,"confidence":0.95}',
        '{"event_id":"s2_2","store_id":"STORE_001","camera_id":"CAM2","visitor_id":"CUST_1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T12:55:00","zone_id":"SKINCARE","dwell_ms":0,"is_staff":false,"confidence":0.95}',
        '{"event_id":"s2_3","store_id":"STORE_001","camera_id":"CAM3","visitor_id":"CUST_1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T13:00:00","zone_id":"BILLING","dwell_ms":0,"is_staff":false,"confidence":0.95}'
    ]
    events_file.write_text("\n".join(events) + "\n", encoding="utf-8")
    
    # A matching transaction for Session 2
    bills_file.write_text(
        "order_id,store_id,order_date,order_time,total_amount\n"
        "TX100,STORE_001,01-06-2026,13:02:00,45.50\n",
        encoding="utf-8"
    )
    
    # Let's check funnel stages
    funnel = STORE.funnel("STORE_001")
    
    # There should be 2 sessions in total
    assert funnel["sessions"] == 2
    
    # Each stage must count unique visitor count (1 visitor)
    for stage in funnel["stages"]:
        assert stage["count"] == 1, f"Stage {stage['stage']} has count {stage['count']} instead of 1"


def test_api_error_handling_503(temp_store_files):
    client = TestClient(app)
    
    # Mocking load_events to raise OSError
    with patch.object(STORE, "load_events", side_effect=OSError("Failed to read events file")):
        response = client.get("/stores/STORE_001/metrics")
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "error"
        assert "temporarily unavailable" in data["message"]
        assert "Failed to read events file" in data["detail"]


def test_api_ingest_validation(temp_store_files):
    client = TestClient(app)
    events_file, bills_file = temp_store_files
    
    # Ingest from a specific source file using query parameter
    source_file = events_file.parent / "source_test.jsonl"
    source_file.write_text(
        '{"event_id":"ingest_1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"VIS_1","event_type":"ENTRY","timestamp":"2026-06-01T12:00:00","zone_id":"ENTRY","dwell_ms":0,"is_staff":false,"confidence":0.95}\n',
        encoding="utf-8"
    )
    
    response = client.post("/events/ingest", params={"source_path": str(source_file)})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["accepted"] == 1
    
    # Invalid JSON array validation
    response = client.post("/events/ingest", content="invalid json")
    assert response.status_code == 422
    assert "could not parse body as JSON array or NDJSON" in response.json()["message"]["error"]


def test_recent_events(temp_store_files):
    client = TestClient(app)
    events_file, _ = temp_store_files
    
    events = [
        '{"event_id":"e1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ENTRY","timestamp":"2026-06-01T12:00:00","zone_id":"ENTRY","dwell_ms":0,"is_staff":false,"confidence":0.95}',
        '{"event_id":"e2","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"EXIT","timestamp":"2026-06-01T12:10:00","zone_id":"EXIT","dwell_ms":600000,"is_staff":false,"confidence":0.95}'
    ]
    events_file.write_text("\n".join(events) + "\n", encoding="utf-8")
    
    response = client.get("/events/recent?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    # Sorted reverse chronologically
    assert data[0]["event_id"] == "e2"
    assert data[1]["event_id"] == "e1"
