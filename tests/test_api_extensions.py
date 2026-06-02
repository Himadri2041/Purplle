from fastapi.testclient import TestClient
from app.main import app
from api.intelligence import IntelligenceStore

client = TestClient(app)

def test_get_stores():
    response = client.get("/stores")
    assert response.status_code == 200
    data = response.json()
    assert "stores" in data
    assert isinstance(data["stores"], list)
    assert len(data["stores"]) > 0


def test_hourly_metrics(tmp_path):
    events_file = tmp_path / "events.jsonl"
    events_file.write_text(
        "\n".join([
            '{"event_id":"1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ENTRY","timestamp":"2026-06-01T10:15:00","zone_id":"ENTRY","dwell_ms":0,"is_staff":false,"confidence":0.9}',
            '{"event_id":"2","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T10:20:00","zone_id":"SKINCARE","dwell_ms":0,"is_staff":false,"confidence":0.9}',
            '{"event_id":"3","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"PURCHASE","timestamp":"2026-06-01T10:35:00","zone_id":"BILLING","dwell_ms":0,"is_staff":false,"confidence":0.9}',
        ]) + "\n",
        encoding="utf-8"
    )

    store = IntelligenceStore(events_file)
    result = store.hourly("STORE_001")
    assert result["store_id"] == "STORE_001"
    assert "hourly_data" in result
    
    hour_10 = next((h for h in result["hourly_data"] if h["hour"] == 10), None)
    assert hour_10 is not None
    assert hour_10["visitors"] == 1
    assert hour_10["entries"] == 1
    assert hour_10["purchases"] == 1


def test_zone_flow(tmp_path):
    events_file = tmp_path / "events.jsonl"
    events_file.write_text(
        "\n".join([
            '{"event_id":"1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ENTRY","timestamp":"2026-06-01T10:00:00","zone_id":"ENTRY","dwell_ms":0,"is_staff":false,"confidence":0.9}',
            '{"event_id":"2","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T10:05:00","zone_id":"SKINCARE","dwell_ms":0,"is_staff":false,"confidence":0.9}',
            '{"event_id":"3","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T10:15:00","zone_id":"BILLING","dwell_ms":0,"is_staff":false,"confidence":0.9}',
        ]) + "\n",
        encoding="utf-8"
    )

    store = IntelligenceStore(events_file)
    flow = store.zone_flow("STORE_001")
    assert flow["store_id"] == "STORE_001"
    assert "nodes" in flow
    assert "links" in flow
    assert len(flow["links"]) > 0
    # Check link from ENTRY to SKINCARE
    entry_to_skin = next((l for l in flow["links"] if l["source"] == "ENTRY" and l["target"] == "SKINCARE"), None)
    assert entry_to_skin is not None
    assert entry_to_skin["value"] == 1


def test_export_endpoints():
    # JSON Export
    res_json = client.get("/stores/STORE_001/export?format=json")
    assert res_json.status_code == 200
    data = res_json.json()
    assert data["store_id"] == "STORE_001"
    assert "metrics" in data
    assert "funnel" in data
    assert "heatmap" in data

    # CSV Export
    res_csv = client.get("/stores/STORE_001/export?format=csv")
    assert res_csv.status_code == 200
    assert "text/csv" in res_csv.headers["content-type"]
    assert "STORE_001_analytics.csv" in res_csv.headers["content-disposition"]
    assert b"METRICS SUMMARY" in res_csv.content


def test_events_recent_filtering():
    res = client.get("/events/recent?limit=10&event_type=ENTRY")
    assert res.status_code == 200
    events = res.json()
    assert isinstance(events, list)
    for ev in events:
        assert ev.get("event_type", "").upper() == "ENTRY"
