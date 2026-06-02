# PROMPT: Generate a test for anomaly detection, ensuring dead zones are correctly flagged.
# CHANGES MADE: Configured event timestamps and asserted that a dead zone anomaly type is present.

from api.intelligence import IntelligenceStore


def test_anomalies_detect_dead_zone(tmp_path):
    events_file = tmp_path / "events.jsonl"
    events_file.write_text(
        "\n".join(
            [
                '{"event_id":"1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T00:00:00","zone_id":"SKINCARE","dwell_ms":0,"is_staff":false,"confidence":0.9}',
                '{"event_id":"2","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V2","event_type":"ZONE_ENTER","timestamp":"2026-06-01T01:00:00","zone_id":"MAKEUP","dwell_ms":0,"is_staff":false,"confidence":0.9}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    store = IntelligenceStore(events_file)
    anomalies = store.anomalies("STORE_001")

    assert any(item["type"] == "dead_zone" for item in anomalies["anomalies"])
