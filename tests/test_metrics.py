from api.intelligence import IntelligenceStore


def test_metrics_excludes_staff(tmp_path):
    events_file = tmp_path / "events.jsonl"
    events_file.write_text(
        "\n".join(
            [
                '{"event_id":"1","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T00:00:00","zone_id":"SKINCARE","dwell_ms":0,"is_staff":false,"confidence":0.9}',
                '{"event_id":"2","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"V1","event_type":"ZONE_EXIT","timestamp":"2026-06-01T00:10:00","zone_id":"SKINCARE","dwell_ms":600000,"is_staff":false,"confidence":0.9}',
                '{"event_id":"3","store_id":"STORE_001","camera_id":"CAM1","visitor_id":"S1","event_type":"ZONE_ENTER","timestamp":"2026-06-01T00:20:00","zone_id":"SKINCARE","dwell_ms":0,"is_staff":true,"confidence":0.9}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    store = IntelligenceStore(events_file)
    metrics = store.metrics("STORE_001")

    assert metrics["unique_visitors"] == 1
    assert metrics["queue_depth"] == 0
