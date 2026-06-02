# PROMPT: Generate a test for calculating store metrics, ensuring staff events are excluded.
# CHANGES MADE: Customized event JSON blocks and verified that staff visitors are excluded from metrics calculation.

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


def test_sample_events_format_parsing(tmp_path):
    events_file = tmp_path / "events.jsonl"
    events_file.write_text(
        "\n".join(
            [
                '{"event_type":"entry","id_token":"ID_60001","store_code":"store_1008","camera_id":"cam1","event_timestamp":"2026-04-10T12:30:05.120000","is_staff":false,"gender_pred":"F","age_pred":28,"age_bucket":"25-34","is_face_hidden":false,"group_id":null,"group_size":null}',
                '{"event_type":"zone_entered","track_id":101,"store_id":"ST1008","camera_id":"CAM2","zone_id":"MAIN_FLOOR","zone_name":"Main Floor Zone","zone_type":"SHELF","is_revenue_zone":"Yes","event_time":"2026-04-10T12:30:45.280000","zone_hotspot_x":412.6,"zone_hotspot_y":238.4,"gender":"F","age":28,"age_bucket":"25-34"}',
                '{"event_type":"zone_exited","track_id":101,"store_id":"ST1008","camera_id":"CAM2","zone_id":"MAIN_FLOOR","zone_name":"Main Floor Zone","zone_type":"SHELF","is_revenue_zone":"Yes","event_time":"2026-04-10T12:31:18.720000","zone_hotspot_x":418.2,"zone_hotspot_y":241.0,"gender":"F","age":28,"age_bucket":"25-34"}',
                '{"event_type":"exit","id_token":"ID_60001","store_code":"store_1008","camera_id":"cam1","event_timestamp":"2026-04-10T12:32:44.360000","is_staff":false,"gender_pred":"F","age_pred":28,"age_bucket":"25-34","is_face_hidden":false,"group_id":null,"group_size":null}'
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    store = IntelligenceStore(events_file)
    events = store.load_events("STORE_002")
    
    assert len(events) == 4
    for ev in events:
        assert ev["store_id"] == "STORE_002"
        assert ev["visitor_id"] == "ID_60001"


def test_billing_metrics(tmp_path):
    events_file = tmp_path / "events.jsonl"
    events_file.write_text(
        "\n".join(
            [
                '{"event_id":"1","store_id":"ST1008","camera_id":"CAM_BILLING","visitor_id":"ID_60001","event_type":"ENTRY","timestamp":"2026-04-10T12:30:00.000Z","zone_id":"ENTRY","dwell_ms":0,"is_staff":false,"confidence":0.9}',
                '{"event_id":"2","store_id":"ST1008","camera_id":"CAM_BILLING","visitor_id":"ID_60001","event_type":"ZONE_ENTER","timestamp":"2026-04-10T12:30:05.000Z","zone_id":"BILLING","dwell_ms":0,"is_staff":false,"confidence":0.9}',
                '{"event_id":"3","store_id":"ST1008","camera_id":"CAM_BILLING","visitor_id":"ID_60001","event_type":"ZONE_EXIT","timestamp":"2026-04-10T12:30:15.000Z","zone_id":"BILLING","dwell_ms":10000,"is_staff":false,"confidence":0.9}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    store = IntelligenceStore(events_file)
    metrics = store.metrics("STORE_002")
    funnel = store.funnel("STORE_002")

    assert metrics["store_id"] == "STORE_002"
    assert metrics["queue_depth"] == 1
    assert metrics["queue_sessions"] == 1
    assert metrics["avg_dwell_by_zone"].get("BILLING") == 10000.0
    
    billing_stage = next(stage for stage in funnel["stages"] if stage["stage"] == "Billing Queue")
    assert billing_stage["count"] == 1


