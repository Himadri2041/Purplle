# PROMPT: Generate a smoke test for the pipeline event emitter that writes a dataclass Event to a JSONL file.
# CHANGES MADE: Added explicit Event dataclass instantiation and validated file existence and event_id presence.

from dataclasses import asdict

from pipeline.emit import Event, emit_event


def test_emit_event_writes_jsonl(tmp_path):
    target = tmp_path / "events.jsonl"
    event = Event(
        event_id="evt-1",
        store_id="STORE_001",
        camera_id="CAM1",
        visitor_id="VIS_0001",
        event_type="ZONE_ENTER",
        timestamp="2026-06-01T00:00:00",
        zone_id="SKINCARE",
        dwell_ms=0,
        is_staff=False,
        confidence=0.95,
    )

    emit_event(event, target)

    content = target.read_text(encoding="utf-8").strip()
    assert content
    assert asdict(event)["event_id"] in content
