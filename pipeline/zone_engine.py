import time
from datetime import datetime

class ZoneEngine:

    def __init__(self, zone_classifier, emitter):
        self.zone_classifier = zone_classifier
        self.emitter = emitter
        self.state = {}

    def process(self, track_id, camera_id):

        zone = self.zone_classifier.get_zone(camera_id)

        # if not a zone camera (like CAM3), ignore
        if zone is None:
            return

        prev_zone = self.state.get(track_id)

        # first time seeing this person in zone system
        if prev_zone is None:
            self.state[track_id] = zone
            return

        # same zone → do nothing
        if prev_zone == zone:
            return

        # zone changed → emit event
        event = {
            "store_id": "STORE_001",
            "camera_id": camera_id,
            "visitor_id": f"VIS_{track_id}",
            "event_type": "ZONE_ENTER",
            "timestamp": datetime.utcnow().isoformat(),
            "zone_id": zone,
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.9,
            "metadata": {
                "from_zone": prev_zone
            }
        }

        self.emitter.emit(event)

        self.state[track_id] = zone