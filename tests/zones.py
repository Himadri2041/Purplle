# pipeline/zones.py

class ZoneManager:
    """
    Simple camera-to-business-zone mapper.
    No polygons. No fragile CV logic.
    """

    def __init__(self):
        # map camera → macro zone
        self.camera_zone_map = {
            "CAM 1": "SKINCARE",
            "CAM 2": "MAKEUP",
        }

    def get_zone(self, camera_id: str):
        return self.camera_zone_map.get(camera_id, None)