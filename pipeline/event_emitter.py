class ZoneClassifier:

    def __init__(self):
        self.cam_zone_map = {
            "CAM1": "SKINCARE",
            "CAM2": "MAKEUP",
        }

    def get_zone(self, camera_id):
        return self.cam_zone_map.get(camera_id, None)