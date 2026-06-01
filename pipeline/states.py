class StoreState:

    def __init__(self):
        # track → last known zone
        self.visitor_zone = {}

        # track → last camera seen
        self.visitor_camera = {}

        # avoid duplicate zone spam
        self.zone_cooldown = {}