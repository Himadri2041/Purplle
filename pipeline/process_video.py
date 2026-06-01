import cv2
import supervision as sv
from ultralytics import YOLO
from datetime import datetime

from event_emitter import EventEmitter
from zones import ZONES, point_in_rect
from reid_manager import ReIDManager

VIDEO_PATH = "data/videos/CAM 1.mp4"

model = YOLO("yolov8n.pt")
tracker = sv.ByteTrack()

emitter = EventEmitter(
    "data/events/events.jsonl"
)

reid_manager = ReIDManager()

cap = cv2.VideoCapture(VIDEO_PATH)

active_tracks = {}

while True:

    ret, frame = cap.read()

    if not ret:
        break

    result = model(frame, verbose=False)[0]

    detections = sv.Detections.from_ultralytics(result)

    detections = detections[
        detections.class_id == 0
    ]

    detections = detections[
        detections.confidence > 0.5
    ]

    detections = tracker.update_with_detections(
        detections
    )

    current_track_ids = set()

    for xyxy, track_id in zip(
        detections.xyxy,
        detections.tracker_id
    ):

        if track_id is None:
            continue

        current_track_ids.add(track_id)

        x1, y1, x2, y2 = map(int, xyxy)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # -------------------
        # ReID assignment
        # -------------------

        if track_id not in active_tracks:

            crop = frame[y1:y2, x1:x2]

            if crop.size > 0:

                embedding = reid_manager.get_embedding(
                    crop
                )

                visitor_id = (
                    reid_manager.assign_visitor_id(
                        embedding
                    )
                )

            else:

                visitor_id = (
                    reid_manager.create_new_visitor_id()
                )

            active_tracks[track_id] = {
                "visitor_id": visitor_id,
                "zone": None,
                "zone_entry_time": None
            }

        visitor_id = active_tracks[
            track_id
        ]["visitor_id"]

        # -------------------
        # Zone detection
        # -------------------

        current_zone = None

        for zone_name, rect in ZONES.items():

            if point_in_rect(
                cx,
                cy,
                rect
            ):
                current_zone = zone_name
                break

        previous_zone = active_tracks[
            track_id
        ]["zone"]

        # -------------------
        # Zone Enter
        # -------------------

        if (
            current_zone is not None
            and current_zone != previous_zone
        ):

            emitter.emit({

                "store_id": "STORE_01",
                "camera_id": "CAM1",

                "visitor_id": visitor_id,

                "event_type": "ZONE_ENTER",

                "timestamp":
                    datetime.utcnow().isoformat(),

                "zone_id": current_zone,

                "dwell_ms": 0,

                "is_staff": False,

                "confidence": 0.9
            })

            active_tracks[track_id][
                "zone_entry_time"
            ] = datetime.utcnow()

        # -------------------
        # Zone Exit
        # -------------------

        if (
            previous_zone is not None
            and current_zone != previous_zone
        ):

            entry_time = active_tracks[
                track_id
            ]["zone_entry_time"]

            dwell_ms = 0

            if entry_time is not None:

                dwell_ms = int(
                    (
                        datetime.utcnow()
                        - entry_time
                    ).total_seconds()
                    * 1000
                )

            emitter.emit({

                "store_id": "STORE_01",

                "camera_id": "CAM1",

                "visitor_id": visitor_id,

                "event_type": "ZONE_EXIT",

                "timestamp":
                    datetime.utcnow().isoformat(),

                "zone_id": previous_zone,

                "dwell_ms": dwell_ms,

                "is_staff": False,

                "confidence": 0.9
            })

        active_tracks[track_id][
            "zone"
        ] = current_zone

        # -------------------
        # Draw
        # -------------------

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{visitor_id}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Retail Analytics",
        frame
    )

    if cv2.waitKey(1) == 27:
        break

cap.release()

cv2.destroyAllWindows()