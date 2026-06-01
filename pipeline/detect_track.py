import json
import uuid
from datetime import datetime
import os
import sys
from threading import Lock, Thread

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

MODEL_PATH = "yolov8n.pt"
EVENTS_PATH = "api/events.jsonl"

CAMERA_VIDEO_MAP = {
    "CAM1": "data/videos/CAM 1.mp4",
    "CAM2": "data/videos/CAM 2.mp4",
    "CAM3": "data/videos/CAM 3.mp4",
}

CAMERA_ZONE_MAP = {
    "CAM1": "SKINCARE",
    "CAM2": "MAKEUP",
}

# Adjust for CAM3 entry/exit line if needed.
LINE_START = (750, 900)
LINE_END = (1300, 300)
MATCH_THRESHOLD = 0.92
STAFF_MIN_CAMERAS = 2
STAFF_MIN_ZONES = 2
STAFF_MIN_OBSERVATIONS = 12
STAFF_ACTIVITY_WINDOW_SEC = 90.0
CAM3_LINE_COOLDOWN_SEC = 1.0
# Black uniform detection thresholds
DARK_V_THRESHOLD = 50
DARK_RATIO_THRESHOLD = 0.7
# Billing-area dwell threshold (seconds) to consider staff
STAFF_BILLING_DWELL_SEC = 60

EVENT_WRITE_LOCK = Lock()


def cosine_similarity(vector_a, vector_b):
    denominator = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))

    if denominator == 0.0:
        return 0.0

    return float(np.dot(vector_a, vector_b) / denominator)


def build_signature(frame, xyxy):
    x1, y1, x2, y2 = map(int, xyxy)

    x1 = max(x1, 0)
    y1 = max(y1, 0)
    x2 = min(x2, frame.shape[1])
    y2 = min(y2, frame.shape[0])

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    resized = cv2.resize(crop, (32, 64))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    histogram = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256],
    )
    histogram = cv2.normalize(histogram, histogram).flatten().astype(np.float32)

    aspect_ratio = np.array(
        [float(crop.shape[1]) / max(float(crop.shape[0]), 1.0)],
        dtype=np.float32,
    )
    area_ratio = np.array(
        [float(crop.shape[0] * crop.shape[1]) / float(frame.shape[0] * frame.shape[1])],
        dtype=np.float32,
    )

    return np.concatenate([histogram, aspect_ratio, area_ratio])


def detect_black_uniform(frame, xyxy):
    """Return True if the upper/mid body region is predominantly dark (black uniform)."""
    try:
        x1, y1, x2, y2 = map(int, xyxy)
        x1 = max(x1, 0)
        y1 = max(y1, 0)
        x2 = min(x2, frame.shape[1])
        y2 = min(y2, frame.shape[0])

        if x2 <= x1 or y2 <= y1:
            return False

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False

        h, w = crop.shape[:2]
        # focus upper + middle body regions (top 60% of bbox)
        end_row = max(1, int(h * 0.6))
        focus = crop[0:end_row, :]

        hsv = cv2.cvtColor(focus, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        dark_pixels = np.sum(v < DARK_V_THRESHOLD)
        total = v.size
        if total == 0:
            return False
        ratio = float(dark_pixels) / float(total)
        return ratio >= DARK_RATIO_THRESHOLD
    except Exception:
        return False


class IdentityRegistry:

    def __init__(self):
        self._lock = Lock()
        self._track_to_visitor = {}
        self._gallery = {}

    def _create_visitor_id(self, camera_id, track_id):
        return visitor_id_from_track(camera_id, track_id)

    def _estimate_staff(self, profile):
        return (
            len(profile["cameras"]) >= STAFF_MIN_CAMERAS
            and len(profile["zones"]) >= STAFF_MIN_ZONES
            and profile["observations"] >= STAFF_MIN_OBSERVATIONS
            and (profile["last_seen"] - profile["first_seen"])
            <= STAFF_ACTIVITY_WINDOW_SEC
        )

    def assign(self, camera_id, track_id, zone_id, current_time, frame, xyxy):
        track_key = (camera_id, int(track_id))
        signature = build_signature(frame, xyxy)

        with self._lock:
            if track_key in self._track_to_visitor:
                visitor_id = self._track_to_visitor[track_key]
                profile = self._gallery[visitor_id]
                self._update_profile(
                    profile, camera_id, zone_id, current_time, signature
                )
                profile["is_staff"] = self._estimate_staff(profile)
                return visitor_id, profile["is_staff"], profile.get("match_score", 1.0)

            best_visitor_id = None
            best_score = 0.0

            if signature is not None:
                for visitor_id, profile in self._gallery.items():
                    stored_signature = profile.get("signature")

                    if stored_signature is None:
                        continue

                    score = cosine_similarity(signature, stored_signature)

                    if score > best_score:
                        best_score = score
                        best_visitor_id = visitor_id

            if best_visitor_id is not None and best_score >= MATCH_THRESHOLD:
                visitor_id = best_visitor_id
                profile = self._gallery[visitor_id]
                self._update_profile(
                    profile, camera_id, zone_id, current_time, signature
                )
                profile["match_score"] = best_score
            else:
                visitor_id = self._create_visitor_id(camera_id, track_id)
                profile = {
                    "signature": signature,
                    "cameras": {camera_id},
                    "zones": set(filter(None, [zone_id])),
                    "observations": 1,
                    "first_seen": current_time,
                    "last_seen": current_time,
                    "match_score": 1.0,
                    "is_staff": False,
                }
                self._gallery[visitor_id] = profile

            self._track_to_visitor[track_key] = visitor_id
            profile["is_staff"] = self._estimate_staff(profile)

            return visitor_id, profile["is_staff"], profile.get("match_score", 1.0)

    def _update_profile(self, profile, camera_id, zone_id, current_time, signature):
        profile["cameras"].add(camera_id)

        if zone_id is not None:
            profile["zones"].add(zone_id)

        profile["observations"] += 1
        profile["last_seen"] = current_time

        if signature is not None:
            if profile.get("signature") is None:
                profile["signature"] = signature
            else:
                profile["signature"] = 0.8 * profile["signature"] + 0.2 * signature


def utc_now_iso():
    return datetime.utcnow().isoformat()


def build_event(
    camera_id,
    visitor_id,
    event_type,
    zone_id=None,
    metadata=None,
    is_staff=False,
    confidence=0.90,
):
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": "STORE_001",
        "camera_id": camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": utc_now_iso(),
        "zone_id": zone_id,
        "dwell_ms": 0,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": metadata or {},
    }


def get_side(point):
    x, y = point

    x1, y1 = LINE_START
    x2, y2 = LINE_END

    value = ((x - x1) * (y2 - y1)) - ((y - y1) * (x2 - x1))

    # Sign orientation depends on line direction; this mapping matches
    # CAM3 physical direction for entry/exit.
    return "inside" if value > 0 else "outside"


def write_event(events_file, event):
    with EVENT_WRITE_LOCK:
        events_file.write(json.dumps(event) + "\n")
        events_file.flush()


def visitor_id_from_track(camera_id, track_id):
    # Keep visitor IDs deterministic per camera-tracker identity.
    return f"VIS_{camera_id}_{int(track_id):04d}"


def process_cam3(video_path, model, events_file, identity_registry):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Skipping CAM3. Could not open: {video_path}")
        return

    tracker = sv.ByteTrack(
        track_activation_threshold=0.25,
        lost_track_buffer=90,
        minimum_matching_threshold=0.8,
        frame_rate=30,
    )
    track_state = {}
    last_transition_at = {}
    track_to_visitor = {}
    window_name = "CAM3 Tracking"
    frame_number = 0

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        current_time = frame_number / fps

        results = model(frame, verbose=False)[0]

        detections = sv.Detections.from_ultralytics(results)
        detections = detections[detections.class_id == 0]
        detections = detections[detections.confidence > 0.4]
        if len(detections) > 0:
            detections = tracker.update_with_detections(detections)
            if detections is None:
                detections = sv.Detections.empty()
        else:
            detections = sv.Detections.empty()

        cv2.line(frame, LINE_START, LINE_END, (0, 0, 255), 3)

        xyxy_items = detections.xyxy if detections.xyxy is not None else []
        tracker_ids = detections.tracker_id if detections.tracker_id is not None else []
        confidences = detections.confidence if detections.confidence is not None else []

        for xyxy, track_id, detection_confidence in zip(
            xyxy_items,
            tracker_ids,
            confidences,
        ):
            if track_id is None:
                continue

            x1, y1, x2, y2 = map(int, xyxy)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            visitor_id, is_staff, match_score = identity_registry.assign(
                "CAM3",
                track_id,
                None,
                current_time,
                frame,
                xyxy,
            )
            track_to_visitor[track_id] = visitor_id

            current_side = get_side((cx, cy))

            # If identified as staff, initialize/refresh track state and skip events
            if is_staff:
                track_state[track_id] = current_side
                last_transition_at[track_id] = current_time
                cv2.putText(
                    frame,
                    f"{visitor_id} | STAFF",
                    (x1, max(y1 - 12, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 200, 255),
                    2,
                )
                # Do not emit entry/exit events for staff
                continue

            if track_id not in track_state:

                track_state[track_id] = current_side

                if current_side == "inside":
                    print(f"Visitor {visitor_id} already inside " f"at video start")

                continue

            previous_side = track_state[track_id]
            event_text = None
            last_event_time = last_transition_at.get(track_id, -999.0)
            can_emit = (current_time - last_event_time) >= CAM3_LINE_COOLDOWN_SEC

            if previous_side == "outside" and current_side == "inside" and can_emit:
                event = build_event(
                    "CAM3",
                    visitor_id,
                    "ENTRY",
                    is_staff=is_staff,
                    confidence=float(detection_confidence),
                    metadata={
                        "source": "line_crossing",
                        "match_score": round(match_score, 3),
                    },
                )
                write_event(events_file, event)
                print("CAM3 ENTRY:", visitor_id)
                event_text = "ENTRY"
                last_transition_at[track_id] = current_time
            elif previous_side == "inside" and current_side == "outside" and can_emit:
                event = build_event(
                    "CAM3",
                    visitor_id,
                    "EXIT",
                    is_staff=is_staff,
                    confidence=float(detection_confidence),
                    metadata={
                        "source": "line_crossing",
                        "match_score": round(match_score, 3),
                    },
                )
                write_event(events_file, event)
                print("CAM3 EXIT:", visitor_id)
                event_text = "EXIT"
                last_transition_at[track_id] = current_time

            track_state[track_id] = current_side

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)
            cv2.putText(
                frame,
                f"{visitor_id} {current_side}",
                (x1, max(y1 - 12, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )

            if event_text is not None:
                cv2.putText(
                    frame,
                    event_text,
                    (x1, min(y2 + 20, frame.shape[0] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyWindow(window_name)


def process_zone_camera(camera_id, video_path, model, events_file, identity_registry):

    import time

    zone_id = CAMERA_ZONE_MAP[camera_id]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30
    frame_number = 0
    if not cap.isOpened():
        print(f"Skipping {camera_id}. Could not open: {video_path}")
        return

    tracker = sv.ByteTrack(
        track_activation_threshold=0.25,
        lost_track_buffer=90,
        minimum_matching_threshold=0.8,
        frame_rate=30,
    )

    track_to_visitor = {}

    visitor_zone_state = {}
    last_seen = {}

    window_name = f"{camera_id} Tracking"

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1
        current_time = frame_number / fps

        results = model(frame, verbose=False)[0]

        detections = sv.Detections.from_ultralytics(results)

        detections = detections[detections.class_id == 0]
        detections = detections[detections.confidence > 0.4]

        if len(detections) > 0:
            detections = tracker.update_with_detections(detections)
            if detections is None:
                detections = sv.Detections.empty()
        else:
            detections = sv.Detections.empty()

        active_visitors = set()

        xyxy_items = detections.xyxy if detections.xyxy is not None else []
        tracker_ids = detections.tracker_id if detections.tracker_id is not None else []
        confidences = detections.confidence if detections.confidence is not None else []

        for xyxy, track_id, detection_confidence in zip(
            xyxy_items,
            tracker_ids,
            confidences,
        ):

            if track_id is None:
                continue

            x1, y1, x2, y2 = map(int, xyxy)

            visitor_id, is_staff, match_score = identity_registry.assign(
                camera_id,
                track_id,
                zone_id,
                current_time,
                frame,
                xyxy,
            )
            track_to_visitor[track_id] = visitor_id
            # Detect black uniform on first instance; if detected, mark as staff
            uniform_detected = detect_black_uniform(frame, xyxy)

            if uniform_detected:
                profile = identity_registry._gallery.get(visitor_id)
                if profile is not None:
                    # boost uniform score and mark staff immediately
                    profile["uniform_score"] = 1.0
                    profile["is_staff"] = True
                    # ensure downstream logic sees updated staff state
                    is_staff = True
            # Draw bounding box and label for all detections
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
            label = f"{visitor_id} | {zone_id}"

            # If identity is estimated as staff, annotate and skip adding as a visitor
            if is_staff:
                label = f"{visitor_id} | {zone_id} | STAFF"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 12, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 200, 255),
                    2,
                )
                # If this identity was previously tracked as a visitor, remove it now
                if visitor_id in visitor_zone_state:
                    try:
                        del visitor_zone_state[visitor_id]
                    except Exception:
                        pass

                # Do not add staff to visitor tracking/state or emit zone events
                continue

            # Non-staff visitors: track presence and emit events
            active_visitors.add(visitor_id)
            last_seen[visitor_id] = current_time

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 12, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 200, 0),
                2,
            )

            # FIRST TIME VISITOR ENTERS THIS ZONE
            if visitor_id not in visitor_zone_state:
                visitor_zone_state[visitor_id] = {"entered_at": current_time}

                event = build_event(
                    camera_id=camera_id,
                    visitor_id=visitor_id,
                    event_type="ZONE_ENTER",
                    zone_id=zone_id,
                    is_staff=False,
                    confidence=float(detection_confidence),
                    metadata={
                        "source": "camera_zone_map",
                        "match_score": round(match_score, 3),
                    },
                )

                write_event(events_file, event)

                print(f"{camera_id} ZONE_ENTER " f"({zone_id}): {visitor_id}")

        # HANDLE LOST VISITORS
        visitors_to_remove = []

        # iterate over a copy since we may modify visitor_zone_state
        for visitor_id, state in list(visitor_zone_state.items()):
            if visitor_id in active_visitors:
                continue

            if (current_time - last_seen.get(visitor_id, -999.0)) > 5:
                dwell_ms = int((current_time - state["entered_at"]) * 1000)

                profile = identity_registry._gallery.get(visitor_id, {})
                is_staff_flag = profile.get("is_staff", False)
                confidence_val = profile.get("match_score", 1.0)

                # If this visitor spent a long time in the billing area, mark as staff
                if (
                    zone_id == "BILLING"
                    and (dwell_ms / 1000) >= STAFF_BILLING_DWELL_SEC
                ):
                    profile["is_staff"] = True
                    is_staff_flag = True
                    # add metadata to event about detection method
                    if event.get("metadata") is None:
                        event["metadata"] = {}
                    event_meta = event.get("metadata", {})
                    event_meta["staff_detected_by"] = "billing_dwell"
                    event["metadata"] = event_meta

                event = build_event(
                    camera_id=camera_id,
                    visitor_id=visitor_id,
                    event_type="ZONE_EXIT",
                    zone_id=zone_id,
                    is_staff=is_staff_flag,
                    confidence=float(confidence_val),
                )

                event["dwell_ms"] = dwell_ms

                write_event(events_file, event)

                print(
                    f"{camera_id} ZONE_EXIT "
                    f"({zone_id}): {visitor_id} "
                    f"dwell={dwell_ms}"
                )

                visitors_to_remove.append(visitor_id)

            # if profile later becomes staff, mark it in the state
            if identity_registry._gallery.get(visitor_id, {}).get("is_staff", False):
                visitor_zone_state[visitor_id]["is_staff"] = True

        for visitor_id in visitors_to_remove:
            del visitor_zone_state[visitor_id]

        cv2.putText(
            frame,
            f"{camera_id} -> {zone_id}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyWindow(window_name)


def main():
    model = YOLO(MODEL_PATH)
    identity_registry = IdentityRegistry()

    events_file = open(EVENTS_PATH, "a", encoding="utf-8")

    cam3_thread = Thread(
        target=process_cam3,
        args=(CAMERA_VIDEO_MAP["CAM3"], model, events_file, identity_registry),
    )

    cam1_thread = Thread(
        target=process_zone_camera,
        args=("CAM1", CAMERA_VIDEO_MAP["CAM1"], model, events_file, identity_registry),
    )

    cam2_thread = Thread(
        target=process_zone_camera,
        args=("CAM2", CAMERA_VIDEO_MAP["CAM2"], model, events_file, identity_registry),
    )

    cam3_thread.start()
    cam1_thread.start()
    cam2_thread.start()

    cam3_thread.join()
    cam1_thread.join()
    cam2_thread.join()

    events_file.close()

    print(
        "Finished. Appended CAM3 ENTRY/EXIT + " "CAM1/CAM2 zone events to events.jsonl"
    )


if __name__ == "__main__":
    main()
