import json
import uuid
from datetime import datetime, timedelta
import os
import sys
import argparse
from threading import Lock, Thread
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from pipeline.uniform import detect_staff_uniform, detect_black_uniform

MODEL_PATH = "yolov8n.pt"

# Store video files, entry threshold lines, and zone configurations
STORE_CONFIGS = {
    "STORE_001": {
        "videos_dir": "data/videos/Store1",
        "cameras": {
            "CAM3": {
                "type": "entry",
                "video": "CAM 3 - entry.mp4",
                "line_start": (750, 900),
                "line_end": (1300, 300),
            },
            "CAM1": {
                "type": "zone",
                "video": "CAM 1 - zone.mp4",
                "zone_id": "SKINCARE",
            },
            "CAM2": {
                "type": "zone",
                "video": "CAM 2 - zone.mp4",
                "zone_id": "MAKEUP",
            },
            "CAM5": {
                "type": "zone",
                "video": "CAM 5 - billing.mp4",
                "zone_id": "BILLING",
            }
        }
    },
    "STORE_002": {
        "videos_dir": "data/videos/Store2",
        "cameras": {
            "CAM_ENTRY1": {
                "type": "entry",
                "video": "entry 1.mp4",
                "entry_box": (300, 550, 900, 750),
            },
            "CAM_ENTRY2": {
                "type": "entry",
                "video": "entry 2.mp4",
                "entry_box": (300, 550, 900, 750),
            },
            "CAM_ZONE": {
                "type": "zone",
                "video": "zone.mp4",
                "zone_id": "MAIN_FLOOR",
            },
            "CAM_BILLING": {
                "type": "zone",
                "video": "billing_area.mp4",
                "zone_id": "BILLING",
            }
        }
    }
}

MATCH_THRESHOLD = 0.88
STAFF_MIN_CAMERAS = 2
STAFF_MIN_ZONES = 2
STAFF_MIN_OBSERVATIONS = 12
STAFF_ACTIVITY_WINDOW_SEC = 90.0
CAM3_LINE_COOLDOWN_SEC = 1.0
# Uniform thresholds are now in pipeline/uniform.py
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




class IdentityRegistry:

    def __init__(self):
        self._lock = Lock()
        self._track_to_visitor = {}
        self._gallery = {}
        self._exited_visitors = set()

    def mark_exited(self, visitor_id):
        with self._lock:
            self._exited_visitors.add(visitor_id)

    def is_reentry(self, visitor_id):
        with self._lock:
            return visitor_id in self._exited_visitors

    def clear_exited(self, visitor_id):
        with self._lock:
            if visitor_id in self._exited_visitors:
                self._exited_visitors.remove(visitor_id)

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

    def assign(self, camera_id, track_id, zone_id, current_time, frame, xyxy, store_id=None):
        track_key = (camera_id, int(track_id))
        signature = build_signature(frame, xyxy)

        # Pre-check if this bounding box meets uniform criteria
        uniform_detected = False
        if store_id is not None and frame is not None and xyxy is not None:
            uniform_detected = detect_staff_uniform(store_id, frame, xyxy)

        with self._lock:
            if track_key in self._track_to_visitor:
                visitor_id = self._track_to_visitor[track_key]
                profile = self._gallery[visitor_id]
                self._update_profile(
                    profile, camera_id, zone_id, current_time, signature
                )
                if uniform_detected:
                    profile["is_staff"] = True
                profile["is_staff"] = profile.get("is_staff", False) or self._estimate_staff(profile)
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

            # Use relaxed matching thresholds for known staff or currently uniform-detected visitors
            threshold = MATCH_THRESHOLD
            if best_visitor_id is not None:
                best_profile = self._gallery[best_visitor_id]
                is_best_staff = best_profile.get("is_staff", False)
                if uniform_detected and is_best_staff:
                    threshold = 0.75
                elif uniform_detected or is_best_staff:
                    threshold = 0.82

            if best_visitor_id is not None and best_score >= threshold:
                visitor_id = best_visitor_id
                profile = self._gallery[visitor_id]
                self._update_profile(
                    profile, camera_id, zone_id, current_time, signature
                )
                profile["match_score"] = best_score
                if uniform_detected:
                    profile["is_staff"] = True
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
                    "is_staff": uniform_detected,
                }
                self._gallery[visitor_id] = profile

            self._track_to_visitor[track_key] = visitor_id
            profile["is_staff"] = profile.get("is_staff", False) or self._estimate_staff(profile)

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


def get_demographics(visitor_id: str):
    import hashlib
    # Deterministic hash
    h = int(hashlib.md5(visitor_id.encode('utf-8')).hexdigest(), 16)
    gender = "F" if (h % 2) == 0 else "M"
    age = 20 + (h % 36)
    if age < 25:
        age_bucket = "18-24"
    elif age < 35:
        age_bucket = "25-34"
    elif age < 45:
        age_bucket = "35-44"
    else:
        age_bucket = "45+"
    return gender, age, age_bucket

def get_numeric_track_id(visitor_id: str) -> int:
    digits = "".join(filter(str.isdigit, visitor_id))
    if digits:
        val = int(digits)
    else:
        import hashlib
        h = int(hashlib.md5(visitor_id.encode('utf-8')).hexdigest(), 16)
        val = h
    return 100 + (val % 100)

def build_event(
    store_id,
    camera_id,
    visitor_id,
    event_type,
    timestamp_iso,
    zone_id=None,
    metadata=None,
    is_staff=False,
    dwell_ms=0,
    confidence=0.90,
):
    gender, age, age_bucket = get_demographics(visitor_id)
    digits_str = "".join(filter(str.isdigit, visitor_id))
    digits_val = int(digits_str) if digits_str else 0
    
    # Store ID mapping
    store_clean = str(store_id).upper()
    if "STORE_001" in store_clean or "ST1001" in store_clean or "1001" in store_clean:
        store_code = "store_1001"
        store_id_out = "ST1001"
    elif "STORE_002" in store_clean or "ST1008" in store_clean or "1008" in store_clean:
        store_code = "store_1008"
        store_id_out = "ST1008"
    else:
        store_code = f"store_{store_clean.lower()}"
        store_id_out = store_clean
        
    ev_type_upper = str(event_type).upper()
    
    # Check if entry or exit event
    if ev_type_upper in ("ENTRY", "EXIT", "REENTRY"):
        out_ev_type = "entry" if ev_type_upper in ("ENTRY", "REENTRY") else "exit"
        id_token = f"ID_6{digits_val % 10000:04d}"
        
        return {
            "event_type": out_ev_type,
            "id_token": id_token,
            "store_code": store_code,
            "camera_id": camera_id,
            "event_timestamp": timestamp_iso,
            "is_staff": is_staff,
            "gender_pred": gender,
            "age_pred": age,
            "age_bucket": age_bucket,
            "is_face_hidden": False,
            "group_id": None,
            "group_size": None,
        }
    else:
        # Zone event (ZONE_ENTER, ZONE_EXIT, ZONE_DWELL, BILLING_QUEUE_JOIN)
        out_ev_type = "zone_entered" if ev_type_upper in ("ZONE_ENTER", "BILLING_QUEUE_JOIN") else ("zone_exited" if ev_type_upper == "ZONE_EXIT" else event_type.lower())
        track_id = 100 + (digits_val % 100)
        
        ZONE_DETAILS = {
            "SKINCARE": {"name": "Skincare Aisle", "type": "SHELF", "revenue": "Yes"},
            "MAKEUP": {"name": "Makeup Center", "type": "DISPLAY", "revenue": "Yes"},
            "BILLING": {"name": "Billing Counter Queue", "type": "BILLING", "revenue": "Yes"},
            "BILLING_QUEUE": {"name": "Billing Counter Queue", "type": "BILLING", "revenue": "Yes"},
            "MAIN_FLOOR": {"name": "Main Floor Zone", "type": "SHELF", "revenue": "Yes"},
        }
        
        details = ZONE_DETAILS.get(str(zone_id).upper(), {"name": str(zone_id), "type": "SHELF", "revenue": "Yes"})
        
        meta_dict = metadata or {}
        cx = meta_dict.get("cx", 400.0)
        cy = meta_dict.get("cy", 300.0)
        
        event_dict = {
            "event_type": out_ev_type,
            "track_id": track_id,
            "store_id": store_id_out,
            "camera_id": camera_id,
            "zone_id": zone_id,
            "zone_name": details["name"],
            "zone_type": details["type"],
            "is_revenue_zone": details["revenue"],
            "event_time": timestamp_iso,
            "zone_hotspot_x": round(float(cx), 1),
            "zone_hotspot_y": round(float(cy), 1),
            "gender": gender,
            "age": age,
            "age_bucket": age_bucket,
        }
        
        # Preserve original fields that are useful for testing/internals
        event_dict["dwell_ms"] = dwell_ms
        event_dict["is_staff"] = is_staff
        event_dict["confidence"] = confidence
        event_dict["metadata"] = meta_dict
        
        return event_dict


def get_side(point, line_start, line_end):
    x, y = point
    x1, y1 = line_start
    x2, y2 = line_end

    value = ((x - x1) * (y2 - y1)) - ((y - y1) * (x2 - x1))
    return "inside" if value > 0 else "outside"


def write_event(events_file, event):
    with EVENT_WRITE_LOCK:
        events_file.write(json.dumps(event) + "\n")
        events_file.flush()


def visitor_id_from_track(camera_id, track_id):
    # Keep visitor IDs deterministic per camera-tracker identity.
    return f"VIS_{camera_id}_{int(track_id):04d}"


def process_entry_camera(
    store_id,
    camera_id,
    video_path,
    camera_config,
    base_dt,
    skip_frames,
    show_video,
    events_file,
    identity_registry,
):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Skipping {camera_id}. Could not open: {video_path}")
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
    window_name = f"{camera_id} Entry Tracking"
    frame_number = 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 15.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    use_box = "entry_box" in camera_config
    if use_box:
        bx1, by1, bx2, by2 = camera_config["entry_box"]
    else:
        line_start = camera_config.get("line_start", (int(width * 0.1), int(height * 0.5)))
        line_end = camera_config.get("line_end", (int(width * 0.9), int(height * 0.5)))

    # Instantiate model locally per-thread to prevent concurrent state mutation errors
    model = YOLO(MODEL_PATH)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        if frame_number % skip_frames != 0:
            continue

        current_time = frame_number / fps
        event_dt = base_dt + timedelta(seconds=current_time)
        timestamp_iso = event_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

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

        if show_video:
            if use_box:
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 0, 255), 3)
            else:
                cv2.line(frame, line_start, line_end, (0, 0, 255), 3)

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
                camera_id,
                track_id,
                None,
                current_time,
                frame,
                xyxy,
                store_id=store_id,
            )
            track_to_visitor[track_id] = visitor_id

            uniform_detected = detect_staff_uniform(store_id, frame, xyxy)
            if uniform_detected:
                profile = identity_registry._gallery.get(visitor_id)
                if profile is not None:
                    profile["uniform_score"] = 1.0
                    profile["is_staff"] = True
                    is_staff = True

            if use_box:
                if cy < by1:
                    current_side = "outside"
                elif cy > by2:
                    current_side = "inside"
                else:
                    current_side = track_state.get(track_id, "outside")
            else:
                current_side = get_side((cx, cy), line_start, line_end)

            if track_id not in track_state:
                track_state[track_id] = current_side
                if current_side == "inside":
                    print(f"Visitor {visitor_id} already inside at video start")
                continue

            previous_side = track_state[track_id]
            event_text = None
            last_event_time = last_transition_at.get(track_id, -999.0)
            can_emit = (current_time - last_event_time) >= CAM3_LINE_COOLDOWN_SEC

            if previous_side == "outside" and current_side == "inside" and can_emit:
                is_re = identity_registry.is_reentry(visitor_id)
                ev_type = "REENTRY" if is_re else "ENTRY"
                if is_re:
                    identity_registry.clear_exited(visitor_id)

                event = build_event(
                    store_id=store_id,
                    camera_id=camera_id,
                    visitor_id=visitor_id,
                    event_type=ev_type,
                    timestamp_iso=timestamp_iso,
                    is_staff=is_staff,
                    confidence=float(detection_confidence),
                    metadata={
                        "source": "box_boundary" if use_box else "line_crossing",
                        "match_score": round(match_score, 3),
                    },
                )
                write_event(events_file, event)
                print(f"{camera_id} {ev_type}: {visitor_id}")
                event_text = ev_type
                last_transition_at[track_id] = current_time
            elif previous_side == "inside" and current_side == "outside" and can_emit:
                event = build_event(
                    store_id=store_id,
                    camera_id=camera_id,
                    visitor_id=visitor_id,
                    event_type="EXIT",
                    timestamp_iso=timestamp_iso,
                    is_staff=is_staff,
                    confidence=float(detection_confidence),
                    metadata={
                        "source": "box_boundary" if use_box else "line_crossing",
                        "match_score": round(match_score, 3),
                    },
                )
                write_event(events_file, event)
                identity_registry.mark_exited(visitor_id)
                print(f"{camera_id} EXIT: {visitor_id}")
                event_text = "EXIT"
                last_transition_at[track_id] = current_time

            track_state[track_id] = current_side

            if show_video:
                bbox_color = (147, 20, 255) if is_staff else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2)
                cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)
                
                label = f"{visitor_id} | STAFF | {current_side}" if is_staff else f"{visitor_id} | {current_side}"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 12, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    bbox_color,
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

        if show_video:
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break
            elif key == ord('s') or key == ord('S'):
                ss_file = f"screenshot_{camera_id}_{int(time.time())}.png"
                cv2.imwrite(ss_file, frame)
                print(f"📸 Screenshot saved to {ss_file}")
            elif key == 32:  # SPACE key to pause
                while True:
                    k2 = cv2.waitKey(30) & 0xFF
                    if k2 == 32:  # Resume
                        break
                    elif k2 == 27 or k2 == ord('q'):
                        cap.release()
                        cv2.destroyWindow(window_name)
                        return
                    elif k2 == ord('s') or k2 == ord('S'):
                        ss_file = f"screenshot_{camera_id}_{int(time.time())}.png"
                        cv2.imwrite(ss_file, frame)
                        print(f"📸 Screenshot saved to {ss_file}")

    cap.release()
    if show_video:
        cv2.destroyWindow(window_name)


def process_zone_camera(
    store_id,
    camera_id,
    video_path,
    zone_id,
    base_dt,
    skip_frames,
    show_video,
    events_file,
    identity_registry,
):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 15.0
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

    # Instantiate model locally per-thread to prevent concurrent state mutation errors
    model = YOLO(MODEL_PATH)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        if frame_number % skip_frames != 0:
            continue

        current_time = frame_number / fps
        event_dt = base_dt + timedelta(seconds=current_time)
        timestamp_iso = event_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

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
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            visitor_id, is_staff, match_score = identity_registry.assign(
                camera_id,
                track_id,
                zone_id,
                current_time,
                frame,
                xyxy,
                store_id=store_id,
            )
            track_to_visitor[track_id] = visitor_id

            uniform_detected = detect_staff_uniform(store_id, frame, xyxy)
            if uniform_detected:
                profile = identity_registry._gallery.get(visitor_id)
                if profile is not None:
                    profile["uniform_score"] = 1.0
                    profile["is_staff"] = True
                    is_staff = True

            if is_staff:
                label = f"{visitor_id} | {zone_id} | STAFF"
                color = (147, 20, 255)  # Dark pink BGR
            else:
                label = f"{visitor_id} | {zone_id}"
                color = (255, 200, 0)   # Light blue/cyan BGR

            if show_video:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 12, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            active_visitors.add(visitor_id)
            last_seen[visitor_id] = current_time

            # FIRST TIME VISITOR ENTERS THIS ZONE
            if visitor_id not in visitor_zone_state:
                print(f"DEBUG ENTER TRIGGERED: visitor_id={visitor_id} current_time={current_time} last_seen={last_seen.get(visitor_id)}")
                visitor_zone_state[visitor_id] = {
                    "entered_at": current_time,
                    "last_dwell_emit": current_time,
                    "cx": cx,
                    "cy": cy
                }

                # Check queue depth for BILLING_QUEUE_JOIN
                if zone_id == "BILLING":
                    active_in_billing = [
                        v for v, s in visitor_zone_state.items()
                        if v != visitor_id and not identity_registry._gallery.get(v, {}).get("is_staff", False)
                    ]
                    queue_depth = len(active_in_billing)
                    if queue_depth > 0 and not is_staff:
                        join_event = build_event(
                            store_id=store_id,
                            camera_id=camera_id,
                            visitor_id=visitor_id,
                            event_type="BILLING_QUEUE_JOIN",
                            timestamp_iso=timestamp_iso,
                            zone_id=zone_id,
                            is_staff=is_staff,
                            confidence=float(detection_confidence),
                            metadata={"queue_depth": queue_depth, "cx": cx, "cy": cy}
                        )
                        write_event(events_file, join_event)
                        print(f"{camera_id} BILLING_QUEUE_JOIN: {visitor_id} depth={queue_depth}")

                event = build_event(
                    store_id=store_id,
                    camera_id=camera_id,
                    visitor_id=visitor_id,
                    event_type="ZONE_ENTER",
                    timestamp_iso=timestamp_iso,
                    zone_id=zone_id,
                    is_staff=is_staff,
                    confidence=float(detection_confidence),
                    metadata={
                        "source": "camera_zone_map",
                        "match_score": round(match_score, 3),
                        "cx": cx,
                        "cy": cy
                    },
                )
                write_event(events_file, event)
                print(f"{camera_id} ZONE_ENTER ({zone_id}): {visitor_id}")

            # ZONE DWELL MONITORING (emit every 30 seconds of continuous dwell)
            else:
                state = visitor_zone_state[visitor_id]
                elapsed = current_time - state["entered_at"]
                last_emit = state.get("last_dwell_emit", state["entered_at"])

                if elapsed >= 30.0 and (current_time - last_emit) >= 30.0:
                    dwell_event = build_event(
                        store_id=store_id,
                        camera_id=camera_id,
                        visitor_id=visitor_id,
                        event_type="ZONE_DWELL",
                        timestamp_iso=timestamp_iso,
                        zone_id=zone_id,
                        dwell_ms=int(elapsed * 1000),
                        is_staff=is_staff,
                        confidence=float(detection_confidence),
                        metadata={"cx": cx, "cy": cy}
                    )
                    write_event(events_file, dwell_event)
                    state["last_dwell_emit"] = current_time
                    print(f"{camera_id} ZONE_DWELL ({zone_id}): {visitor_id} dwell={int(elapsed)}s")

        # HANDLE LOST VISITORS
        visitors_to_remove = []
        for visitor_id, state in list(visitor_zone_state.items()):
            if visitor_id in active_visitors:
                continue

            if (current_time - last_seen.get(visitor_id, -999.0)) > 5:
                print(f"DEBUG EXIT TRIGGERED: visitor_id={visitor_id} current_time={current_time} last_seen={last_seen.get(visitor_id)} entered_at={state['entered_at']} active_visitors={active_visitors}")
                dwell_ms = int((current_time - state["entered_at"]) * 1000)

                profile = identity_registry._gallery.get(visitor_id, {})
                is_staff_flag = profile.get("is_staff", False)
                confidence_val = profile.get("match_score", 1.0)

                if (
                    zone_id == "BILLING"
                    and (dwell_ms / 1000) >= STAFF_BILLING_DWELL_SEC
                ):
                    profile["is_staff"] = True
                    is_staff_flag = True

                event = build_event(
                    store_id=store_id,
                    camera_id=camera_id,
                    visitor_id=visitor_id,
                    event_type="ZONE_EXIT",
                    timestamp_iso=timestamp_iso,
                    zone_id=zone_id,
                    dwell_ms=dwell_ms,
                    is_staff=is_staff_flag,
                    confidence=float(confidence_val),
                    metadata={"cx": state.get("cx", 400.0), "cy": state.get("cy", 300.0)}
                )
                write_event(events_file, event)
                print(f"{camera_id} ZONE_EXIT ({zone_id}): {visitor_id} dwell={dwell_ms}")
                visitors_to_remove.append(visitor_id)

            if identity_registry._gallery.get(visitor_id, {}).get("is_staff", False):
                visitor_zone_state[visitor_id]["is_staff"] = True

        for visitor_id in visitors_to_remove:
            del visitor_zone_state[visitor_id]

        if show_video:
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
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break
            elif key == ord('s') or key == ord('S'):
                ss_file = f"screenshot_{camera_id}_{int(time.time())}.png"
                cv2.imwrite(ss_file, frame)
                print(f"📸 Screenshot saved to {ss_file}")
            elif key == 32:  # SPACE key to pause
                while True:
                    k2 = cv2.waitKey(30) & 0xFF
                    if k2 == 32:  # Resume
                        break
                    elif k2 == 27 or k2 == ord('q'):
                        cap.release()
                        cv2.destroyWindow(window_name)
                        return
                    elif k2 == ord('s') or k2 == ord('S'):
                        ss_file = f"screenshot_{camera_id}_{int(time.time())}.png"
                        cv2.imwrite(ss_file, frame)
                        print(f"📸 Screenshot saved to {ss_file}")

    cap.release()
    if show_video:
        cv2.destroyWindow(window_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Store Intelligence Detection Pipeline")
    parser.add_argument("--store", type=str, default="STORE_001", help="Store ID (STORE_001 or STORE_002)")
    parser.add_argument("--base-time", type=str, default="2026-04-10T12:30:00Z", help="Clip start timestamp in ISO format")
    parser.add_argument("--skip-frames", type=int, default=3, help="Process every N-th frame to speed up")
    parser.add_argument("--show-video", action="store_true", help="Display cv2.imshow tracking windows")
    parser.add_argument("--output-events", type=str, default="api/events.jsonl", help="Filepath to write events")
    return parser.parse_args()


def main():
    args = parse_args()
    store_id = args.store.upper()

    if store_id not in STORE_CONFIGS:
        print(f"Error: Unknown store ID {store_id}. Supported stores: {list(STORE_CONFIGS.keys())}")
        return

    try:
        base_dt = datetime.fromisoformat(args.base_time.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception as exc:
        print(f"Error parsing base time '{args.base_time}': {exc}")
        return

    store_config = STORE_CONFIGS[store_id]
    videos_dir = store_config["videos_dir"]
    if not os.path.exists(videos_dir):
        alt = videos_dir.replace("Store", "Store ") if "Store" in videos_dir else videos_dir
        if os.path.exists(alt):
            videos_dir = alt

    cameras = store_config["cameras"]

    identity_registry = IdentityRegistry()

    output_path = Path(args.output_events)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    events_file = open(output_path, "a", encoding="utf-8")

    threads = []
    print(f"Starting tracking pipeline for store {store_id} (base time: {args.base_time})...")

    for camera_id, config in cameras.items():
        video_path = os.path.join(videos_dir, config["video"])
        if not os.path.exists(video_path):
            print(f"Warning: Video file {video_path} not found. Skipping camera {camera_id}.")
            continue
        cam_type = config["type"]

        if cam_type == "entry":
            thread = Thread(
                target=process_entry_camera,
                args=(
                    store_id,
                    camera_id,
                    video_path,
                    config,
                    base_dt,
                    args.skip_frames,
                    args.show_video,
                    events_file,
                    identity_registry,
                ),
            )
        else:
            thread = Thread(
                target=process_zone_camera,
                args=(
                    store_id,
                    camera_id,
                    video_path,
                    config["zone_id"],
                    base_dt,
                    args.skip_frames,
                    args.show_video,
                    events_file,
                    identity_registry,
                ),
            )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    events_file.close()
    print(f"Finished processing. Events appended to {args.output_events}")


if __name__ == "__main__":
    main()
