# pipeline/detect_cam3.py

import cv2
from ultralytics import YOLO

VIDEO_PATH = "data/videos/CAM 3.mp4"  # change to your filename
OUTPUT_PATH = "output_cam3.mp4"

# Load model
model = YOLO("yolov8n.pt")

# Open video
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise Exception(f"Could not open {VIDEO_PATH}")

# Video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Save output
writer = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # Run detection
    results = model(frame, verbose=False)

    detections = results[0]

    for box in detections.boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        # COCO class 0 = person
        if cls != 0:
            continue

        if conf < 0.3:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Person {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    writer.write(frame)

    if frame_count % 100 == 0:
        print(f"Processed {frame_count} frames")

cap.release()
writer.release()

print(f"Done. Saved to {OUTPUT_PATH}")