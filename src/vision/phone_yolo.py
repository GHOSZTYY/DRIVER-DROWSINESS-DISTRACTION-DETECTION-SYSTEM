import os
from ultralytics import YOLO

# COCO class id 67 = "cell phone" — the only class we care about here.
_PHONE_CLASS_ID = 67

_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'yolov8n.pt'))
os.makedirs(os.path.dirname(_MODEL_PATH), exist_ok=True)

# Auto-downloads to _MODEL_PATH on first run if not already there (same pattern as face_mesh.py's model).
_model = YOLO(_MODEL_PATH)


def get_detections(frame, confidence_threshold=0.5):
    """
    Run YOLO object detection on a frame, restricted to the "cell phone" class.

    Input:  frame — webcam image (NumPy array, BGR)
    Output: list of { "label": str, "confidence": float, "box": (x1, y1, x2, y2) }
            — box in pixels; used by src/brain/phone_filter.py to tell a
            held phone from a mounted or passenger's phone
    """
    results = _model.predict(
        frame,
        conf=confidence_threshold,
        classes=[_PHONE_CLASS_ID],
        verbose=False,
    )

    detections = []
    for result in results:
        for box in result.boxes:
            detections.append({
                "label": _model.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "box": tuple(float(v) for v in box.xyxy[0]),
            })
    return detections


# Test: run this file directly to see phone detection live, with the same
# mounted-phone / passenger filter and seconds-based timer the app uses
if __name__ == "__main__":
    import sys
    import time
    import cv2
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.vision.webcam import get_frame, cap
    from src.vision.face_mesh import get_landmarks
    from src.brain.phone_filter import PhoneFilter
    from src.brain.fusion import PHONE_WARNING_SEC, PHONE_DANGER_SEC

    phone_filter = PhoneFilter()
    phone_since = phone_last_seen = None
    GRACE_SEC = 1.0   # same as PHONE_GRACE_SEC in app.py

    print("Phone detector running... Press Q to quit.")
    while True:
        frame = get_frame()
        if frame is None:
            continue

        detections = get_detections(frame)
        now = time.time()
        driver_phone = phone_filter.update(detections, get_landmarks(frame), frame.shape[1], now)
        if driver_phone:
            phone_last_seen = now
            phone_since = phone_since or now
        elif phone_since and now - phone_last_seen > GRACE_SEC:
            phone_since = None
            phone_filter.lost()
        phone_sec = phone_last_seen - phone_since if phone_since else 0.0

        if phone_filter.mounted_at and detections and not driver_phone:
            label, color = "mounted phone (ignored)", (200, 200, 200)
        elif phone_sec >= PHONE_DANGER_SEC:
            label, color = f"PHONE IN USE {phone_sec:.1f}s -> DANGER", (0, 0, 255)
        elif phone_sec >= PHONE_WARNING_SEC:
            label, color = f"PHONE {phone_sec:.1f}s -> WARNING", (0, 165, 255)
        elif detections and not driver_phone:
            label, color = "phone out of the driver's reach (ignored)", (200, 200, 200)
        else:
            label, color = "No phone", (0, 255, 0)
        best = max((d["confidence"] for d in detections), default=0.0)
        cv2.putText(frame, f"{label}  conf:{best:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        cv2.imshow("Phone Detection Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
