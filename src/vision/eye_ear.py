import numpy as np
from scipy.spatial.distance import euclidean

# Landmark indexes for each eye (from MediaPipe face mesh)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# Eyes count as closing below this share of the driver's calibrated EAR
# (the same rule app.py uses)
CLOSED_RATIO = 0.8


def compute_ear(landmarks, eye_indexes):
    """
    Compute Eye Aspect Ratio for ONE eye.

    Input:  landmarks   — dict from get_landmarks()
            eye_indexes — list of 6 landmark IDs for that eye
    Output: EAR as a float (lower = more closed)
    """
    # Pull the 6 (x, y) points for this eye
    p = [landmarks[i][:2] for i in eye_indexes]

    # Vertical distances (two pairs)
    v1 = euclidean(p[1], p[5])
    v2 = euclidean(p[2], p[4])

    # Horizontal distance (one pair — eye width)
    h  = euclidean(p[0], p[3])

    # Avoid division by zero
    if h == 0:
        return 0.0

    ear = (v1 + v2) / (2.0 * h)
    return round(ear, 4)


# Test: run this file directly to see EAR values live.
# The first 3 seconds record your normal open-eye EAR (like calibration),
# then it shows how long your eyes have been closed, with the app's limits.
if __name__ == "__main__":
    import cv2
    import sys
    import os
    import time
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.vision.webcam import get_frame, cap
    from src.vision.face_mesh import get_landmarks
    from src.brain.fusion import EYES_CLOSED_DANGER_SEC, EYES_CLOSED_CRITICAL_SEC

    print("EAR detector running... Press Q to quit.")
    print("Keep your eyes open normally for the first 3 seconds.")

    start = time.time()
    samples = []
    baseline = None
    closed_since = None
    blinks = 0

    while True:
        frame = get_frame()
        if frame is None:
            continue

        landmarks = get_landmarks(frame)
        ear = None
        if landmarks:
            ear = (compute_ear(landmarks, LEFT_EYE) + compute_ear(landmarks, RIGHT_EYE)) / 2.0

        if baseline is None:
            if ear is not None:
                samples.append(ear)
            cv2.putText(frame, f"Eyes open normally... {3 - (time.time() - start):.1f}s",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if time.time() - start >= 3 and samples:
                baseline = float(np.median(samples))
                print(f"Normal open-eye EAR = {baseline:.3f}")
        elif ear is None:
            cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            if ear < baseline * CLOSED_RATIO:
                closed_since = closed_since or time.time()
            else:
                if closed_since and time.time() - closed_since < EYES_CLOSED_DANGER_SEC:
                    blinks += 1
                closed_since = None
            closed_sec = time.time() - closed_since if closed_since else 0.0

            if closed_sec >= EYES_CLOSED_CRITICAL_SEC:
                label, color = f"CLOSED {closed_sec:.1f}s -> CRITICAL", (0, 0, 255)
            elif closed_sec >= EYES_CLOSED_DANGER_SEC:
                label, color = f"CLOSED {closed_sec:.1f}s -> DANGER", (0, 128, 255)
            elif closed_since:
                label, color = f"closed {closed_sec:.1f}s", (0, 200, 255)
            else:
                label, color = "Awake", (0, 255, 0)
            cv2.putText(frame, f"EAR: {ear:.3f} (normal {baseline:.3f})  |  {label}  |  Blinks: {blinks}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("EAR Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
