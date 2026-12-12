import cv2
import numpy as np

# 3D model points of a generic face (in centimetres)
MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),    # Nose tip        — landmark 1
    (0.0,  -63.6,  -12.5),   # Chin            — landmark 152
    (-43.3,  32.7, -26.0),   # Left eye corner  — landmark 263
    (43.3,   32.7, -26.0),   # Right eye corner — landmark 33
    (-28.9, -28.9, -24.1),   # Left mouth       — landmark 287
    (28.9,  -28.9, -24.1),   # Right mouth      — landmark 57
], dtype=np.float64)

# The 6 landmark indexes that match the 3D model points above
LANDMARK_IDS = [1, 152, 263, 33, 287, 57]

# Head turned further than this from the driver's straight-ahead position
# counts as looking away (app.py times how long it lasts)
YAW_THRESHOLD    = 25.0
PITCH_THRESHOLD  = 20.0


def get_pose(landmarks, frame_shape, baseline=None):
    """
    Estimate head pose from 6 face landmarks.

    baseline: {"pitch": float, "yaw": float} — the driver's own straight-ahead
    angles from calibration. They are subtracted so "looking at the road" reads
    as pitch 0 / yaw 0 for any camera position. Without a baseline the raw
    angles are returned (calibration uses this to measure the baseline).
    """
    if landmarks is None:
        return None

    h, w = frame_shape[:2]

    # Pull the 6 matching 2D image points
    image_points = np.array([
        landmarks[i][:2] for i in LANDMARK_IDS
    ], dtype=np.float64)

    # Build camera matrix
    focal_length  = w
    center        = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0,            center[0]],
        [0,            focal_length, center[1]],
        [0,            0,            1         ]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))

    # Solve PnP
    success, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS, image_points,
        camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    # Convert rotation vector to rotation matrix
    rmat, _ = cv2.Rodrigues(rvec)

    # Extract Euler angles manually
    sy = np.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
    singular = sy < 1e-6

    if not singular:
        pitch = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
        yaw   = np.degrees(np.arctan2(-rmat[2, 0], sy))
        roll  = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
    else:
        pitch = np.degrees(np.arctan2(-rmat[1, 2], rmat[1, 1]))
        yaw   = np.degrees(np.arctan2(-rmat[2, 0], sy))
        roll  = 0.0

    # Measure against the driver's calibrated straight-ahead position
    if baseline is not None:
        pitch = pitch - baseline["pitch"]
        yaw = yaw - baseline["yaw"]
    # keep angles in -180..180 after the subtraction
    pitch = (pitch + 180.0) % 360.0 - 180.0
    yaw = (yaw + 180.0) % 360.0 - 180.0

    # Relative to the road:
    #   pitch ≈ 0  → looking straight at road (normal driving)
    #   pitch > 0  → looking up (ceiling, rearview mirror)
    #   pitch < 0  → looking down (phone, lap, dashboard)
    looking_away = abs(yaw) > YAW_THRESHOLD or abs(pitch) > PITCH_THRESHOLD

    return {
        "pitch":      round(float(pitch), 2),
        "yaw":        round(float(yaw),   2),
        "roll":       round(float(roll),  2),
        "looking_away": bool(looking_away),  # this frame only — app.py times it in seconds
    }


# Test: run this file directly to see head pose values live.
# The first 3 seconds record your straight-ahead position (like calibration),
# then angles are shown relative to it, with the app's looking-away timer.
if __name__ == "__main__":
    import sys
    import os
    import time
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.vision.webcam import get_frame, cap
    from src.vision.face_mesh import get_landmarks
    from src.brain.fusion import LOOKING_AWAY_DANGER_SEC, LOOKING_AWAY_CRITICAL_SEC

    print("Head pose running... Press Q to quit.")
    print("Look straight ahead for the first 3 seconds.")

    start = time.time()
    raw_pitch, raw_yaw = [], []
    baseline = None
    away_since = None

    while True:
        frame = get_frame()
        if frame is None:
            continue

        landmarks = get_landmarks(frame)

        if baseline is None:
            # recording the straight-ahead position
            raw = get_pose(landmarks, frame.shape)
            if raw:
                raw_pitch.append(raw["pitch"])
                raw_yaw.append(raw["yaw"])
            cv2.putText(frame, f"Look straight ahead... {3 - (time.time() - start):.1f}s",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if time.time() - start >= 3 and raw_pitch:
                baseline = {"pitch": float(np.median(raw_pitch)), "yaw": float(np.median(raw_yaw))}
                print(f"Straight ahead = pitch {baseline['pitch']:+.1f}, yaw {baseline['yaw']:+.1f}")
        else:
            result = get_pose(landmarks, frame.shape, baseline=baseline)
            if result:
                if result["looking_away"]:
                    away_since = away_since or time.time()
                else:
                    away_since = None
            away_sec = time.time() - away_since if away_since else 0.0

            if result is None:
                label, color = "NO FACE / NO POSE", (0, 0, 255)
            elif away_sec >= LOOKING_AWAY_CRITICAL_SEC:
                label, color = f"LOOKING AWAY {away_sec:.1f}s -> CRITICAL", (0, 0, 255)
            elif away_sec >= LOOKING_AWAY_DANGER_SEC:
                label, color = f"LOOKING AWAY {away_sec:.1f}s -> DANGER", (0, 128, 255)
            elif result["looking_away"]:
                label, color = f"looking away {away_sec:.1f}s", (0, 200, 255)
            else:
                label, color = "OK", (0, 255, 0)

            if result:
                cv2.putText(frame,
                    f"Yaw:{result['yaw']:+.1f}  Pitch:{result['pitch']:+.1f}  Roll:{result['roll']:+.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, label, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        cv2.imshow("Head Pose Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
