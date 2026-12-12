"""
Emotion Detection Module

Uses DeepFace to detect the driver's dominant emotion.
"""

from deepface import DeepFace


def detect_emotion(frame, face_cropped=False):
    """
    Detects the dominant emotion from a video frame.

    Args:
        frame: OpenCV image (BGR)
        face_cropped: True if frame is already just the driver's face
            (see face_mesh.crop_face). DeepFace then reads that picture
            as-is instead of searching it for a face, so it can never pick
            up a passenger's face. Also steadier and about 5x faster
            (tested on real face photos).

    Returns:
        {
            "emotion": str | None
        }
    """

    try:
        result = DeepFace.analyze(
            img_path=frame,
            actions=["emotion"],
            detector_backend="skip" if face_cropped else "opencv",
            enforce_detection=False,
            silent=True
        )

        # DeepFace may return a list or a dictionary
        if isinstance(result, list):
            result = result[0]

        emotion = result.get("dominant_emotion")

        return {
            "emotion": emotion
        }

    except Exception as e:
        print(f"⚠️ DeepFace emotion detection failed: {e}")
        return {
            "emotion": None
        }
