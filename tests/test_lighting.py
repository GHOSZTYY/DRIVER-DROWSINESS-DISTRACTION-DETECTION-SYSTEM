import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import src.vision.lighting as L


def test_bright_frame_is_not_changed():
    frame = np.full((48, 64, 3), 150, dtype=np.uint8)
    out, level = L.enhance_if_dark(frame)
    assert out is frame
    assert level == 150


def test_dark_frame_is_brightened():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 40, (48, 64, 3), dtype=np.uint8)
    out, level = L.enhance_if_dark(frame)
    assert level < L.LOW_LIGHT_LEVEL
    assert L.brightness(out) > level


def test_detect_face_retries_only_dark_frames_without_a_face():
    calls = []

    def detector(frame):
        calls.append(L.brightness(frame))
        return None

    L.detect_face(np.full((48, 64, 3), 150, dtype=np.uint8), detector)
    assert len(calls) == 1            # bright: no second try
    calls.clear()
    L.detect_face(np.full((48, 64, 3), 30, dtype=np.uint8), detector)
    assert len(calls) == 2            # dark and no face: second, brightened try


def test_detect_face_keeps_plain_result_when_found():
    calls = []
    lm, _ = L.detect_face(np.full((48, 64, 3), 30, dtype=np.uint8),
                          lambda f: calls.append(1) or {"face": 1})
    assert lm == {"face": 1} and len(calls) == 1


def test_light_notice_levels():
    assert L.light_notice(150) is None
    assert "Low light" in L.light_notice(60)
    assert "TOO DARK" in L.light_notice(10)


def _face_landmarks():
    lm = {}
    for i, x in zip(L._LEFT_EYE_AREA, [60, 65, 70, 75, 70, 65]):
        lm[i] = (x, 40 if i in (385, 387) else 46 if i in (373, 380) else 43, 0)
    for i, x in zip(L._RIGHT_EYE_AREA, [25, 30, 35, 40, 35, 30]):
        lm[i] = (x, 40 if i in (160, 158) else 46 if i in (153, 144) else 43, 0)
    lm[50], lm[280] = (30, 65, 0), (70, 65, 0)
    lm[234], lm[454] = (15, 50, 0), (85, 50, 0)
    return lm


def test_sunglasses_detected_from_dark_eye_areas():
    face = np.full((100, 100, 3), 160, dtype=np.uint8)
    assert L.eyes_covered(face, _face_landmarks()) is False
    face[35:52, 20:80] = 15            # dark lenses over both eyes
    assert L.eyes_covered(face, _face_landmarks()) is True


def test_no_face_means_cannot_tell():
    assert L.eyes_covered(np.zeros((10, 10, 3), dtype=np.uint8), None) is False
