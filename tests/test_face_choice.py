import os
import sys
import types

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import src.vision.face_mesh as fm


def face(centre_x, width):
    """Fake MediaPipe face: only the two face-edge points matter here."""
    pts = [types.SimpleNamespace(x=centre_x, y=0.5, z=0.0) for _ in range(478)]
    pts[fm._FACE_LEFT] = types.SimpleNamespace(x=centre_x - width / 2, y=0.5, z=0.0)
    pts[fm._FACE_RIGHT] = types.SimpleNamespace(x=centre_x + width / 2, y=0.5, z=0.0)
    return pts


def test_biggest_face_is_the_driver():
    fm.reset()
    driver, passenger = face(0.3, 0.25), face(0.8, 0.12)
    assert fm._pick_driver([passenger, driver]) is driver


def test_keeps_following_driver_when_passenger_leans_in():
    fm.reset()
    fm._pick_driver([face(0.3, 0.25)])                    # driver alone
    driver, passenger = face(0.32, 0.25), face(0.75, 0.30)  # passenger now bigger
    assert fm._pick_driver([passenger, driver]) is driver


def test_switches_when_previous_face_is_gone():
    fm.reset()
    fm._pick_driver([face(0.3, 0.25)])
    other = face(0.8, 0.2)
    assert fm._pick_driver([other]) is other


def test_reset_forgets_the_driver():
    fm._pick_driver([face(0.3, 0.25)])
    fm.reset()
    assert fm._last_driver_x is None


# ---------- driver-face crop for emotion reading ----------

import numpy as np


def box_landmarks(x1, y1, x2, y2):
    """Fake pixel landmarks spread over a face box."""
    return {i: (x1 + (x2 - x1) * (i % 10) // 9, y1 + (y2 - y1) * (i // 10 % 10) // 9, 0.0)
            for i in range(100)}


def test_crop_holds_only_the_driver_face():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, 320:] = 255                      # passenger side of the picture is white
    crop = fm.crop_face(frame, box_landmarks(100, 100, 250, 300))
    assert crop is not None
    assert crop.max() == 0                    # nothing from the passenger side
    # face 150x200 px plus a 10% border on each side
    assert crop.shape[:2] == (240, 180)


def test_crop_border_stops_at_the_frame_edge():
    frame = np.zeros((480, 640, 3), np.uint8)
    crop = fm.crop_face(frame, box_landmarks(0, 0, 200, 200))
    assert crop.shape[:2] == (220, 220)       # border only on the sides inside the frame


def test_tiny_or_missing_face_gives_no_crop():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert fm.crop_face(frame, box_landmarks(100, 100, 130, 130)) is None
    assert fm.crop_face(frame, None) is None
