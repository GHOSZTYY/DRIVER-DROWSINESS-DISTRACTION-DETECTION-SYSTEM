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
