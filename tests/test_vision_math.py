import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.vision.eye_ear import compute_ear, LEFT_EYE, RIGHT_EYE
from src.vision.mouth_mar import compute_mar


def _make_eye_landmarks(eye_indexes, p0, p1, p2, p3, p4, p5):
    """Build a landmarks dict with just the 6 points an eye needs, in the
    order compute_ear reads them: p[0]=eye_indexes[0], ..., p[5]=eye_indexes[5].
    """
    points = [p0, p1, p2, p3, p4, p5]
    return {idx: (x, y, 0.0) for idx, (x, y) in zip(eye_indexes, points)}


def test_compute_ear_zero_horizontal_distance_returns_zero():
    # p0 and p3 (the horizontal pair) coincide -> division-by-zero guard.
    landmarks = _make_eye_landmarks(
        LEFT_EYE,
        (5, 5), (0, 0), (0, 0), (5, 5), (0, 0), (0, 0),
    )
    assert compute_ear(landmarks, LEFT_EYE) == 0.0


def test_compute_ear_plausible_open_eye():
    # Rectangle-ish eye: horizontal width 10, both vertical pairs height 4.
    landmarks = _make_eye_landmarks(
        LEFT_EYE,
        (0, 0), (2, -2), (7, -2), (10, 0), (7, 2), (2, 2),
    )
    ear = compute_ear(landmarks, LEFT_EYE)
    assert isinstance(ear, float)
    assert ear == 0.4
    assert 0 < ear < 1


def test_compute_ear_works_for_right_eye_indexes_too():
    landmarks = _make_eye_landmarks(
        RIGHT_EYE,
        (0, 0), (2, -2), (7, -2), (10, 0), (7, 2), (2, 2),
    )
    ear = compute_ear(landmarks, RIGHT_EYE)
    assert ear == 0.4


def test_compute_mar_zero_horizontal_distance_returns_zero():
    landmarks = {
        13: (4, -3, 0.0), 14: (4, 3, 0.0),
        81: (2, -2, 0.0), 178: (2, 2, 0.0),
        311: (6, -2, 0.0), 402: (6, 2, 0.0),
        61: (5, 0, 0.0),
        291: (5, 0, 0.0),  # coincides with 61 -> horizontal == 0
    }
    assert compute_mar(landmarks) == 0.0


def test_compute_mar_plausible_open_mouth():
    # inner-lip gaps: 6 at the centre, 3 either side; mouth width 10
    landmarks = {
        13: (5, -3, 0.0), 14: (5, 3, 0.0),
        81: (3, -1.5, 0.0), 178: (3, 1.5, 0.0),
        311: (7, -1.5, 0.0), 402: (7, 1.5, 0.0),
        61: (0, 0, 0.0),
        291: (10, 0, 0.0),
    }
    mar = compute_mar(landmarks)
    assert isinstance(mar, float)
    assert mar == 0.4
    assert 0 <= mar < 3


def test_compute_mar_closed_mouth_reads_near_zero():
    # Upper and lower inner lip touching: the old 81->311 pair (both upper lip)
    # used to read ~0.24 here; matching upper/lower pairs read 0.
    landmarks = {
        13: (5, 0, 0.0), 14: (5, 0, 0.0),
        81: (3, 0, 0.0), 178: (3, 0, 0.0),
        311: (7, 0, 0.0), 402: (7, 0, 0.0),
        61: (0, 0, 0.0), 291: (10, 0, 0.0),
    }
    assert compute_mar(landmarks) == 0.0
