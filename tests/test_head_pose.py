import os
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import src.vision.head_pose as hp


def test_baseline_makes_calibrated_position_read_as_zero(monkeypatch):
    raw = hp.get_pose(_face(), (618, 602, 3), baseline={"pitch": 0.0, "yaw": 0.0})
    rel = hp.get_pose(_face(), (618, 602, 3), baseline={"pitch": raw["pitch"], "yaw": raw["yaw"]})
    assert rel["pitch"] == pytest.approx(0.0, abs=0.05)
    assert rel["yaw"] == pytest.approx(0.0, abs=0.05)
    assert rel["looking_away"] is False


def test_baseline_is_used_instead_of_fixed_offset():
    raw = hp.get_pose(_face(), (618, 602, 3), baseline={"pitch": 0.0, "yaw": 0.0})
    fixed = hp.get_pose(_face(), (618, 602, 3))  # old behaviour: minus CAMERA_PITCH_OFFSET
    assert fixed["pitch"] == pytest.approx(raw["pitch"] - hp.CAMERA_PITCH_OFFSET, abs=0.05)


def _face():
    # pixel positions of the 6 pose landmarks for a face looking at the camera,
    # from a front-facing portrait (602x618) run through the app's MediaPipe model
    return {1: (268, 303, 0), 152: (262, 427, 0), 263: (368, 247, 0),
            33: (203, 233, 0), 287: (334, 350, 0), 57: (212, 337, 0)}


def test_old_fixed_offset_flags_a_front_facing_driver():
    # The bug this fixes: the raw pitch of this front-facing face is about +7,
    # so the fixed 25 degree offset turns it into about -18, close to the 20
    # degree limit; a camera a little lower makes "looking straight" count as away.
    raw = hp.get_pose(_face(), (618, 602, 3), baseline={"pitch": 0.0, "yaw": 0.0})
    assert abs(raw["pitch"]) < 15
    fixed = hp.get_pose(_face(), (618, 602, 3))
    assert abs(fixed["pitch"]) > abs(raw["pitch"])
