import os
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import src.vision.head_pose as hp

SHAPE = (618, 602, 3)


def _face():
    # pixel positions of the 6 pose landmarks for a face looking at the camera,
    # from a front-facing portrait (602x618) run through the app's MediaPipe model
    return {1: (268, 303, 0), 152: (262, 427, 0), 263: (368, 247, 0),
            33: (203, 233, 0), 287: (334, 350, 0), 57: (212, 337, 0)}


def test_baseline_makes_calibrated_position_read_as_zero():
    raw = hp.get_pose(_face(), SHAPE)
    rel = hp.get_pose(_face(), SHAPE, baseline={"pitch": raw["pitch"], "yaw": raw["yaw"]})
    assert rel["pitch"] == pytest.approx(0.0, abs=0.05)
    assert rel["yaw"] == pytest.approx(0.0, abs=0.05)
    assert rel["looking_away"] is False


def test_no_baseline_returns_raw_angles():
    # calibration measures the straight-ahead position from these raw angles;
    # no fixed camera offset is applied any more
    raw = hp.get_pose(_face(), SHAPE)
    zero = hp.get_pose(_face(), SHAPE, baseline={"pitch": 0.0, "yaw": 0.0})
    assert raw["pitch"] == zero["pitch"] and raw["yaw"] == zero["yaw"]


def test_front_facing_face_reads_near_zero_raw_pitch():
    # A front-facing face reads about +7 degrees raw. The old fixed 25 degree
    # offset turned this into about -18, close to the 20 degree "looking away"
    # limit; that is why the baseline is measured per driver instead.
    raw = hp.get_pose(_face(), SHAPE)
    assert abs(raw["pitch"]) < 15
    assert raw["looking_away"] is False


def test_turning_the_head_past_the_limit_counts_as_looking_away():
    raw = hp.get_pose(_face(), SHAPE)
    # pretend the calibrated straight-ahead position was 30 degrees to one side
    rel = hp.get_pose(_face(), SHAPE, baseline={"pitch": raw["pitch"], "yaw": raw["yaw"] + 30})
    assert abs(rel["yaw"]) > hp.YAW_THRESHOLD
    assert rel["looking_away"] is True
