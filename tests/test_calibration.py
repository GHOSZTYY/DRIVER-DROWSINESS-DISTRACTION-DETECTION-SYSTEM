import json
import os
import sys
import types

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import src.vision.calibration as cal


class Frame(dict):
    shape = (480, 640, 3)


class FakeCam:
    """Feeds a scripted list of per-frame readings; None = no face that frame."""

    def __init__(self, readings, clock, fps=10):
        self.readings = list(readings)
        self.clock = clock
        self.fps = fps

    def read(self):
        self.clock["t"] += 1.0 / self.fps
        if not self.readings:
            return True, open_face()
        return True, self.readings.pop(0)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    clock = {"t": 0.0}
    monkeypatch.setattr(cal, "_PROFILES_DIR", str(tmp_path))
    monkeypatch.setattr(cal, "time", types.SimpleNamespace(time=lambda: clock["t"]))
    monkeypatch.setattr(cal, "get_landmarks", lambda frame: frame or None)
    monkeypatch.setattr(cal, "detect_face", lambda frame, detector: (detector(frame), 120.0))
    monkeypatch.setattr(cal, "eyes_covered", lambda frame, lm: lm.get("covered", False))
    monkeypatch.setattr(cal, "get_pose", lambda lm, shape, baseline=None:
                        {"pitch": lm["pitch"], "yaw": lm["yaw"]})
    monkeypatch.setattr(cal, "compute_ear", lambda lm, eye: lm["ear"])
    monkeypatch.setattr(cal, "compute_mar", lambda lm: lm["mar"])
    monkeypatch.setattr(cal.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cal.cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(cal.cv2, "putText", lambda *a, **k: None)
    return clock, tmp_path


def open_face(ear=0.28, mar=0.03, pitch=-22.0, yaw=4.0, covered=False):
    return Frame(ear=ear, mar=mar, pitch=pitch, yaw=yaw, covered=covered)


def test_good_recording_is_saved(fake):
    clock, folder = fake
    result = cal.run_calibration("Asha", FakeCam([open_face()] * 50, clock))
    assert result["calibrated"] is True
    assert result["version"] == cal.PROFILE_VERSION
    assert result["ear_mean"] == pytest.approx(0.28)
    saved = json.load(open(folder / "Asha.json"))
    assert saved["calibrated"] is True


def test_blinks_do_not_drag_the_baseline_down(fake):
    clock, _ = fake
    # 20% of frames are blinks (EAR 0.05) — the mean would drop to 0.234
    frames = ([open_face()] * 4 + [open_face(ear=0.05)]) * 10
    result = cal.run_calibration("Asha", FakeCam(frames, clock))
    assert result["ear_mean"] == pytest.approx(0.28)


def test_face_missing_most_of_the_time_is_rejected(fake):
    clock, folder = fake
    frames = ([open_face()] * 2 + [Frame()] * 3) * 10   # face in 40% of frames
    result = cal.run_calibration("Asha", FakeCam(frames, clock))
    assert result["calibrated"] is False
    assert "face found" in result["error"]
    assert not (folder / "Asha.json").exists()


def test_no_face_at_all_is_rejected_not_faked(fake):
    clock, folder = fake
    result = cal.run_calibration("Asha", FakeCam([Frame()] * 50, clock))
    assert result["calibrated"] is False
    assert "ear_mean" not in result
    assert not (folder / "Asha.json").exists()


def test_closed_eyes_during_calibration_is_rejected(fake):
    clock, folder = fake
    result = cal.run_calibration("Asha", FakeCam([open_face(ear=0.10)] * 50, clock))
    assert result["calibrated"] is False
    assert "eyes" in result["error"]
    assert not (folder / "Asha.json").exists()


def test_old_profile_must_be_redone(fake):
    _, folder = fake
    json.dump({"driver": "Asha", "ear_mean": 0.3, "mar_mean": 0.5, "calibrated": True},
              open(folder / "Asha.json", "w"))
    assert cal.load_profile("Asha") is None


def test_current_profile_loads(fake):
    clock, _ = fake
    cal.run_calibration("Asha", FakeCam([open_face()] * 50, clock))
    assert cal.load_profile("Asha")["calibrated"] is True


def test_straight_ahead_head_angle_is_recorded(fake):
    clock, _ = fake
    # camera mounted above the driver: looking at the road reads as pitch -22
    result = cal.run_calibration("Asha", FakeCam([open_face()] * 50, clock))
    assert result["pitch_mean"] == pytest.approx(-22.0)
    assert result["yaw_mean"] == pytest.approx(4.0)


def test_moving_head_during_calibration_is_rejected(fake):
    clock, folder = fake
    frames = [open_face(yaw=y) for y in [0, 25, -25, 30, -30] * 10]
    result = cal.run_calibration("Asha", FakeCam(frames, clock))
    assert result["calibrated"] is False
    assert "head moved" in result["error"]


def test_sunglasses_during_calibration_is_rejected(fake):
    clock, folder = fake
    result = cal.run_calibration("Asha", FakeCam([open_face(covered=True)] * 50, clock))
    assert result["calibrated"] is False
    assert "sunglasses" in result["error"]
    assert not (folder / "Asha.json").exists()


@pytest.mark.parametrize("name", ["Asha", "Mridul B", "driver_2", "Ishaan-K", "आशा"])
def test_normal_names_are_allowed(name):
    assert cal.valid_driver_name(name)


@pytest.mark.parametrize("name", ["../../evil", r"..\x", "a/b", "C:x", "name.json", "",
                                  " padded", "CON", "nul", "x" * 41, "a\nb"])
def test_names_that_could_escape_the_profiles_folder_are_rejected(name):
    assert not cal.valid_driver_name(name)


def test_bad_name_never_touches_the_disk(fake):
    clock, folder = fake
    with pytest.raises(ValueError):
        cal.run_calibration("../../evil", FakeCam([open_face()] * 50, clock))
    with pytest.raises(ValueError):
        cal.load_profile("../secret")
    assert list(folder.iterdir()) == []
