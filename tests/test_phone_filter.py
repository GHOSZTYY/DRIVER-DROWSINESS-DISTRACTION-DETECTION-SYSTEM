import math
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.brain.phone_filter import PhoneFilter, near_driver

FACE = {234: (250, 200, 0), 454: (390, 200, 0)}   # face 140 px wide, centred at x=320
W = 640


def phone_at(cx, cy=380, conf=0.8):
    return {"confidence": conf, "box": (cx - 20, cy - 35, cx + 20, cy + 35)}


def run(positions, fps=10, landmarks=FACE):
    """Feed one phone position per frame; return how many frames counted it."""
    f = PhoneFilter()
    counted = 0
    for i, pos in enumerate(positions):
        dets = [phone_at(*pos)] if pos else []
        if f.update(dets, landmarks, W, i / fps):
            counted += 1
    return counted, f


def test_held_phone_keeps_counting():
    # a hand always wobbles: +-25 px
    positions = [(320 + 25 * math.sin(i / 3), 380) for i in range(100)]   # 10 s
    counted, f = run(positions)
    assert counted == 100
    assert f.mounted_at is None


def test_mounted_phone_is_ignored_after_4s():
    positions = [(500, 400)] * 100                                         # 10 s, perfectly still
    counted, f = run(positions)
    assert f.mounted_at is not None
    assert counted <= 41          # only counted until it was recognised (~4 s)


def test_mounted_phone_with_small_detection_jitter_is_still_mounted():
    positions = [(500 + (i % 3) * 3, 400 - (i % 2) * 3) for i in range(100)]  # +-6 px box noise
    counted, f = run(positions)
    assert f.mounted_at is not None


def test_phone_picked_up_from_mount_counts_again():
    still = [(500, 400)] * 50
    moving = [(420 + 25 * math.sin(i / 3), 380) for i in range(30)]
    counted_still, _ = run(still)
    counted_all, _ = run(still + moving)
    assert counted_all - counted_still == 30   # every frame after it left the mount counts


def test_passenger_phone_is_ignored():
    assert near_driver(phone_at(620)["box"], FACE) is False
    counted, _ = run([(620, 380)] * 30)
    assert counted == 0


def test_phone_in_drivers_lap_counts():
    assert near_driver(phone_at(330, 450)["box"], FACE) is True


def test_no_face_visible_counts_every_phone():
    assert near_driver(phone_at(620)["box"], None) is True
