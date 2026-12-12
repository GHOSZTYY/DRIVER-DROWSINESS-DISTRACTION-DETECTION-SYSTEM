import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.brain.fusion import calculate_driver_state


def test_all_clear_is_safe():
    state = calculate_driver_state(None, None, None, None, None)
    assert state["score"] == 0
    assert state["status"] == "SAFE"
    assert state["alarm"] is False
    assert state["cause"] is None
    assert state["reasons"] == []


# ---------- eyes ----------

def test_short_eye_closure_is_ignored():
    # normal or slow blink — under 1.5 s
    state = calculate_driver_state({"closed_sec": 1.0}, None, None, None, None)
    assert state["score"] == 0
    assert state["status"] == "SAFE"


def test_eyes_closed_1_5s_alone_is_danger_with_alarm():
    state = calculate_driver_state({"closed_sec": 1.5}, None, None, None, None)
    assert state["score"] == 5
    assert state["status"] == "DANGER"
    assert state["alarm"] is True
    assert state["cause"] == "Drowsiness"
    assert "Eyes closed" in state["reasons"]


def test_eyes_closed_3s_alone_is_critical():
    state = calculate_driver_state({"closed_sec": 3.0}, None, None, None, None)
    assert state["score"] == 8
    assert state["status"] == "CRITICAL"
    assert "Eyes closed 3s+" in state["reasons"]


def test_eyes_and_yawn_is_danger_with_alarm():
    state = calculate_driver_state(
        {"closed_sec": 2.0}, {"yawning": True}, None, None, None
    )
    assert state["score"] == 7
    assert state["status"] == "DANGER"
    assert state["alarm"] is True
    assert "Eyes closed" in state["reasons"]
    assert "Yawning" in state["reasons"]


def test_eyes_yawn_and_phone_is_critical_with_both_causes():
    state = calculate_driver_state(
        {"closed_sec": 2.0},
        {"yawning": True},
        {"seen_sec": 2.0},
        None,
        None,
    )
    assert state["score"] == 10
    assert state["status"] == "CRITICAL"
    assert state["alarm"] is True
    assert state["cause"] == "Drowsiness + Distraction"
    assert "Phone detected" in state["reasons"]


# ---------- face ----------

def test_face_missing_briefly_is_ignored():
    state = calculate_driver_state(None, None, None, None, None, {"missing_sec": 1.9})
    assert state["score"] == 0
    assert state["status"] == "SAFE"


def test_face_missing_2s_is_danger():
    state = calculate_driver_state(None, None, None, None, None, {"missing_sec": 2.0})
    assert state["score"] == 5
    assert state["status"] == "DANGER"
    assert "Face not visible" in state["reasons"]


def test_face_missing_5s_is_critical():
    state = calculate_driver_state(None, None, None, None, None, {"missing_sec": 5.0})
    assert state["score"] == 8
    assert state["status"] == "CRITICAL"
    assert "Face not visible 5s+" in state["reasons"]


# ---------- looking away ----------

def test_mirror_check_is_ignored():
    state = calculate_driver_state(None, None, None, {"away_sec": 1.9}, None)
    assert state["score"] == 0
    assert state["status"] == "SAFE"


def test_looking_away_2s_is_danger_from_distraction():
    state = calculate_driver_state(None, None, None, {"away_sec": 2.0}, None)
    assert state["score"] == 5
    assert state["status"] == "DANGER"
    assert state["cause"] == "Distraction"
    assert "Looking away" in state["reasons"]


def test_looking_away_4s_is_critical():
    state = calculate_driver_state(None, None, None, {"away_sec": 4.0}, None)
    assert state["score"] == 8
    assert state["status"] == "CRITICAL"
    assert "Looking away 4s+" in state["reasons"]


# ---------- phone ----------

def test_phone_glitch_under_1s_is_ignored():
    state = calculate_driver_state(None, None, {"seen_sec": 0.5}, None, None)
    assert state["score"] == 0


def test_phone_held_briefly_is_warning():
    state = calculate_driver_state(None, None, {"seen_sec": 3.0}, None, None)
    assert state["score"] == 3
    assert state["status"] == "WARNING"
    assert state["cause"] == "Distraction"
    assert "Phone detected" in state["reasons"]


def test_phone_held_5s_is_danger_but_not_critical():
    state = calculate_driver_state(None, None, {"seen_sec": 60.0}, None, None)
    assert state["score"] == 5
    assert state["status"] == "DANGER"
    assert "Phone in use 5s+" in state["reasons"]


def test_phone_plus_looking_down_is_critical():
    state = calculate_driver_state(None, None, {"seen_sec": 3.0}, {"away_sec": 2.5}, None)
    assert state["score"] == 8
    assert state["status"] == "CRITICAL"
    assert state["cause"] == "Distraction"


# ---------- frequent yawning ----------

def test_two_recent_yawns_add_nothing():
    state = calculate_driver_state(None, {"yawning": False, "recent_yawns": 2}, None, None, None)
    assert state["score"] == 0
    assert state["status"] == "SAFE"


def test_three_yawns_in_5_min_is_a_drowsy_warning():
    state = calculate_driver_state(None, {"yawning": False, "recent_yawns": 3}, None, None, None)
    assert state["score"] == 2
    assert state["status"] == "WARNING"
    assert state["alarm"] is False
    assert state["cause"] == "Drowsiness"
    assert state["reasons"] == ["Frequent yawning"]


def test_frequent_yawning_during_a_yawn_stays_a_warning():
    state = calculate_driver_state(None, {"yawning": True, "recent_yawns": 3}, None, None, None)
    assert state["score"] == 4
    assert state["status"] == "WARNING"
    assert state["reasons"] == ["Yawning", "Frequent yawning"]


def test_frequent_yawning_makes_eye_closure_worse():
    state = calculate_driver_state({"closed_sec": 1.5}, {"yawning": False, "recent_yawns": 4},
                                   None, None, None)
    assert state["score"] == 7
    assert state["status"] == "DANGER"


def test_old_yawn_result_without_count_still_works():
    state = calculate_driver_state(None, {"yawning": True}, None, None, None)
    assert state["score"] == 2


# ---------- emotion ----------

def test_angry_emotion_alone_is_warning():
    state = calculate_driver_state(None, None, None, None, {"emotion": "angry"})
    assert state["score"] == 2
    assert state["status"] == "WARNING"
    assert state["alarm"] is False
    assert state["cause"] is None
    assert "Angry" in state["reasons"]
    assert state["emotion"] == "angry"


def test_emotion_cannot_start_an_alarm():
    # phone (3) + angry (2) would be 5 — capped at 4 so emotion can't trigger DANGER
    state = calculate_driver_state(None, None, {"seen_sec": 3.0}, None, {"emotion": "angry"})
    assert state["score"] == 4
    assert state["status"] == "WARNING"
    assert state["alarm"] is False


def test_emotion_still_adds_to_an_existing_alarm():
    state = calculate_driver_state({"closed_sec": 2.0}, None, None, None, {"emotion": "angry"})
    assert state["score"] == 7
    assert state["status"] == "DANGER"


def test_falsy_dicts_do_not_crash_or_score():
    # every result present but with nothing happening —
    # should behave the same as None, no crash, no score added.
    state = calculate_driver_state(
        {"closed_sec": 0.0},
        {"yawning": False},
        {"seen_sec": 0.0},
        {"away_sec": 0.0},
        {"emotion": "neutral"},
        {"missing_sec": 0.0},
    )
    assert state["score"] == 0
    assert state["status"] == "SAFE"
    assert state["reasons"] == []
