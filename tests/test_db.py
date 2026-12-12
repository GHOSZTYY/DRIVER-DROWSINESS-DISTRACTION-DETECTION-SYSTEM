import os
import sqlite3
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import src.data.db as db


def test_new_database_stores_cause_reasons_and_score(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "s" / "t.db"))
    db.create_tables()
    sid = db.start_session("Asha")
    db.log_event(sid, "low", phone=True, cause="Distraction",
                 reasons="Phone detected", score=3)
    row = dict(db.get_events_for_session(sid)[0])
    assert row["alert_level"] == "low"
    assert row["cause"] == "Distraction"
    assert row["reasons"] == "Phone detected"
    assert row["score"] == 3


def test_old_database_gets_the_new_columns(monkeypatch, tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("""CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL, timestamp TEXT NOT NULL, alert_level TEXT NOT NULL,
        ear_score REAL, mar_score REAL, yaw_angle REAL, phone_detected INTEGER DEFAULT 0,
        emotion_label TEXT)""")
    old.execute("INSERT INTO events (session_id, timestamp, alert_level) VALUES (1, '2026-01-01T00:00:00', 'medium')")
    old.commit()
    old.close()

    monkeypatch.setattr(db, "DB_PATH", str(path))
    db.create_tables()
    db.create_tables()   # running twice must not fail
    rows = [dict(r) for r in db.get_events_for_session(1)]
    assert rows[0]["alert_level"] == "medium"   # old row kept
    assert rows[0]["cause"] is None
    db.log_event(1, "critical", cause="Drowsiness", reasons="Eyes closed 3s+", score=8)
    assert dict(db.get_events_for_session(1)[1])["cause"] == "Drowsiness"
