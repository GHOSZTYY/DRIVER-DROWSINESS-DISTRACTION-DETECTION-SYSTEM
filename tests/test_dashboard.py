import os
import re
import sqlite3
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import src.data.db as db
from src.dashboard import server


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "sessions" / "t.db"))
    db.create_tables()
    sid = db.start_session("Asha")
    db.log_event(sid, "low", phone=True, emotion="neutral",
                 cause="Distraction", reasons="Phone detected", score=3)
    db.log_event(sid, "critical", ear=0.12, cause="Drowsiness",
                 reasons="Eyes closed 3s+", score=8)
    db.log_event(sid, "critical", cause="Camera", reasons="Camera disconnected")
    # a row written by an older version: no cause / reasons / score
    conn = sqlite3.connect(db.DB_PATH)
    conn.execute("INSERT INTO events (session_id, timestamp, alert_level) "
                 "VALUES (?, '2026-10-01T10:00:00.000001', 'medium')", (sid,))
    conn.commit()
    conn.close()
    db.end_session(sid, 1)
    return server.app.test_client()


def test_session_list_shows_drive_with_readable_time(client):
    page = client.get("/").get_data(as_text=True)
    assert "Asha" in page
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", page)        # "2026-12-12 14:03:22"
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}", page)                # not raw ISO "...T14:03:22.123456"


def test_session_page_shows_status_names_cause_reasons_and_score(client):
    page = client.get("/session/1").get_data(as_text=True)
    assert ">WARNING<" in page and ">CRITICAL<" in page and ">DANGER<" in page
    assert "Distraction" in page and "Phone detected" in page and ">3<" in page
    assert "CAMERA LOST" in page
    assert "—" in page   # old row without cause shows a dash, no crash


def test_unknown_session_is_404(client):
    assert client.get("/session/99").status_code == 404
