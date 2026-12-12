"""
Session history dashboard — Flask, read-only over db.py.

Run separately from the camera app (its own terminal):
    python src/dashboard/server.py
Then open http://127.0.0.1:5000
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from flask import Flask, render_template, abort

from src.data.db import create_tables, get_all_sessions, get_events_for_session

app = Flask(__name__)


@app.route('/')
def index():
    sessions = get_all_sessions()
    return render_template('index.html', sessions=sessions)


@app.route('/session/<int:session_id>')
def session_detail(session_id):
    events = get_events_for_session(session_id)
    sessions = {s['id']: s for s in get_all_sessions()}
    session = sessions.get(session_id)
    if session is None:
        abort(404)
    return render_template('session.html', session=session, events=events)


if __name__ == '__main__':
    create_tables()
    # debug off: Flask's debug mode lets the browser run Python code on this computer
    app.run(debug=False)
