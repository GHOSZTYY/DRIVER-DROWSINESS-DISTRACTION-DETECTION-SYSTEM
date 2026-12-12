# Driver Drowsiness & Distraction Detection System

A real-time, webcam-based driver safety co-pilot. It watches the driver's face
through an ordinary webcam, checks for signs of sleepiness and distraction,
combines everything into one safety score, and raises escalating alerts —
from a soft beep up to a repeating alarm and a spoken "please pull over"
warning.

Everything runs locally on a laptop. No special hardware is needed beyond a
webcam and speakers.

> **Status:** academic prototype. The detection and alert logic is complete
> and tested with real face photos and simulations; it has not yet been
> validated on live driving video. The **SOS SMS is an early placeholder**
> and has not been built as a proper feature yet (see
> [Project status](#project-status)).

---

## Table of contents

- [What it detects](#what-it-detects)
- [How it works](#how-it-works)
- [Safety score and alert levels](#safety-score-and-alert-levels)
- [Personal calibration](#personal-calibration)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Running the app](#running-the-app)
- [Testing individual modules](#testing-individual-modules)
- [Automated tests](#automated-tests)
- [Session logging (SQLite)](#session-logging-sqlite)
- [Session history dashboard](#session-history-dashboard)
- [Configuration and tuning](#configuration-and-tuning)
- [Known limitations](#known-limitations)
- [Project status](#project-status)
- [Team](#team)

---

## What it detects

| Signal | How it is measured | Module |
|---|---|---|
| **Eye closure** | Eye Aspect Ratio (EAR) from 6 landmarks per eye, compared with the driver's calibrated baseline | `src/vision/eye_ear.py` |
| **Yawning** | Mouth Aspect Ratio (MAR) from the inner lip edge (3 upper/lower pairs over the mouth width); the mouth must stay wide open for 1.5 s; 3+ yawns within 5 minutes count as frequent yawning | `src/vision/mouth_mar.py`, `src/brain/fusion.py` |
| **Looking away** | Head yaw / pitch from a 6-point PnP solve (OpenCV `solvePnP`), measured relative to the driver's calibrated straight-ahead position | `src/vision/head_pose.py` |
| **Phone usage** | YOLOv8n object detection, restricted to the COCO "cell phone" class, timed in seconds; mounted phones and phones out of the driver's reach are ignored | `src/vision/phone_yolo.py`, `src/brain/phone_filter.py` |
| **Emotional state** | DeepFace emotion analysis (angry, fear, sad, surprise raise the risk); read only from the driver's own face (cut out of the frame, so never a passenger's), only while the face is visible, and only after two readings in a row agree | `src/brain/emotion_detection.py` |

All face-based signals come from **MediaPipe Face Landmarker** (478 facial
landmarks per frame). It looks for up to 3 faces and picks the driver: the
biggest face (closest to the camera) at the start of a drive, and after that
the face nearest to where the driver was last seen, so a passenger leaning in
can't take over. The same face is cut out of the frame for emotion reading.

**Lighting and sunglasses** (`src/vision/lighting.py`): if no face is found
in a dark frame, the app tries again on a brightened copy (CLAHE contrast
boost). The screen shows `Low light` below brightness 80/255 and
`TOO DARK - monitoring unreliable` below 25. If both eye areas are much darker
than the cheeks (sunglasses), the eye-closure check is switched off and the
screen says `EYES NOT VISIBLE`; the face, head, yawn and phone checks keep
working. Once the eyes have been hidden for 3 seconds, a voice also says that
eye monitoring is paused. It repeats at most once a minute while the eyes
stay hidden, and never talks over an alarm.

---

## How it works

```
 Webcam frame (640x480)
        │
        ▼
 MediaPipe Face Landmarker ──► EAR (eyes)   ──┐
        │                  ──► MAR (mouth)  ──┤
        │                  ──► Head pose    ──┤
        │                                     │
        ├──► YOLOv8n (cell phone only) ───────┤
        │                                     ▼
        └──► DeepFace (every 2 s, background) ─► Fusion engine ──► score + status
                                                               │
                         ┌──────────────┬─────────────────────┼────────────────┐
                         ▼              ▼                     ▼                ▼
                    Beep (pygame)  Voice (pyttsx3)   SOS (placeholder)  SQLite event log
```

1. **Capture** — frames are read from webcam 0 (DirectShow backend on Windows).
2. **Perceive** — each frame goes through the landmark model, the phone
   detector, and (every 2 seconds, on a background thread because it is heavy)
   the emotion model.
3. **Judge** — eye, mouth and head readings are checked against the driver's
   own calibrated baseline. Every sign is timed in real seconds (eyes closed,
   face missing, looking away, phone in view, mouth open), so blinks, mirror
   checks and detection glitches are ignored and the app behaves the same on
   a fast or slow computer.
4. **Fuse** — `src/brain/fusion.py` adds up weighted points from every signal
   into one score and maps it to a status.
5. **Act** — a beep plays as soon as the status gets worse, and keeps
   repeating while the driver stays `DANGER` or `CRITICAL`, so a single short
   beep can't be slept through. The voice runs on a background thread so
   the video never freezes.
6. **Record** — each session and every alert are written to a local SQLite
   database.

---

## Safety score and alert levels

The fusion engine gives points for each active warning sign:

| Condition | Points |
|---|---|
| Face not visible for 5+ seconds (head dropped, face covered, camera blocked) | +8 |
| Face not visible for 2–5 seconds | +5 |
| Eyes closed for 3+ seconds (EAR below 80% of baseline) | +8 |
| Eyes closed for 1.5–3 seconds | +5 |
| Looking away for 4+ seconds (yaw > 25° or pitch > 20°) | +8 |
| Looking away for 2–4 seconds | +5 |
| Phone in view for 5+ seconds (confidence ≥ 0.5) | +5 |
| Phone in view for 1–5 seconds | +3 |
| Yawning (inner-lip MAR above 0.32, or baseline + 0.25 if higher, held for 1.5+ seconds) | +2 |
| Frequent yawning: 3 or more yawns started within the last 5 minutes (stays while the yawns are recent) | +2 |
| Emotion: angry or fear | +2 |
| Emotion: sad or surprise | +1 |

Emotion can add to an alarm that other signs already caused, but it can never
start one: if the other signs are below 5 points, emotion can only raise the
total to 4 (`WARNING`). A phone alone never goes past `DANGER`; looking down at
it adds the looking-away points on top.

The total score sets the driver's status:

| Score | Status | What happens |
|---|---|---|
| 0 | `SAFE` | Nothing — green HUD |
| 1 – 4 | `WARNING` | Soft beep (once); event logged |
| 5 – 7 | `DANGER` | Medium beep, repeated every 2 s while it lasts; event logged |
| 8+ | `CRITICAL` | Loud beep every 1 s, spoken "please pull over" warning every 6 s, event logged (the SOS placeholder is also triggered) |

History gets one entry when an episode starts (`WARNING` or worse) and one
more each time it gets worse (`WARNING` → `DANGER` → `CRITICAL`). Flickering
in and out doesn't add entries; a new episode is only logged after 3 seconds
of calm. A `WARNING` caused only by an emotion guess isn't logged.

If the camera disconnects during a drive, monitoring doesn't stop: the app
shows `CAMERA LOST`, sounds the critical beep every 2 s, says "the driver
monitoring camera is disconnected" (repeated every 6 s), logs the event
(cause `Camera`) and tries to reopen the camera every 2 s until it's back.
The SOS placeholder is not triggered for this.

Every alert also gets a **cause**: `Drowsiness` (eyes closed, face not
visible, yawning, frequent yawning), `Distraction` (phone, looking away) or both.

The on-screen HUD shows the driver name, FPS, current status with its cause
and score (for example `DANGER (Distraction)  Score: 5`), the reasons behind
it (for example `Phone detected, Looking away`), the latest emotion, and the
number of yawns (this session, and in the last 5 minutes).

---

## Personal calibration

Eye and mouth shapes differ a lot between people, so a fixed EAR/MAR threshold
gives false alarms for some drivers and misses others. Instead, the app records
a **5-second baseline** for each driver while they look ahead normally:

- median EAR (eye openness) and its standard deviation
- median MAR (mouth openness)
- median head pitch and yaw while looking at the road. This is the
  "straight ahead" position for this camera, so the camera can sit above,
  below or to the side of the driver without any manual angle setting.

The median is used instead of the mean so blinks and talking during the
recording don't shift the baseline.

A recording is **rejected, and nothing is saved**, if:

- the face was found in fewer than 60% of the frames (or fewer than 10),
- the head moved too much (head angle spread over 8°),
- the eyes were covered (sunglasses) in more than half the frames, or
- the median EAR is below 0.15, meaning the eyes looked closed or covered
  (half asleep, squinting, sunglasses).

The app then asks the driver to press `c` again and keeps any previous
profile. Driving can't start without a valid profile.

The profile is saved to `data/profiles/<driver_name>.json` and reused on the
next run. Each profile stores a version number; profiles made by an older
version of the app are ignored and the driver is asked to recalibrate.

---

## Tech stack

| Area | Library |
|---|---|
| Video capture and drawing | OpenCV |
| Face landmarks | MediaPipe 0.10.14 (Tasks API, `face_landmarker.task`) |
| Phone detection | Ultralytics YOLOv8n 8.4.130 |
| Emotion recognition | DeepFace on TensorFlow 2.16.1 / tf-keras 2.16.0 |
| Maths | NumPy 1.26.4, SciPy |
| Audio alerts | pygame (WAV beeps), pyttsx3 (offline text-to-speech) |
| SOS messaging (placeholder) | Twilio, python-dotenv |
| Storage | SQLite (Python standard library) |

---

## Project structure

```
.
├── app.py                      # Entry point: menu, calibration, main driving loop, HUD
├── requirements.txt
├── .env.template               # Twilio credential placeholders (copy to .env)
├── assets/                     # Alert sounds: soft.wav, medium.wav, critical.wav
├── models/                     # face_landmarker.task, yolov8n.pt (auto-downloaded)
├── notes/
│   └── decision.md             # Landmark index decisions shared by the team
├── data/                       # Created at runtime (profiles + session database)
└── src/
    ├── vision/
    │   ├── webcam.py           # Shared webcam helper for module tests
    │   ├── face_mesh.py        # MediaPipe Face Landmarker wrapper; picks the driver's face
    │   ├── eye_ear.py          # Eye Aspect Ratio
    │   ├── mouth_mar.py        # Mouth Aspect Ratio
    │   ├── head_pose.py        # Yaw / pitch / roll via solvePnP
    │   ├── phone_yolo.py       # YOLOv8n "cell phone" detections
    │   ├── lighting.py         # Low-light retry, darkness warning, sunglasses check
    │   └── calibration.py      # Per-driver baseline recording and loading
    ├── brain/
    │   ├── phone_filter.py     # Ignores mounted phones and the passenger's phone
    │   ├── emotion_detection.py# DeepFace dominant emotion
    │   └── fusion.py           # Weighted score -> SAFE / WARNING / DANGER / CRITICAL
    ├── alerts/
    │   ├── beep.py             # Plays the three alert sounds
    │   ├── voice.py            # Spoken warnings
    │   └── sos.py              # SOS SMS via Twilio (early placeholder)
    ├── data/
    │   └── db.py               # SQLite sessions + events
    └── dashboard/
        ├── server.py           # Session history website (Flask)
        └── templates/          # index.html (all drives), session.html (one drive)
```

---

## Setup

Requirements: **Python 3.9 – 3.12** (supported range of TensorFlow 2.16 and
MediaPipe 0.10.14; developed on 3.11), a webcam, and speakers. Developed and
tested on Windows.

```bash
git clone https://github.com/GHOSZTYY/DRIVER-DROWSINESS-DISTRACTION-DETECTION-SYSTEM.git
cd DRIVER-DROWSINESS-DISTRACTION-DETECTION-SYSTEM

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

### Optional: SOS SMS (placeholder)

The SOS message is an early placeholder, not a finished feature. To try it,
copy the template and fill in your Twilio details:

```bash
copy .env.template .env           # Windows
# cp .env.template .env           # macOS / Linux
```

```
TWILIO_ACCOUNT_SID=your_sid_here
TWILIO_AUTH_TOKEN=your_token_here
TWILIO_FROM=your_twilio_number
TWILIO_TO=your_personal_number
```

Without a `.env` file the app still runs; it prints a warning and skips the
SMS. Never commit your `.env` file.

### Models

- `models/face_landmarker.task` is downloaded automatically on first run if it
  is missing.
- `models/yolov8n.pt` is downloaded automatically by Ultralytics on first run.
- DeepFace downloads its emotion weights on first use.

The first run therefore needs an internet connection.

---

## Running the app

```bash
python app.py
```

The sounds, models, driver profiles and database are all found relative to
the project folder, so the app can also be started from another folder
(e.g. `python path/to/app.py`).

1. Enter the driver's name (press Enter for `Driver`). Up to 40 letters
   (any language), digits, spaces, `-` or `_`; the app asks again for
   anything else, because the name becomes the profile's file name.
2. Press **`c`** to calibrate — look straight ahead and act naturally for
   5 seconds.
3. Press **`s`** to start the driving session.
4. Press **`q` twice within 3 seconds** to stop driving and return to the
   menu (one stray press does nothing); press **`q`** in the menu to quit.

| Key | Where | Action |
|---|---|---|
| `c` | Menu | Calibrate (5 s baseline) |
| `s` | Menu | Start driving (needs a profile) |
| `q` `q` | Driving | Stop and return to menu (second press within 3 s) |
| `q` | Menu | Quit |

Start-up takes around 15 seconds while TensorFlow, DeepFace and YOLO load.

---

## Testing individual modules

Most modules have a small live test you can run on its own. The eye and
head-pose tests first record your normal position for 3 seconds (like a
short calibration), then use the same rules and limits as the app:

```bash
python src/vision/webcam.py            # raw webcam feed
python src/vision/face_mesh.py         # landmarks drawn on your face
python src/vision/eye_ear.py           # live EAR, eyes-closed timer, blink count
python src/vision/mouth_mar.py         # live MAR + yawn flag
python src/vision/head_pose.py         # live yaw / pitch / roll + looking-away timer
python src/vision/phone_yolo.py        # phone detection with the mounted/passenger filter
python src/alerts/beep.py              # plays the medium alert
python src/alerts/voice.py             # speaks a test warning
python src/alerts/sos.py               # sends a test SMS (needs .env)
python src/data/db.py                  # creates the DB and writes sample rows
```

---

## Automated tests

The `tests/` folder has 88 automated tests. They need no webcam: the camera,
clock and models are replaced by small stand-ins where needed.

```bash
python -m pytest -q tests
```

| File | What it checks |
|---|---|
| `test_fusion.py` | Points and status for every warning sign, timers, frequent yawning, cause, emotion cap |
| `test_calibration.py` | Calibration accepted/rejected, median baseline, head angle, sunglasses, driver names |
| `test_phone_filter.py` | Held vs mounted phone, passenger's phone |
| `test_lighting.py` | Dark-frame retry, light warnings, sunglasses check |
| `test_vision_math.py` | Eye (EAR) and mouth (MAR) formulas |
| `test_face_choice.py` | Picking the driver's face when several faces are visible, and cutting it out for emotion reading |
| `test_head_pose.py` | Head angle relative to the calibrated position (real face points) |
| `test_db.py` | History columns and upgrading older databases |
| `test_dashboard.py` | Dashboard pages: status names, cause, reasons, score, camera-lost rows, older rows |

Run them after every change; all of them should pass.

---

## Session logging (SQLite)

Database file: `data/sessions/driver_safety.db`

**`sessions`** — one row per drive

| Column | Meaning |
|---|---|
| `id` | Session ID |
| `driver_name` | Driver |
| `started_at`, `ended_at` | ISO timestamps |
| `total_alerts` | Alerts raised in the session |

**`events`** — one row per alert episode, plus one each time it gets worse

| Column | Meaning |
|---|---|
| `session_id` | Links to `sessions.id` |
| `timestamp` | When it happened |
| `alert_level` | `low`, `medium` or `critical` |
| `ear_score`, `mar_score`, `yaw_angle` | Readings at that moment |
| `phone_detected` | 1 if a phone was seen |
| `emotion_label` | Detected emotion |
| `cause` | `Drowsiness`, `Distraction` or `Drowsiness + Distraction` |
| `reasons` | What was detected, e.g. `Eyes closed, Yawning` |
| `score` | Fusion score at that moment |

Databases created by older versions get the `cause`, `reasons` and `score`
columns added automatically on start-up; existing rows are kept.

`get_all_sessions()` and `get_events_for_session()` in `src/data/db.py` read
the history back; the dashboard below uses them.

---

## Session history dashboard

A small website for looking back at past drives. Run it in its own terminal
(the camera app doesn't need to be running):

```bash
python src/dashboard/server.py
```

Then open <http://127.0.0.1:5000>.

- **All sessions:** driver, start and end time, number of alarms.
- **One session:** every logged event with its time, level (`WARNING`,
  `DANGER`, `CRITICAL` or `CAMERA LOST`), cause, reasons, score, and the
  eye, mouth, head, phone and emotion readings at that moment.

It only reads the database and is reachable only from this computer.

---

## Configuration and tuning

| Setting | File | Default | Meaning |
|---|---|---|---|
| `EYES_CLOSED_DANGER_SEC` / `EYES_CLOSED_CRITICAL_SEC` | `src/brain/fusion.py` | 1.5 s / 3 s | Eyes-closed time before DANGER / CRITICAL |
| `NO_FACE_DANGER_SEC` / `NO_FACE_CRITICAL_SEC` | `src/brain/fusion.py` | 2 s / 5 s | Face-missing time before DANGER / CRITICAL |
| `LOOKING_AWAY_DANGER_SEC` / `LOOKING_AWAY_CRITICAL_SEC` | `src/brain/fusion.py` | 2 s / 4 s | Looking-away time before DANGER / CRITICAL |
| `PHONE_WARNING_SEC` / `PHONE_DANGER_SEC` | `src/brain/fusion.py` | 1 s / 5 s | Phone-in-view time before WARNING / DANGER |
| `PHONE_GRACE_SEC` | `app.py` | 1 s | How long the phone can go undetected before its timer resets |
| `BEEP_REPEAT_SEC` | `app.py` | DANGER 2 s, CRITICAL 1 s | How often the beep repeats while the alert lasts |
| `VOICE_REPEAT_SEC` | `app.py` | 6 s | How often the spoken warning repeats while CRITICAL |
| `MIN_BEEP_GAP_SEC` | `app.py` | 1 s | Shortest time between two beeps |
| `EPISODE_END_SEC` | `app.py` | 3 s | Calm time before a new alert is logged again |
| `EMOTION_EVERY_SEC` | `app.py` | 2 s | How often DeepFace runs (in the background) |
| `EMOTION_MAX_AGE_SEC` | `app.py` | 6 s | A confirmed emotion falls back to neutral if not confirmed again within this time |
| `CLOSED_RATIO` | `src/vision/eye_ear.py` | 0.8 × baseline | Eye openness below this counts as closing |
| `YAWN_MIN_MAR` / `YAWN_ABOVE_BASELINE` | `app.py` | 0.32 / +0.25 | Mouth openness that counts as yawn-wide |
| `YAWN_MIN_SEC` | `app.py` | 1.5 s | How long the mouth must stay yawn-wide (filters out talking) |
| `YAWN_EYE_IGNORE_SEC` | `app.py` | 6 s | Eye closure is ignored this long during a yawn (eyes squint when yawning) |
| `EYES_HIDDEN_NOTICE_AFTER_SEC` / `EYES_HIDDEN_NOTICE_REPEAT_SEC` | `app.py` | 3 s / 60 s | Eyes hidden (sunglasses) this long before the spoken notice, and how often it may repeat |
| `FREQUENT_YAWN_COUNT` / `FREQUENT_YAWN_WINDOW_SEC` | `src/brain/fusion.py` | 3 / 5 min | This many yawns within this time count as frequent yawning (+2) |
| `YAW_THRESHOLD` / `PITCH_THRESHOLD` | `src/vision/head_pose.py` | 25° / 20° | Head turn limits |
| Phone confidence | `src/vision/phone_yolo.py` | 0.5 | Minimum YOLO confidence for a phone box |
| `MOUNTED_STILL_SEC` / `MOUNTED_MAX_MOVE` | `src/brain/phone_filter.py` | 4 s / 2% of frame width | A phone that stays this still this long is treated as mounted and ignored |
| `PHONE_REACH` | `src/brain/phone_filter.py` | 1 face width | Phones further than this to the side of the driver's face are ignored (passenger) |
| Score bands | `src/brain/fusion.py` | 0 / 1–4 / 5–7 / 8+ | Status boundaries |

---

## Known limitations

- A face hidden for 2+ seconds for an innocent reason (drinking from a bottle,
  a long look over the shoulder) is still treated as `DANGER`, and 5+ seconds
  as `CRITICAL`, because the system cannot tell this apart from a head drop.
- While the mouth is yawning-wide, eye closure is ignored for up to 6 seconds
  (eyes squint during a yawn). Someone falling asleep with the jaw dropped
  wide open is therefore flagged about 6 seconds later than usual.
- Squinting (bright sun, laughing hard) can look like closed eyes; held for
  1.5+ seconds it raises a false `DANGER`.
- Telling a held phone from a mounted one relies on movement: a phone held
  perfectly still for 4 seconds (e.g. resting on the steering wheel) is
  treated as mounted. A mounted phone gives one `WARNING` beep at the start
  of a drive before it is recognised. The passenger check only uses sideways
  distance from the driver's face, so a passenger leaning close counts.
- A normal webcam has no infrared. The low-light retry helps in dim light,
  but real night driving needs an infrared camera. With sunglasses on, closed
  eyes can't be detected at all (only a head drop or missing face is).
- Head-pose angles are relative to the position recorded during calibration;
  if the camera is moved, the driver must recalibrate.
- Emotion recognition from a single webcam frame is noisy. It is only used as
  a small extra weight, needs two matching readings (so it reacts about
  4 seconds late), and can never start an alarm on its own.
- Repeated short eye closures don't add up: the eye timer restarts whenever
  the eyes open, so many closures of just under 1.5 seconds raise no alert. A
  closure-over-time measure (PERCLOS) is planned.
- Looking down at a phone with only the eyes (head still straight) isn't
  detected; this needs gaze tracking from the iris landmarks.
- Anything that holds the mouth wide open for 1.5+ seconds (singing, a long
  laugh) counts as a yawn, and three of those within 5 minutes give a
  `Frequent yawning` warning.
- The app doesn't know whether the car is moving, so looking back while
  reversing or using the phone while parked raise the same alerts.
- Anyone can type another driver's name and use their profile.
- Thresholds come from reasoning and tests on real face photos; accuracy has
  not yet been measured on live driving video.
- This is an academic prototype. It is not a certified safety device and must
  not replace an alert, rested driver.

---

## Project status

**Done:** all detection and alert logic — seconds-based timers for every sign,
escalating and repeating alarms, per-driver calibration (eyes, mouth, head
angle), mounted and passenger phone filtering, driver face tracking, low-light
retry, sunglasses check with a spoken notice, frequent-yawning warning, driver-only emotion
reading, camera-loss handling and full event history.

**Next:**

1. Test with a live webcam.
2. Catch repeated short eye closures (PERCLOS).
3. Gaze tracking for eyes-only glances.
4. Record labelled test videos and measure accuracy; decide from the results
   whether a custom-trained phone model is worth it.
5. Design and build the SOS feature properly.

---

## Team

| Member | GitHub |
|---|---|
| Mridul Binjrajka | [@GHOSZTYY](https://github.com/GHOSZTYY) |
| Sarthak Khandelwal | [@sarthak-k08](https://github.com/sarthak-k08) |
| Samridhi Kumari | [@Samridhi-Kumari](https://github.com/Samridhi-Kumari) |
