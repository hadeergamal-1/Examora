# EXAMORA – AI-Based Exam Proctoring System

EXAMORA watches a student through the webcam during an online exam. It first
confirms that the right student is sitting in front of the camera, then
monitors the exam for suspicious behaviour and writes every event to a CSV log.

## Main features

- **Identity verification** – compares the live webcam face with the student's
  registered photo using ArcFace (DeepFace). Monitoring starts only if the
  identity is verified.
- **Eye / head tracking** – MediaPipe face landmarks estimate head pose; looking
  away from the screen for 5 seconds is logged as a violation.
- **Phone detection** – a YOLOv8 model (COCO class "cell phone") detects mobile
  phones in the frame; a phone visible for 1.5 s is logged as a violation.
- **Single shared camera** – the webcam is opened once and every frame is sent
  to both the eye tracker and the phone detector.
- **Event log** – all events (verification, violations, start/stop) are saved to
  `exam_violations.csv`.

## Technologies used

| Purpose               | Library                          |
|-----------------------|----------------------------------|
| Language              | Python 3.12                      |
| Webcam & drawing      | OpenCV (`opencv-contrib-python`) |
| Face recognition      | DeepFace (ArcFace, ONNX Runtime) |
| Face landmarks        | MediaPipe                        |
| Object detection      | Ultralytics YOLOv8 (PyTorch)     |
| Math                  | NumPy                            |

## Installation (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/<OWNER>/examora.git
cd examora

# 2. Create and activate a virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install the dependencies
pip install -r requirements.txt
```

> If PowerShell blocks `Activate.ps1`, run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

4. **Add your reference photo**: save a clear photo of your face as
   `image/test_2.jpeg` (see [image/README.md](image/README.md)). Photos are
   never uploaded to GitHub.

The first run downloads the ArcFace weights (~130 MB) into
`C:\Users\<you>\.deepface\weights\` automatically.

## How to run

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

1. A window opens and verifies your identity.
2. After verification, the exam-monitoring window starts (eye tracking + phone detection).
3. Press **Q** to end the exam. Events are written to `exam_violations.csv`.

Each module can also be run alone for testing:

```powershell
python claude_webcam.py      # identity verification only
python eye_tracking.py       # eye / head tracking only
python phone_detection.py    # phone detection only
```

## Project structure

```
examora/
├── main.py                 # entry point: identity check, then exam monitoring
├── claude_webcam.py        # identity verification (DeepFace/ArcFace) + event logger
├── eye_tracking.py         # head-pose / looking-away detection (MediaPipe)
├── phone_detection.py      # mobile-phone detection (YOLOv8)
├── main_old_backup.py      # old backup (empty)
├── models/
│   ├── face_landmarker.task  # MediaPipe face landmark model
│   ├── yolov8n.pt            # YOLOv8 COCO model (used for phone detection)
│   └── best.pt               # older custom phone model (no longer used)
├── image/                  # your reference photo goes here (not in Git)
├── requirements.txt        # Python dependencies
└── README.md
```

Files that are **not** in the repository (see `.gitignore`): the virtual
environment, `__pycache__`, `.env` files, personal photos, and the CSV logs.
