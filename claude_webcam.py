"""
webcam_recognition.py
=====================
AI-Based Exam Proctoring System - STUDENT FACE IDENTIFICATION MODULE ONLY.

What this module does
---------------------
1. Opens the webcam (mirrored "selfie" preview, raw frames used for AI).
2. Initial identity verification (ArcFace via DeepFace) against the registered photo.
3. Continuous lightweight face detection (OpenCV Haar cascade) during monitoring.
4. Periodic identity verification (default every 120 s) with NO key press.
5. Grace periods for "no face" and "multiple faces" before an incident is logged.
6. Fresh-frame retries on mismatch / failed capture.
7. CSV event log: exam_violations.csv

Architecture (why the preview never freezes and frames are never stale)
-----------------------------------------------------------------------
  MAIN THREAD                              WORKER THREAD (1 only)
  -----------                              ----------------------
  read frame -> detect faces (fast)        loads ArcFace once
  publish frame to FrameStore  ----------> asks FrameStore for frames
  draw overlay, show window                runs DeepFace.verify (slow)
  poll results queue          <----------  posts a VerificationOutcome

* The main thread NEVER calls DeepFace, so the preview stays responsive.
* The main thread keeps publishing new frames while the worker is busy, so a
  retry can wait for a frame captured AFTER the retry delay (never a reused one).
* The worker is a single thread with a one-slot job queue, so two verifications
  can never run at the same time.
* FrameStore is protected by a lock/condition; frames are copied on publish and
  never modified afterwards, so there are no race conditions on image data.

Scope: face identification only. No gaze, head pose, objects, audio, database,
or automatic exam termination.
"""

import csv
import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

# Reduce TensorFlow start-up noise (must be set before TensorFlow is imported).
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Run ArcFace on ONNX: uses ~/.deepface/weights/arcface_weights.onnx (already on disk),
# no TensorFlow / no .h5 download needed.
os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")

# DeepFace prints emoji; a Windows cp1252 console would crash with UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import cv2  # noqa: E402  (imported after the environment variables on purpose)

# =============================================================================
# CONFIGURATION  (edit these values; everything else can stay as it is)
# =============================================================================

# ---- Timing ------------------------------------------------------------------
VERIFICATION_INTERVAL = 120          # seconds between periodic identity checks
NO_FACE_GRACE_SECONDS = 5            # no face for this long -> log an incident
MULTIPLE_FACE_GRACE_SECONDS = 3      # >1 face for this long -> log an incident
MISMATCH_RETRIES = 2                 # extra attempts (fresh frames) after a mismatch
RETRY_DELAY_SECONDS = 2              # wait before each retry so the frame is new

# ---- Extra verification behaviour ----------------------------------------------
CONFIRMED_MISMATCHES_REQUIRED = 2    # genuine mismatches needed to confirm a mismatch
CAPTURE_TIMEOUT_SECONDS = 10         # max wait for a clear, single-face frame
LATEST_FRAME_MAX_AGE_SECONDS = 2.0   # "latest available" frame must be this recent
INITIAL_STABLE_SECONDS = 1.0         # face must be usable this long before initial check
INITIAL_RETRY_COOLDOWN_SECONDS = 5   # pause between failed initial verification rounds
MISMATCH_RECHECK_SECONDS = 30        # recheck sooner after a confirmed mismatch
UNAVAILABLE_RETRY_SECONDS = 15       # recheck sooner after an unavailable check
VERIFICATION_OVERDUE_LOG_SECONDS = 60  # log once if no usable face for this long when due
CLEAR_TOLERANCE_SECONDS = 0.7        # ignore detector flicker shorter than this

# ---- Recognition model --------------------------------------------------------
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "opencv"          # DeepFace detector; "retinaface"/"mediapipe" are
                                     # more robust but need extra packages
DISTANCE_METRIC = "cosine"

# ---- Camera -------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MAX_CONSECUTIVE_READ_FAILURES = 60   # ~ a few seconds of failed reads -> stop

# ---- Lightweight detection / image-quality thresholds ---------------------------
DETECTION_WIDTH = 480                # frames are shrunk to this width for detection
MIN_FACE_PIXELS = 60                 # smaller detections are ignored (likely noise)
MIN_USABLE_FACE_PIXELS = 110         # face must be at least this big to verify
MIN_BRIGHTNESS = 50                  # mean grey level of the face area (0-255)
MAX_BRIGHTNESS = 210
MIN_SHARPNESS = 20.0                 # Laplacian variance; lower = blurrier
QUALITY_ROI_SIZE = 160               # face crop size used for the sharpness test

# ---- Paths (relative to this file) ---------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
REFERENCE_PHOTO = BASE_DIR / "image" / "test_2.jpeg"   # registered student photo
LOG_FILE = BASE_DIR / "exam_violations.csv"

WINDOW_NAME = "Exam Proctoring - Student Identification (press Q to quit)"

# ---- Colours (BGR) -------------------------------------------------------------
GREEN = (60, 200, 60)
RED = (50, 50, 230)
ORANGE = (0, 150, 255)
YELLOW = (0, 220, 255)
BLUE = (255, 170, 0)
GRAY = (190, 190, 190)
WHITE = (255, 255, 255)

# =============================================================================
# DATA TYPES
# =============================================================================


class VerifyStatus(Enum):
    """Result of a verification. UNAVAILABLE is deliberately NOT a mismatch."""
    VERIFIED = "VERIFIED"        # ArcFace compared two faces and they match
    MISMATCH = "MISMATCH"        # ArcFace compared two faces and they differ
    UNAVAILABLE = "UNAVAILABLE"  # no comparison was completed (no face, error, ...)


class IdentityState(Enum):
    """What the UI shows for identity."""
    NOT_CHECKED = "NOT_CHECKED"
    IN_PROGRESS = "IN_PROGRESS"
    VERIFIED = "VERIFIED"
    MISMATCH = "MISMATCH"
    UNAVAILABLE = "UNAVAILABLE"


class Phase(Enum):
    INITIAL = "INITIAL"          # waiting for the first successful verification
    MONITORING = "MONITORING"    # exam monitoring is active


@dataclass
class FrameAnalysis:
    """Result of the lightweight per-frame face detection."""
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)  # x, y, w, h
    face_count: int = 0
    usable: bool = False         # exactly one face AND good enough image quality
    issue: Optional[str] = None  # why the frame is not usable (if a face is visible)


@dataclass
class CapturedFrame:
    image: object                # numpy BGR image (never modified after publishing)
    seq: int                     # increasing frame number
    timestamp: float             # time.monotonic() when captured


@dataclass
class AttemptRecord:
    number: int
    status: VerifyStatus
    reason_code: str             # "OK", "MISMATCH", "NO_USABLE_FRAME", ...
    detail: str


@dataclass
class VerificationOutcome:
    kind: str                    # "INITIAL" or "PERIODIC"
    status: VerifyStatus
    reason_code: str
    detail: str
    attempts: List[AttemptRecord] = field(default_factory=list)


# =============================================================================
# CSV EVENT LOGGER
# =============================================================================


class EventLogger:
    """
    Thread-safe CSV logger.

    Columns:
      timestamp            wall-clock time of the event
      event_type           e.g. NO_FACE_PERSISTENT, PERIODIC_VERIFICATION
      category             INFO | VERIFICATION | VIOLATION | TECHNICAL
      verification_result  VERIFIED / MISMATCH / UNAVAILABLE (verification rows only)
      details              free text

    Categories keep verification results, potential violations and technical
    problems clearly separated.
    """

    FIELDS = ["timestamp", "event_type", "category", "verification_result", "details"]

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        try:
            if not self.path.exists() or self.path.stat().st_size == 0:
                with open(self.path, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(self.FIELDS)
        except OSError as exc:
            print(f"[WARNING] Cannot create log file {self.path}: {exc}")

    def log(self, event_type: str, category: str, details: str = "",
            verification_result: str = "") -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = [timestamp, event_type, category, verification_result, details]
        with self._lock:
            try:
                with open(self.path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
            except OSError as exc:  # e.g. the CSV is open in Excel
                print(f"[WARNING] Could not write to {self.path.name}: {exc}")
        print(f"[{timestamp}] {category:<12} {event_type} {verification_result} {details}")


# =============================================================================
# HELPER: PERSISTENT CONDITION (grace period + no duplicate incidents)
# =============================================================================


class PersistentCondition:
    """
    Tracks a True/False condition over time.

    * "opened" is returned ONCE when the condition has been continuously true
      for `required_seconds`  -> log exactly one incident.
    * "closed" is returned once when an opened incident ends.
    * Short detector flicker (< clear_tolerance seconds of False) is ignored,
      so one lucky/unlucky frame cannot reset the timer or end an incident.
    """

    def __init__(self, required_seconds: float,
                 clear_tolerance: float = CLEAR_TOLERANCE_SECONDS):
        self.required = required_seconds
        self.tolerance = clear_tolerance
        self.reset()

    def reset(self) -> None:
        self.start: Optional[float] = None
        self.last_true: Optional[float] = None
        self.incident_open = False
        self.last_duration = 0.0

    @property
    def active(self) -> bool:
        """True while the condition is pending or an incident is open."""
        return self.start is not None

    def elapsed(self, now: float) -> float:
        return 0.0 if self.start is None else now - self.start

    def update(self, is_true: bool, now: float) -> Optional[str]:
        if is_true:
            self.last_true = now
            if self.start is None:
                self.start = now
            if not self.incident_open and now - self.start >= self.required:
                self.incident_open = True
                return "opened"
            return None

        # Condition is False in this frame.
        if self.start is not None and now - self.last_true >= self.tolerance:
            was_open = self.incident_open
            self.last_duration = self.last_true - self.start
            self.start = None
            self.last_true = None
            self.incident_open = False
            return "closed" if was_open else None
        return None


# =============================================================================
# FRAME STORE (shared between the main thread and the worker thread)
# =============================================================================


class FrameStore:
    """
    Holds the most recent USABLE frame (exactly one face, good quality).

    The main thread calls publish() for every camera frame.
    The worker calls get_recent_usable() or wait_for_usable().
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._seq = 0
        self._latest_usable: Optional[CapturedFrame] = None

    def publish(self, image, usable: bool) -> int:
        with self._cond:
            self._seq += 1
            if usable:
                # Copy so later changes to the camera buffer cannot affect it.
                self._latest_usable = CapturedFrame(image.copy(), self._seq, time.monotonic())
                self._cond.notify_all()
            return self._seq

    def get_recent_usable(self, max_age: float) -> Optional[CapturedFrame]:
        """Latest usable frame, but only if it is recent enough."""
        with self._cond:
            frame = self._latest_usable
            if frame is not None and time.monotonic() - frame.timestamp <= max_age:
                return frame
            return None

    def wait_for_usable(self, after: float, min_seq: int, timeout: float,
                        stop_event: threading.Event) -> Optional[CapturedFrame]:
        """
        Wait for a usable frame captured AFTER time `after` and with a sequence
        number greater than `min_seq` (i.e. a frame not used before).
        Returns None on timeout or when the application is stopping.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                frame = self._latest_usable
                if frame is not None and frame.timestamp >= after and frame.seq > min_seq:
                    return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0 or stop_event.is_set():
                    return None
                self._cond.wait(min(remaining, 0.2))


# =============================================================================
# LIGHTWEIGHT FACE DETECTION (runs on every frame in the main thread)
# =============================================================================

ISSUE_MESSAGES = {
    "TOO_DARK": "IMAGE TOO DARK - IMPROVE LIGHTING",
    "TOO_BRIGHT": "IMAGE TOO BRIGHT - REDUCE GLARE",
    "BLURRY": "IMAGE BLURRY - HOLD STILL / CLEAN LENS",
    "FACE_TOO_SMALL": "FACE TOO SMALL - MOVE CLOSER",
}


def _remove_overlapping_boxes(boxes):
    """Haar detectors can report the same face twice; keep the larger box."""
    kept = []
    for box in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        x, y, w, h = box
        duplicate = False
        for kx, ky, kw, kh in kept:
            ix = max(0, min(x + w, kx + kw) - max(x, kx))
            iy = max(0, min(y + h, ky + kh) - max(y, ky))
            if ix * iy > 0.5 * min(w * h, kw * kh):
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


def _check_face_quality(frame, box) -> Optional[str]:
    """Return an issue code if the single face is not good enough to verify."""
    x, y, w, h = box
    if min(w, h) < MIN_USABLE_FACE_PIXELS:
        return "FACE_TOO_SMALL"
    roi = frame[y:y + h, x:x + w]
    if roi.size == 0:
        return "FACE_TOO_SMALL"
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    if brightness < MIN_BRIGHTNESS:
        return "TOO_DARK"
    if brightness > MAX_BRIGHTNESS:
        return "TOO_BRIGHT"
    gray = cv2.resize(gray, (QUALITY_ROI_SIZE, QUALITY_ROI_SIZE))
    if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_SHARPNESS:
        return "BLURRY"
    return None


def analyze_frame(frame, cascade) -> FrameAnalysis:
    """Detect faces on a shrunken grey copy (cheap) and judge image quality."""
    height, width = frame.shape[:2]
    scale = DETECTION_WIDTH / width if width > DETECTION_WIDTH else 1.0
    small = cv2.resize(frame, (int(width * scale), int(height * scale))) if scale < 1.0 else frame
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

    min_size = max(24, int(MIN_FACE_PIXELS * scale))
    rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                     minSize=(min_size, min_size))

    boxes = []
    for (x, y, w, h) in rects:  # convert back to full-resolution coordinates
        x, y, w, h = int(x / scale), int(y / scale), int(w / scale), int(h / scale)
        x, y = max(0, x), max(0, y)
        w, h = min(w, width - x), min(h, height - y)
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    boxes = _remove_overlapping_boxes(boxes)

    analysis = FrameAnalysis(boxes=boxes, face_count=len(boxes))
    if analysis.face_count == 1:
        analysis.issue = _check_face_quality(frame, boxes[0])
        analysis.usable = analysis.issue is None
    return analysis


# =============================================================================
# VERIFICATION WORKER (the ONLY place where DeepFace/ArcFace is used)
# =============================================================================


class VerificationWorker(threading.Thread):
    """
    One background thread that:
      1. loads DeepFace/ArcFace and validates the registered photo,
      2. then waits for verification jobs (one at a time).
    """

    def __init__(self, frames: FrameStore, stop_event: threading.Event):
        super().__init__(daemon=True, name="VerificationWorker")
        self.frames = frames
        self.stop_event = stop_event
        self._jobs: "queue.Queue[str]" = queue.Queue(maxsize=1)
        self._results: "queue.Queue[VerificationOutcome]" = queue.Queue()
        self._lock = threading.Lock()
        self._busy = False
        self._state = "LOADING"      # LOADING -> READY or FAILED
        self._error = ""
        self._deepface = None

    # ---- thread-safe accessors used by the main thread ---------------------
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def error(self) -> str:
        with self._lock:
            return self._error

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def submit(self, kind: str) -> bool:
        """Start a job. Returns False if the model is not ready or a job is running."""
        with self._lock:
            if self._state != "READY" or self._busy:
                return False
            self._busy = True
        self._jobs.put_nowait(kind)
        return True

    def poll_result(self) -> Optional[VerificationOutcome]:
        try:
            return self._results.get_nowait()
        except queue.Empty:
            return None

    # ---- thread body ---------------------------------------------------------
    def run(self) -> None:
        if not self._load_model():
            return
        while not self.stop_event.is_set():
            try:
                kind = self._jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                outcome = self._run_job(kind)
            except Exception as exc:  # never let the worker die silently
                traceback.print_exc()
                outcome = VerificationOutcome(
                    kind, VerifyStatus.UNAVAILABLE, "TECHNICAL_ERROR",
                    f"Unexpected error in verification worker: {exc}")
            if outcome is not None:
                self._results.put(outcome)
            with self._lock:
                self._busy = False

    def _load_model(self) -> bool:
        """Import DeepFace, load ArcFace and make sure the reference photo is usable."""
        try:
            from deepface import DeepFace  # slow import, so done in the background
            self._deepface = DeepFace
            representations = DeepFace.represent(
                img_path=str(REFERENCE_PHOTO),
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=True,
            )
            if len(representations) != 1:
                raise ValueError(
                    f"Registered photo must contain exactly one face "
                    f"(found {len(representations)}).")
        except Exception as exc:
            traceback.print_exc()
            with self._lock:
                self._error = str(exc)
                self._state = "FAILED"
            return False
        with self._lock:
            self._state = "READY"
        return True

    # ---- verification logic ----------------------------------------------------
    def _run_job(self, kind: str) -> Optional[VerificationOutcome]:
        """
        Attempt 1 uses the latest usable frame. If it does not verify, each
        retry waits RETRY_DELAY_SECONDS and then uses a BRAND-NEW frame that has
        a higher sequence number than any frame used before.
        """
        total_attempts = 1 + MISMATCH_RETRIES
        records: List[AttemptRecord] = []
        last_seq = 0

        for i in range(total_attempts):
            if i > 0 and self.stop_event.wait(RETRY_DELAY_SECONDS):
                return None  # application is closing

            captured = None
            if i == 0:  # first attempt may use the latest available frame
                captured = self.frames.get_recent_usable(LATEST_FRAME_MAX_AGE_SECONDS)
            if captured is None:  # retries (and a stale first frame) wait for a new one
                captured = self.frames.wait_for_usable(
                    after=time.monotonic(), min_seq=last_seq,
                    timeout=CAPTURE_TIMEOUT_SECONDS, stop_event=self.stop_event)
            if captured is None:
                if self.stop_event.is_set():
                    return None
                records.append(AttemptRecord(
                    i + 1, VerifyStatus.UNAVAILABLE, "NO_USABLE_FRAME",
                    f"no clear single-face image within {CAPTURE_TIMEOUT_SECONDS}s"))
                break  # the student is away / lighting is bad: stop retrying now

            last_seq = captured.seq
            record = self._compare(captured.image, i + 1)
            records.append(record)
            if record.status is VerifyStatus.VERIFIED:
                break

        return self._decide(kind, records, total_attempts)

    def _compare(self, image, number: int) -> AttemptRecord:
        """One ArcFace comparison. Distinguishes MISMATCH from UNAVAILABLE."""
        try:
            result = self._deepface.verify(
                img1_path=str(REFERENCE_PHOTO),
                img2_path=image,                 # numpy BGR frame (NOT mirrored)
                model_name=MODEL_NAME,
                detector_backend=DETECTOR_BACKEND,
                distance_metric=DISTANCE_METRIC,
                enforce_detection=True,          # no face -> exception, never a fake result
                align=True,
            )
        except ValueError as exc:
            if "could not be detected" in str(exc).lower():
                return AttemptRecord(number, VerifyStatus.UNAVAILABLE, "NO_FACE_IN_IMAGE",
                                     "DeepFace found no face in the webcam image")
            return AttemptRecord(number, VerifyStatus.UNAVAILABLE, "TECHNICAL_ERROR", str(exc))
        except Exception as exc:
            return AttemptRecord(number, VerifyStatus.UNAVAILABLE, "TECHNICAL_ERROR",
                                 f"{type(exc).__name__}: {exc}")

        distance = result.get("distance")
        threshold = result.get("threshold")
        numbers = ""
        if distance is not None and threshold is not None:
            numbers = f"distance={distance:.3f}, threshold={threshold:.3f}"

        if bool(result.get("verified")):
            return AttemptRecord(number, VerifyStatus.VERIFIED, "OK", numbers)
        return AttemptRecord(number, VerifyStatus.MISMATCH, "MISMATCH", numbers)

    @staticmethod
    def _decide(kind: str, records: List[AttemptRecord], total_attempts: int) -> VerificationOutcome:
        """
        Combine attempts into one final result:
          * any VERIFIED attempt            -> VERIFIED
          * enough genuine MISMATCH results -> MISMATCH (confirmed)
          * anything else                   -> UNAVAILABLE (NOT a mismatch)
        """
        detail = " | ".join(f"#{r.number} {r.status.value}/{r.reason_code}: {r.detail}"
                            for r in records)
        if any(r.status is VerifyStatus.VERIFIED for r in records):
            return VerificationOutcome(kind, VerifyStatus.VERIFIED, "OK", detail, records)

        mismatches = sum(1 for r in records if r.status is VerifyStatus.MISMATCH)
        required = min(CONFIRMED_MISMATCHES_REQUIRED, total_attempts)
        if mismatches >= required:
            return VerificationOutcome(kind, VerifyStatus.MISMATCH, "MISMATCH_CONFIRMED",
                                       detail, records)

        reason = next((r.reason_code for r in reversed(records)
                       if r.status is VerifyStatus.UNAVAILABLE), "UNCONFIRMED")
        if mismatches:
            detail = f"Mismatch not confirmed ({mismatches}/{required} genuine). " + detail
        return VerificationOutcome(kind, VerifyStatus.UNAVAILABLE, reason, detail, records)


# =============================================================================
# DRAWING HELPERS
# =============================================================================


def draw_text(img, text: str, x: int, y: int, color, max_width: int,
              scale: float = 0.65, thickness: int = 2) -> None:
    """Readable text with a dark outline; font shrinks if the text is too wide."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    while scale > 0.3:
        (text_w, _), _ = cv2.getTextSize(text, font, scale, thickness)
        if text_w <= max_width:
            break
        scale -= 0.05
    cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


# =============================================================================
# MAIN APPLICATION
# =============================================================================


class ExamProctor:
    def __init__(self):
        self.logger = EventLogger(LOG_FILE)
        self.frames = FrameStore()
        self.stop_event = threading.Event()
        self.worker = VerificationWorker(self.frames, self.stop_event)
        self.cascade = None  # created in run()

        self.phase = Phase.INITIAL
        self.identity = IdentityState.NOT_CHECKED      # what the UI shows
        self.identity_before_check = IdentityState.NOT_CHECKED
        self.last_result: Optional[VerifyStatus] = None  # last COMPLETED result

        # Initial verification control
        self.usable_since: Optional[float] = None
        self.next_initial_attempt_at = 0.0

        # Monitoring control
        self.no_face = PersistentCondition(NO_FACE_GRACE_SECONDS)
        self.multi_face = PersistentCondition(MULTIPLE_FACE_GRACE_SECONDS)
        self.multi_face_max = 0
        self.next_verification_at = 0.0
        self.overdue_logged = False
        self.monitoring_started = False
        self.setup_error_logged = False
        # main.py sets this to True: close this window once identity is verified
        self.exit_when_verified = False

    # ------------------------------------------------------------------ setup
    def _check_prerequisites(self) -> bool:
        if not REFERENCE_PHOTO.exists():
            print(f"[ERROR] Registered photo not found: {REFERENCE_PHOTO}")
            print("        Check REFERENCE_PHOTO at the top of this file.")
            return False
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty():
            print("[ERROR] Could not load the OpenCV Haar cascade file.")
            return False
        return True

    @staticmethod
    def _open_camera():
        cap = None
        if os.name == "nt":  # DirectShow opens much faster on Windows
            cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep the camera queue short (best effort)
        return cap

    # --------------------------------------------------------------- main loop
    def run(self) -> None:
        if not self._check_prerequisites():
            return
        cap = self._open_camera()
        if cap is None:
            print(f"[ERROR] Cannot open webcam (index {CAMERA_INDEX}). "
                  "Close other apps using it or change CAMERA_INDEX.")
            self.logger.log("CAMERA_ERROR", "TECHNICAL", "Webcam could not be opened")
            return

        self.logger.log("SESSION_STARTED", "INFO", "Application started; waiting for initial verification")
        self.worker.start()
        stop_reason = "user pressed Q / closed window"
        failures = 0

        try:
            # Needs the GUI build "opencv-python" (NOT opencv-*-headless).
            # Create a normal resizable window before entering the camera loop.
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, 960, 720)

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                        stop_reason = "webcam stopped delivering frames"
                        self.logger.log("CAMERA_ERROR", "TECHNICAL", stop_reason)
                        break
                    time.sleep(0.03)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                        break
                    continue
                failures = 0

                now = time.monotonic()
                analysis = analyze_frame(frame, self.cascade)         # cheap
                self.frames.publish(frame, analysis.usable)           # for the worker

                self._process_worker_state_and_results(now)
                if self.phase is Phase.INITIAL:
                    self._update_initial(now, analysis)
                else:
                    self._update_monitoring(now, analysis)
                self._on_frame(frame, analysis, now)                  # hook for main.py
                if self.exit_when_verified and self.phase is Phase.MONITORING:
                    stop_reason = "identity verified; starting eye tracking + phone detection"
                    break

                cv2.imshow(WINDOW_NAME, self._render(frame, analysis, now))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                try:  # window closed with the X button
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
        except KeyboardInterrupt:
            stop_reason = "keyboard interrupt"
        except Exception as exc:
            stop_reason = f"crashed: {type(exc).__name__}: {exc}"
            self.logger.log("APPLICATION_ERROR", "TECHNICAL", stop_reason)
            raise
        finally:
            self.stop_event.set()
            self.worker.join(timeout=3)   # daemon thread: it cannot block exit anyway
            cap.release()
            # Safe cleanup: do not hide the original error if the window
            # was never created or Windows has already closed it.
            try:
                cv2.destroyWindow(WINDOW_NAME)
                cv2.destroyAllWindows()
            except cv2.error:
                pass
            self.logger.log("MONITORING_STOPPED", "INFO",
                            f"{stop_reason}; phase at exit: {self.phase.value}")

    # ------------------------------------------------------ worker interaction
    def _process_worker_state_and_results(self, now: float) -> None:
        if self.worker.state == "FAILED" and not self.setup_error_logged:
            self.setup_error_logged = True
            self.logger.log("SETUP_ERROR", "TECHNICAL",
                            f"DeepFace/reference photo problem: {self.worker.error}")
        outcome = self.worker.poll_result()
        while outcome is not None:
            self._handle_outcome(outcome, now)
            outcome = self.worker.poll_result()

    def _handle_outcome(self, outcome: VerificationOutcome, now: float) -> None:
        status = outcome.status
        previous = self.last_result
        self.last_result = status
        self.identity = IdentityState[status.value]

        # 1) Always log the verification result itself (category VERIFICATION).
        event = "INITIAL_VERIFICATION" if outcome.kind == "INITIAL" else "PERIODIC_VERIFICATION"
        self.logger.log(event, "VERIFICATION", outcome.detail, status.value)

        # 2) Log a violation / technical row only when the state CHANGES, so a
        #    continuing problem is not logged as a new incident every time.
        if status is VerifyStatus.MISMATCH and previous is not VerifyStatus.MISMATCH:
            self.logger.log("IDENTITY_MISMATCH_CONFIRMED", "VIOLATION",
                            f"Confirmed after {len(outcome.attempts)} attempt(s) with fresh frames",
                            status.value)
        elif status is VerifyStatus.UNAVAILABLE and previous is not VerifyStatus.UNAVAILABLE:
            self.logger.log("IDENTITY_CHECK_UNAVAILABLE", "TECHNICAL",
                            f"Reason: {outcome.reason_code}. Not a mismatch.", status.value)

        # 3) Decide what happens next.
        if outcome.kind == "INITIAL":
            if status is VerifyStatus.VERIFIED:
                self._start_monitoring(now)
            else:
                self.next_initial_attempt_at = now + INITIAL_RETRY_COOLDOWN_SECONDS
        else:
            self.overdue_logged = False
            if status is VerifyStatus.VERIFIED:
                self.next_verification_at = now + VERIFICATION_INTERVAL
            elif status is VerifyStatus.MISMATCH:
                self.next_verification_at = now + min(MISMATCH_RECHECK_SECONDS, VERIFICATION_INTERVAL)
            else:
                self.next_verification_at = now + min(UNAVAILABLE_RETRY_SECONDS, VERIFICATION_INTERVAL)

    def _start_monitoring(self, now: float) -> None:
        self.phase = Phase.MONITORING
        self.monitoring_started = True
        self.no_face.reset()
        self.multi_face.reset()
        self.multi_face_max = 0
        self.next_verification_at = now + VERIFICATION_INTERVAL
        self.logger.log("MONITORING_STARTED", "INFO",
                        f"Identity verified; periodic check every {VERIFICATION_INTERVAL}s")

    # ----------------------------------------------------- phase: initial check
    def _update_initial(self, now: float, analysis: FrameAnalysis) -> None:
        if self.worker.state != "READY":
            return
        # The face must be usable for a short moment (avoids grabbing a blink/motion frame).
        if analysis.usable:
            if self.usable_since is None:
                self.usable_since = now
        else:
            self.usable_since = None

        ready_to_start = (
            self.identity is not IdentityState.IN_PROGRESS
            and not self.worker.busy
            and self.usable_since is not None
            and now - self.usable_since >= INITIAL_STABLE_SECONDS
            and now >= self.next_initial_attempt_at
        )
        if ready_to_start and self.worker.submit("INITIAL"):
            self.identity_before_check = self.identity
            self.identity = IdentityState.IN_PROGRESS

    # --------------------------------------------------- phase: monitoring
    def _update_monitoring(self, now: float, analysis: FrameAnalysis) -> None:
        self._update_face_incidents(now, analysis.face_count)

        due = now >= self.next_verification_at
        if not due or self.worker.busy or self.identity is IdentityState.IN_PROGRESS:
            return

        if analysis.usable:
            # Start immediately; the worker uses the latest frame, then fresh ones for retries.
            if self.worker.submit("PERIODIC"):
                self.identity_before_check = self.identity
                self.identity = IdentityState.IN_PROGRESS
        else:
            # The student is looking away, absent, or the image is poor. Wait quietly for
            # a natural clear view (no prompt, no incident) - but never fail silently.
            overdue = now - self.next_verification_at
            if overdue >= VERIFICATION_OVERDUE_LOG_SECONDS and not self.overdue_logged:
                self.overdue_logged = True
                self.logger.log("VERIFICATION_DELAYED", "TECHNICAL",
                                f"No clear single-face image for {overdue:.0f}s since check was due")

    def _update_face_incidents(self, now: float, face_count: int) -> None:
        # ---- No face --------------------------------------------------------
        event = self.no_face.update(face_count == 0, now)
        if event == "opened":
            self.logger.log("NO_FACE_PERSISTENT", "VIOLATION",
                            f"No face detected for at least {NO_FACE_GRACE_SECONDS}s")
        elif event == "closed":
            self.logger.log("FACE_RETURNED", "INFO",
                            f"Face reappeared after about {self.no_face.last_duration:.1f}s")

        # ---- Multiple faces -------------------------------------------------
        if face_count > 1:
            self.multi_face_max = max(self.multi_face_max, face_count)
        event = self.multi_face.update(face_count > 1, now)
        if event == "opened":
            self.logger.log("MULTIPLE_FACES_PERSISTENT", "VIOLATION",
                            f"{face_count} faces visible for at least {MULTIPLE_FACE_GRACE_SECONDS}s")
        elif event == "closed":
            self.logger.log("MULTIPLE_FACES_CLEARED", "INFO",
                            f"Back to one face after about {self.multi_face.last_duration:.1f}s "
                            f"(max faces seen: {self.multi_face_max})")
        if not self.multi_face.active and face_count <= 1:
            self.multi_face_max = 0

    # ------------------------------------------------------------------ drawing
    def _main_status(self, now: float, analysis: FrameAnalysis):
        """Return (text, colour) for the first status line."""
        if self.worker.state == "LOADING":
            return "LOADING AI MODEL... PLEASE WAIT", YELLOW
        if self.worker.state == "FAILED":
            return f"SETUP ERROR: {self.worker.error}"[:90], RED

        if self.phase is Phase.INITIAL:
            if self.identity is IdentityState.IN_PROGRESS:
                return "VERIFYING IDENTITY... PLEASE FACE THE CAMERA", BLUE
            if analysis.face_count == 0:
                return "NO FACE DETECTED - PLEASE FACE THE CAMERA", YELLOW
            if analysis.face_count > 1:
                return "MULTIPLE FACES DETECTED - ONLY THE STUDENT MAY BE VISIBLE", ORANGE
            if analysis.issue:
                return ISSUE_MESSAGES.get(analysis.issue, "IMAGE QUALITY TOO LOW"), ORANGE
            if now < self.next_initial_attempt_at:
                return "RETRYING SHORTLY - KEEP FACING THE CAMERA", YELLOW
            return "HOLD STILL - PREPARING VERIFICATION", YELLOW

        # Monitoring phase
        if self.no_face.incident_open:
            return "NO FACE DETECTED - INCIDENT RECORDED", RED
        if self.no_face.active:
            return (f"NO FACE DETECTED - WAITING {self.no_face.elapsed(now):.0f}s"
                    f" / {NO_FACE_GRACE_SECONDS}s"), YELLOW
        if self.multi_face.incident_open:
            return "MULTIPLE FACES DETECTED - INCIDENT RECORDED", RED
        if self.multi_face.active:
            return (f"MULTIPLE FACES DETECTED ({self.multi_face.elapsed(now):.0f}s"
                    f" / {MULTIPLE_FACE_GRACE_SECONDS}s)"), ORANGE
        return "MONITORING ACTIVE", GREEN

    def _identity_status(self):
        """Return (text, colour) for the identity line."""
        state = self.identity
        if state is IdentityState.IN_PROGRESS:
            previous = self.identity_before_check
            suffix = "" if previous is IdentityState.NOT_CHECKED else f" (previous: {previous.value})"
            return "IDENTITY CHECK IN PROGRESS..." + suffix, BLUE
        if state is IdentityState.VERIFIED:
            return "IDENTITY VERIFIED", GREEN
        if state is IdentityState.MISMATCH:
            return "IDENTITY MISMATCH", RED
        if state is IdentityState.UNAVAILABLE:
            return "IDENTITY CHECK UNAVAILABLE", ORANGE
        return "IDENTITY NOT VERIFIED YET", GRAY

    def _info_line(self, now: float, analysis: FrameAnalysis) -> str:
        text = f"Faces: {analysis.face_count}"
        if self.phase is Phase.MONITORING:
            if self.identity is IdentityState.IN_PROGRESS:
                text += " | Identity check running"
            else:
                remaining = self.next_verification_at - now
                if remaining > 0:
                    text += f" | Next identity check in {int(remaining)}s"
                else:
                    text += " | Identity check due - waiting for a clear view"
        return text

    def _render(self, frame, analysis: FrameAnalysis, now: float):
        display = cv2.flip(frame, 1)                 # mirrored preview ONLY
        height, width = display.shape[:2]

        # Boxes were found on the unmirrored frame -> mirror the x coordinate.
        box_color = GREEN if analysis.face_count == 1 else RED
        for (x, y, w, h) in analysis.boxes:
            mirrored_x = width - (x + w)
            cv2.rectangle(display, (mirrored_x, y), (mirrored_x + w, y + h), box_color, 2)

        # Semi-transparent status panel
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (width, 92), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, display, 0.45, 0, display)

        main_text, main_color = self._main_status(now, analysis)
        identity_text, identity_color = self._identity_status()
        max_w = width - 20
        draw_text(display, main_text, 10, 28, main_color, max_w, 0.7)
        draw_text(display, identity_text, 10, 56, identity_color, max_w, 0.7)
        draw_text(display, self._info_line(now, analysis), 10, 82, WHITE, max_w, 0.55, 1)
        draw_text(display, "Press Q to quit", 10, height - 12, WHITE, max_w, 0.5, 1)
        self._draw_extra(display, now)                       # hook for main.py
        return display

    # ------------------------------------------------- hooks for extra modules
    def _on_frame(self, frame, analysis: FrameAnalysis, now: float) -> None:
        """Called once per camera frame (raw, unmirrored). Override in subclasses."""

    def _draw_extra(self, display, now: float) -> None:
        """Draw extra overlays on the mirrored preview. Override in subclasses."""


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    ExamProctor().run()
    