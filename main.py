"""
main.py - EXAMORA
=================
Links the existing modules together:

  Step 1: claude_webcam.py   -> verify the student's identity
  Step 2: eye_tracking.py    -> watch where the student is looking   } together, until
          phone_detection.py -> watch for a mobile phone             } the exam ends (Q)

Step 2 starts ONLY if the identity in step 1 was verified.
The camera is opened ONCE in step 2 and every frame goes to both modules
(Windows cannot stream the same webcam to two programs at the same time).
All events are written to exam_violations.csv.

Run:  python main.py
"""

import time

import cv2

import claude_webcam
from claude_webcam import PersistentCondition
from eye_tracking import EyeTracker
from phone_detection import PhoneDetector

WINDOW_NAME = "EXAMORA - Exam Monitoring (press Q to end)"
PHONE_GRACE_SECONDS = 1.5      # phone must be visible this long before it is logged


# =============================================================================
# STEP 1 - IDENTITY (claude_webcam.py)
# =============================================================================

def verify_identity() -> bool:
    """Run claude_webcam until the student is verified (or Q is pressed)."""
    proctor = claude_webcam.ExamProctor()
    proctor.exit_when_verified = True          # close its window right after verification
    proctor.run()
    return proctor.phase is claude_webcam.Phase.MONITORING


# =============================================================================
# STEP 2 - EYE TRACKING + PHONE DETECTION (one camera, both modules)
# =============================================================================

def monitor_exam(logger: claude_webcam.EventLogger) -> None:
    eye_tracker = EyeTracker()
    phone_detector = PhoneDetector()

    camera = claude_webcam.ExamProctor._open_camera()
    if camera is None:
        eye_tracker.close()
        raise RuntimeError("Cannot open webcam")

    logger.log("EXAM_MONITORING_STARTED", "INFO", "Eye tracking + phone detection running")

    eye_warning_before = False
    phone_seen = PersistentCondition(PHONE_GRACE_SECONDS, clear_tolerance=1.0)
    failures = 0

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 60:
                    logger.log("CAMERA_ERROR", "TECHNICAL", "Webcam stopped delivering frames")
                    break
                continue
            failures = 0
            now = time.monotonic()
            clean_frame = frame.copy()          # YOLO sees the image without any text

            # ---- eye tracking (draws its text on `frame`) -------------------------
            eye_warning = eye_tracker.process(frame)
            if eye_warning and not eye_warning_before:
                logger.log("LOOKING_AWAY", "VIOLATION",
                           "Student looked away from the screen for 5 seconds")
            elif eye_warning_before and not eye_warning:
                logger.log("LOOKING_AT_SCREEN_AGAIN", "INFO", "Student looked back at the screen")
            eye_warning_before = eye_warning

            # ---- phone detection (draws its boxes on top of the eye-tracking frame) ----
            display, phone_found = phone_detector.detect(clean_frame, draw_on=frame)
            event = phone_seen.update(phone_found, now)
            if event == "opened":
                logger.log("PHONE_DETECTED", "VIOLATION",
                           f"Mobile phone visible for at least {PHONE_GRACE_SECONDS}s")
            elif event == "closed":
                logger.log("PHONE_CLEARED", "INFO", "Phone no longer visible")

            if phone_seen.active:
                cv2.putText(display, "WARNING! MOBILE PHONE DETECTED!", (30, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(display, "Press Q to end the exam", (10, display.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow(WINDOW_NAME, display)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break                           # window closed with X
    finally:
        camera.release()
        eye_tracker.close()
        cv2.destroyAllWindows()
        logger.log("EXAM_MONITORING_STOPPED", "INFO", "Exam monitoring ended")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    print("=" * 50)
    print("EXAMORA - Step 1: verifying student identity...")
    print("=" * 50)

    if not verify_identity():
        print("\nIdentity NOT verified -> exam monitoring will not start.")
        return

    print("\n" + "=" * 50)
    print("Identity verified - Step 2: eye tracking + phone detection")
    print("=" * 50)
    monitor_exam(claude_webcam.EventLogger(claude_webcam.LOG_FILE))
    print("\nExam monitoring finished.")


if __name__ == "__main__":
    main()
