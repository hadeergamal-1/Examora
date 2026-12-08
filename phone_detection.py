
from ultralytics import YOLO
import cv2
from pathlib import Path

# ==================================
# 1. Project directory
# ==================================
BASE_DIR = Path(__file__).resolve().parent

# ==================================
# 2. Model path
# ==================================
# General YOLOv8 model trained on COCO (118k real-life images, incl. images
# WITHOUT phones). It replaces best.pt, which was trained on only 70 close-up
# photos that ALL contained a phone, so it saw "phones" everywhere
# (e.g. 0.72 on the QR code of an ID card).
MODEL_PATH = BASE_DIR / "models" / "yolov8n.pt"

PHONE_CLASS_ID = 67      # "cell phone" in the COCO dataset
CONFIDENCE = 0.35        # COCO gives 0.00 on empty / ID-card images, so this is safe


class PhoneDetector:
    """
    Same logic as before, packed in a class so main.py can give it frames
    from ONE shared camera (Windows cannot stream one webcam to two programs).
    """

    def __init__(self):

        print("Model path:", MODEL_PATH)

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        print("Model file found successfully!")

        # ==================================
        # 3. Load YOLO model
        # ==================================
        self.model = YOLO(str(MODEL_PATH))

        print("Phone detection model loaded!")

    def detect(self, frame, draw_on=None):
        """
        Run YOLO on one BGR frame.
        draw_on: optional image to draw the boxes on (default: a copy of frame).
        Returns (annotated_frame, phone_found).
        """

        results = self.model.predict(
            source=frame,
            conf=CONFIDENCE,
            classes=[PHONE_CLASS_ID],   # ignore people, chairs, ... only phones
            imgsz=640,
            verbose=False
        )

        annotated_frame = results[0].plot(img=draw_on)
        phone_found = len(results[0].boxes) > 0

        return annotated_frame, phone_found


# ==================================
# Run this file alone (without main.py)
# ==================================
if __name__ == "__main__":

    detector = PhoneDetector()

    # ==================================
    # 4. Open webcam
    # ==================================
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    print("Webcam started. Press Q to exit.")

    # ==================================
    # 5. Phone detection
    # ==================================
    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Failed to read from webcam")
                break

            annotated_frame, _ = detector.detect(frame)

            cv2.imshow(
                "Safe Exam - Phone Detection",
                annotated_frame
            )

            # Press Q to stop
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("Phone detection stopped.")
