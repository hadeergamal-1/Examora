
import cv2
import mediapipe as mp
import numpy as np
import time
import os

# =====================================
# 1. Initialize MediaPipe
# =====================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# =====================================
# 2. Get Correct Model Path
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(
    BASE_DIR,
    "models",
    "face_landmarker.task"
)

WARNING_TIME = 5

YAW_LIMIT = 20
PITCH_LIMIT = 15

CALIBRATION_TIME = 3

# 3D Face Model
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1)
], dtype=np.float64)

# Selected facial landmarks
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


class EyeTracker:
    """
    Same logic as before, packed in a class so main.py can give it frames
    from ONE shared camera (Windows cannot stream one webcam to two programs).
    """

    def __init__(self):

        print("Looking for model at:", model_path)

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model not found at: {model_path}"
            )

        print("Model found successfully!")

        # =====================================
        # 3. Configure FaceLandmarker
        # =====================================

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.face_landmarker = FaceLandmarker.create_from_options(options)

        print("FaceLandmarker initialized successfully!")

        self.away_start_time = None
        self.start_time = time.monotonic()
        self.last_timestamp = -1

        # Calibration variables
        self.calibrated = False
        self.calibration_start = None

        self.yaw_samples = []
        self.pitch_samples = []

        self.reference_yaw = 0
        self.reference_pitch = 0

    def process(self, frame):
        """
        Analyse one BGR frame and draw the eye-tracking text on it.
        Returns True while "WARNING! LOOK AT SCREEN!" is shown.
        """

        height, width, _ = frame.shape

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Create MediaPipe Image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Timestamp in milliseconds (must always increase)
        timestamp = max(
            int((time.monotonic() - self.start_time) * 1000),
            self.last_timestamp + 1
        )
        self.last_timestamp = timestamp

        # Detect face
        results = self.face_landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        looking_away = False

        if results.face_landmarks:

            face = results.face_landmarks[0]

            image_points = []

            for idx in LANDMARK_IDS:

                point = face[idx]

                x = int(point.x * width)
                y = int(point.y * height)

                image_points.append((x, y))

            image_points = np.array(
                image_points,
                dtype=np.float64
            )

            # Camera Matrix
            focal_length = width

            center = (
                width / 2,
                height / 2
            )

            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)

            distortion = np.zeros((4, 1))

            # Estimate Head Pose
            success, rotation_vector, translation_vector = cv2.solvePnP(
                MODEL_POINTS,
                image_points,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:

                rotation_matrix, _ = cv2.Rodrigues(
                    rotation_vector
                )

                angles = cv2.RQDecomp3x3(
                    rotation_matrix
                )[0]

                pitch = angles[0]
                yaw = angles[1]

                # =====================================
                # 6. Calibration
                # =====================================

                if not self.calibrated:

                    if self.calibration_start is None:
                        self.calibration_start = time.monotonic()

                    self.yaw_samples.append(yaw)
                    self.pitch_samples.append(pitch)

                    elapsed_calibration = (
                        time.monotonic() - self.calibration_start
                    )

                    remaining = max(
                        0,
                        CALIBRATION_TIME - elapsed_calibration
                    )

                    cv2.putText(
                        frame,
                        f"Calibrating: {remaining:.1f}s",
                        (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 165, 255),
                        2
                    )

                    if elapsed_calibration >= CALIBRATION_TIME:

                        self.reference_yaw = np.median(self.yaw_samples)
                        self.reference_pitch = np.median(self.pitch_samples)

                        self.calibrated = True

                        print("Calibration completed!")
                        print("Reference Yaw:", self.reference_yaw)
                        print("Reference Pitch:", self.reference_pitch)

                else:

                    # Compare with normal head position.
                    # (difference is wrapped to -180..180 so 179 vs -179 = 2 degrees)
                    yaw_difference = abs(
                        (yaw - self.reference_yaw + 180) % 360 - 180
                    )

                    pitch_difference = abs(
                        (pitch - self.reference_pitch + 180) % 360 - 180
                    )

                    if (
                        yaw_difference > YAW_LIMIT
                        or pitch_difference > PITCH_LIMIT
                    ):
                        looking_away = True

                    cv2.putText(
                        frame,
                        f"Yaw: {yaw:.1f} Pitch: {pitch:.1f}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Yaw diff: {yaw_difference:.1f}",
                        (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                # Draw facial landmarks
                for point in image_points:

                    cv2.circle(
                        frame,
                        tuple(point.astype(int)),
                        3,
                        (0, 255, 0),
                        -1
                    )

            else:
                looking_away = True

        else:
            looking_away = True

        # =====================================
        # 7. Warning Timer
        # =====================================

        warning = False

        if not self.calibrated:

            self.away_start_time = None

        elif looking_away:

            if self.away_start_time is None:
                self.away_start_time = time.monotonic()

            elapsed = (
                time.monotonic() - self.away_start_time
            )

            if elapsed >= WARNING_TIME:

                warning = True

                cv2.putText(
                    frame,
                    "WARNING! LOOK AT SCREEN!",
                    (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            else:

                remaining = WARNING_TIME - elapsed

                cv2.putText(
                    frame,
                    f"Looking away: {remaining:.1f}s",
                    (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 165, 255),
                    2
                )

        else:

            self.away_start_time = None

            cv2.putText(
                frame,
                "Looking at screen",
                (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        return warning

    def close(self):
        self.face_landmarker.close()


# =====================================
# Run this file alone (without main.py)
# =====================================

if __name__ == "__main__":

    tracker = EyeTracker()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        tracker.close()
        raise RuntimeError("Cannot open camera")

    print("Camera started successfully!")

    try:

        while camera.isOpened():

            success, frame = camera.read()

            if not success:
                print("Camera error")
                break

            tracker.process(frame)

            cv2.imshow(
                "Safe Exam Monitoring",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord('x'):
                break

    finally:

        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
