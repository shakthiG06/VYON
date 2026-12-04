
import cv2
import mediapipe as mp
import time
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "assets" / "hand_landmarker.task"

# Hand skeleton connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def start_hand_tracking():

    if not MODEL_PATH.exists():
        print("Hand tracking model not found!")
        print("Save hand_landmarker.task inside the assets folder.")
        return

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Webcam not detected!")
        return

    print("VYON Hand Tracking Started!")
    print("Press Q to quit.")

    try:
        with HandLandmarker.create_from_options(options) as landmarker:

            start_time = time.perf_counter()

            while True:
                success, frame = cap.read()

                if not success:
                    print("Unable to capture webcam frame.")
                    break

                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                results = landmarker.detect_for_video(
                    mp_image, timestamp_ms
                )

                height, width, _ = frame.shape

                if results.hand_landmarks:

                    for hand in results.hand_landmarks:

                        points = []

                        for landmark in hand:
                            x = int(landmark.x * width)
                            y = int(landmark.y * height)
                            points.append((x, y))

                        # Draw hand connections
                        for start, end in CONNECTIONS:
                            cv2.line(
                                frame,
                                points[start],
                                points[end],
                                (0, 255, 0),
                                3
                            )

                        # Draw landmark points
                        for point in points:
                            cv2.circle(
                                frame,
                                point,
                                5,
                                (0, 0, 255),
                                -1
                            )

                    cv2.putText(
                        frame,
                        "HAND DETECTED",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                else:
                    cv2.putText(
                        frame,
                        "Show your hand",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2
                    )

                cv2.imshow("VYON - Hand Tracking", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    start_hand_tracking()
