
import cv2
import mediapipe as mp
import time
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "assets" / "hand_landmarker.task"


def distance(point1, point2):
    return math.sqrt(
        (point1.x - point2.x) ** 2 +
        (point1.y - point2.y) ** 2
    )


def recognize_gesture(hand):
    # Check four fingers: index, middle, ring, pinky
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    extended_fingers = []

    for tip, pip in zip(finger_tips, finger_pips):
        extended_fingers.append(
            hand[tip].y < hand[pip].y
        )

    # Check thumb extension using distance from wrist
    thumb_extended = (
        distance(hand[4], hand[0]) >
        distance(hand[3], hand[0])
    )

    all_extended = all(extended_fingers) and thumb_extended
    all_folded = not any(extended_fingers) and not thumb_extended

    if all_extended:
        return "OPEN PALM"

    if all_folded:
        return "CLOSED FIST"

    return "UNKNOWN GESTURE"


def start_gesture_recognition():

    if not MODEL_PATH.exists():
        print("Model file missing:", MODEL_PATH)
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

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]

    start_time = time.perf_counter()

    try:
        with HandLandmarker.create_from_options(options) as landmarker:

            while True:
                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp = int(
                    (time.perf_counter() - start_time) * 1000
                )

                results = landmarker.detect_for_video(
                    mp_image, timestamp
                )

                height, width, _ = frame.shape

                if results.hand_landmarks:

                    for hand in results.hand_landmarks:

                        points = []

                        for landmark in hand:
                            x = int(landmark.x * width)
                            y = int(landmark.y * height)
                            points.append((x, y))

                        for start, end in connections:
                            cv2.line(
                                frame,
                                points[start],
                                points[end],
                                (0, 255, 0),
                                2
                            )

                        for point in points:
                            cv2.circle(
                                frame, point, 4, (0, 0, 255), -1
                            )

                        gesture = recognize_gesture(hand)

                        color = (
                            (0, 255, 0)
                            if gesture == "OPEN PALM"
                            else (0, 0, 255)
                            if gesture == "CLOSED FIST"
                            else (0, 255, 255)
                        )

                        cv2.putText(
                            frame,
                            gesture,
                            (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            color,
                            2
                        )

                else:
                    cv2.putText(
                        frame,
                        "Show your hand",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 255, 255),
                        2
                    )

                cv2.imshow("VYON - Gesture Recognition", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    start_gesture_recognition()
S