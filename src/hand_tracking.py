
import cv2
import mediapipe as mp
import time
import math
from pathlib import Path

from portal import draw_portal
from invisibility import InvisibilityEffect


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "assets" / "hand_landmarker.task"

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_hand(frame, landmarks):
    height, width, _ = frame.shape
    points = []

    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    for start, end in CONNECTIONS:
        cv2.line(frame, points[start], points[end], (255, 255, 255), 2)

    for point in points:
        cv2.circle(frame, point, 4, (0, 255, 0), -1)

    palm_points = [points[i] for i in [0, 5, 9, 13, 17]]

    center_x = int(sum(p[0] for p in palm_points) / len(palm_points))
    center_y = int(sum(p[1] for p in palm_points) / len(palm_points))

    radius = max(35, int(math.dist(points[5], points[17]) * 0.9))

    return (center_x, center_y), radius


def start_hand_tracking():

    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return

    base_options = mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7
    )

    effect = InvisibilityEffect()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open webcam")
        return

    start_time = time.perf_counter()
    background_captured = False

    print("VYON started!")
    print("Press B to capture background")
    print("Press R to reset background")
    print("Press Q to quit")

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                print("Camera frame unavailable")
                break

            frame = cv2.flip(frame, 1)

            elapsed = time.perf_counter() - start_time

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(elapsed * 1000)

            result = detector.detect_for_video(mp_image, timestamp_ms)

            portals = []

            if result.hand_landmarks:
                for hand_index, hand_landmarks in enumerate(result.hand_landmarks):

                    center, radius = draw_hand(frame, hand_landmarks)
                    portals.append((center, radius, hand_index))

            # Apply invisibility inside each portal
            if background_captured:
                for center, radius, hand_index in portals:
                    effect_frame = effect.apply_invisibility(
                        frame, center, radius
                    )
                    frame = effect_frame

            # Draw portals after background replacement
            for center, radius, hand_index in portals:
                draw_portal(
                    frame,
                    center,
                    radius,
                    elapsed,
                    hand_index
                )

            status = (
                "BACKGROUND: READY"
                if background_captured
                else "PRESS B TO CAPTURE BACKGROUND"
            )

            cv2.putText(
                frame,
                status,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"PORTALS ACTIVE: {len(portals)}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.imshow("VYON - Invisibility Portal", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('b'):
                ret, clean_frame = cap.read()

                if ret:
                    clean_frame = cv2.flip(clean_frame, 1)
                    effect.capture_background(clean_frame)
                    background_captured = True

            elif key == ord('r'):
                effect.background = None
                background_captured = False
                print("Background reset. Press B to capture again.")

            elif key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_hand_tracking()
