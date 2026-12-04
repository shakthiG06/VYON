
import cv2
import mediapipe as mp
import time
import math
from pathlib import Path

from portal import draw_portal
from invisibility import InvisibilityEffect


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "assets" / "hand_landmarker.task"


# --------------------------------------------------
# HAND CONNECTIONS
# --------------------------------------------------

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# --------------------------------------------------
# GET HAND POSITION AND PORTAL SIZE
# --------------------------------------------------

def get_hand_data(frame, landmarks):

    height, width = frame.shape[:2]

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    # Calculate palm center
    palm_points = [
        points[i] for i in [0, 5, 9, 13, 17]
    ]

    center_x = int(
        sum(point[0] for point in palm_points) / len(palm_points)
    )

    center_y = int(
        sum(point[1] for point in palm_points) / len(palm_points)
    )

    # Calculate portal radius
    hand_width = math.dist(
        points[5],
        points[17]
    )

    radius = max(
        60,
        int(hand_width * 1.5)
    )

    return (center_x, center_y), radius, points


# --------------------------------------------------
# OPTIONAL HAND LANDMARK DISPLAY
# --------------------------------------------------

def draw_hand_landmarks(frame, points):

    for start, end in CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (255, 255, 255),
            2
        )

    for point in points:

        cv2.circle(
            frame,
            point,
            4,
            (0, 255, 0),
            -1
        )


# --------------------------------------------------
# MAIN HAND TRACKING FUNCTION
# --------------------------------------------------

def start_hand_tracking():

    if not MODEL_PATH.exists():

        print(f"Model not found: {MODEL_PATH}")
        return

    # MediaPipe model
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

    # Invisibility effect
    effect = InvisibilityEffect()

    # Webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("Cannot open webcam")
        return

    start_time = time.perf_counter()
    background_captured = False

    print("\n========== VYON STARTED ==========")
    print("B - Capture clean room background")
    print("R - Reset background")
    print("L - Toggle hand landmarks")
    print("Q - Quit")
    print("==================================\n")

    show_landmarks = False

    try:

        with mp.tasks.vision.HandLandmarker.create_from_options(
            options
        ) as detector:

            while cap.isOpened():

                success, frame = cap.read()

                if not success:

                    print("Camera frame unavailable")
                    break

                # Mirror webcam
                frame = cv2.flip(frame, 1)

                elapsed = time.perf_counter() - start_time

                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int(elapsed * 1000)

                # Detect hands
                result = detector.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # Store detected portals
                portals = []

                if result.hand_landmarks:

                    for hand_index, hand_landmarks in enumerate(
                        result.hand_landmarks
                    ):

                        center, radius, points = get_hand_data(
                            frame,
                            hand_landmarks
                        )

                        portals.append(
                            (center, radius, hand_index, points)
                        )

                # ------------------------------------------
                # APPLY INVISIBILITY BETWEEN BOTH PORTALS
                # ------------------------------------------

                if background_captured and len(portals) == 2:

                    frame = effect.apply_invisibility(
                        frame,
                        portals
                    )

                # ------------------------------------------
                # DRAW PORTALS AFTER BACKGROUND REPLACEMENT
                # ------------------------------------------

                for center, radius, hand_index, points in portals:

                    draw_portal(
                        frame,
                        center,
                        radius,
                        elapsed,
                        hand_index
                    )

                    if show_landmarks:

                        draw_hand_landmarks(
                            frame,
                            points
                        )

                # ------------------------------------------
                # STATUS DISPLAY
                # ------------------------------------------

                if background_captured:

                    status = "BACKGROUND: READY"

                else:

                    status = "PRESS B TO CAPTURE BACKGROUND"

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

                if len(portals) == 2 and background_captured:

                    cv2.putText(
                        frame,
                        "INVISIBILITY FIELD ACTIVE",
                        (15, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                elif len(portals) < 2:

                    cv2.putText(
                        frame,
                        "SHOW BOTH HANDS",
                        (15, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 165, 255),
                        2
                    )

                cv2.imshow(
                    "VYON - Invisibility Portal",
                    frame
                )

                # ------------------------------------------
                # KEYBOARD CONTROLS
                # ------------------------------------------

                key = cv2.waitKey(1) & 0xFF

                # Capture current clean background
                if key == ord('b'):

                    print(
                        "Capturing background from current camera frame..."
                    )

                    effect.capture_background(
                        frame.copy()
                    )

                    background_captured = True

                # Reset background
                elif key == ord('r'):

                    effect.reset_background()
                    background_captured = False

                # Toggle hand landmarks
                elif key == ord('l'):

                    show_landmarks = not show_landmarks

                # Quit
                elif key == ord('q'):

                    break

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("VYON stopped.")


# --------------------------------------------------
# RUN PROJECT
# --------------------------------------------------

if __name__ == "__main__":

    start_hand_tracking()
