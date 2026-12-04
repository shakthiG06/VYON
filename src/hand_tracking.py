
import cv2
import mediapipe as mp
import time
from pathlib import Path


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

# VYON CYAN COLORS (BGR)
CYAN = (255, 255, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (0, 0, 255)




def draw_hand(frame, hand, hand_index):

    height, width, _ = frame.shape
    points = []

    # Convert normalized landmarks to pixels
    for landmark in hand:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))

        points.append((x, y))

    # Draw hand skeleton
    for start, end in CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            CYAN,
            2,
            cv2.LINE_AA
        )

    # Draw landmark points
    for point in points:

        cv2.circle(
            frame,
            point,
            4,
            WHITE,
            -1,
            cv2.LINE_AA
        )

        cv2.circle(
            frame,
            point,
            6,
            CYAN,
            1,
            cv2.LINE_AA
        )

    # Display hand number near wrist
    wrist_x, wrist_y = points[0]

    cv2.putText(
        frame,
        f"HAND {hand_index + 1}",
        (wrist_x, max(25, wrist_y - 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        CYAN,
        2,
        cv2.LINE_AA
    )

    return points




def start_hand_tracking():

    # Check model
    if not MODEL_PATH.exists():

        print("ERROR: Hand tracking model not found!")
        print("Expected location:", MODEL_PATH)
        return

    # MediaPipe components
    BaseOptions = mp.tasks.BaseOptions

    HandLandmarker = mp.tasks.vision.HandLandmarker

    HandLandmarkerOptions = (
        mp.tasks.vision.HandLandmarkerOptions
    )

    RunningMode = mp.tasks.vision.RunningMode

    # Configure detector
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

    # Start webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("ERROR: Webcam not detected!")
        return

    print("--------------------------------")
    print("       VYON HAND TRACKING")
    print("--------------------------------")
    print("Webcam started successfully!")
    print("Maximum hands: 2")
    print("Press Q to quit.")
    print("--------------------------------")

    try:

        with HandLandmarker.create_from_options(
            options
        ) as landmarker:

            start_time = time.perf_counter()
            previous_timestamp = -1

            while True:

                # Capture webcam frame
                success, frame = cap.read()

                if not success:

                    print("Unable to capture webcam frame.")
                    break

                # Mirror webcam
                frame = cv2.flip(frame, 1)

                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Create MediaPipe image
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # Generate increasing timestamp
                timestamp_ms = max(
                    int(
                        (time.perf_counter() - start_time) * 1000
                    ),
                    previous_timestamp + 1
                )

                previous_timestamp = timestamp_ms

                # Detect hands
                results = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                

                hand_count = len(results.hand_landmarks)

                if hand_count > 0:

                    for hand_index, hand in enumerate(
                        results.hand_landmarks
                    ):

                        # Draw individual hand
                        draw_hand(
                            frame,
                            hand,
                            hand_index
                        )

                    status = f"HANDS DETECTED: {hand_count}"

                    status_color = GREEN

                else:

                    status = "SHOW YOUR HANDS"

                    status_color = RED

                

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    status_color,
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    frame,
                    "VYON | DUAL HAND TRACKING",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    CYAN,
                    2,
                    cv2.LINE_AA
                )

                # Display output
                cv2.imshow(
                    "VYON - Dual Hand Tracking",
                    frame
                )

                # Quit with Q
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except Exception as error:

        print("Hand tracking error:", error)

    finally:

        cap.release()
        cv2.destroyAllWindows()

        print("VYON Hand Tracking Stopped.")




if __name__ == "__main__":

    start_hand_tracking()
