
import cv2
import numpy as np
import time


def start_invisibility():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Webcam not detected!")
        return

    print("VYON: Keep the room empty for background capture.")
    print("Capturing background in 3 seconds...")

    time.sleep(3)

    background = None

    # Capture background
    for _ in range(60):
        success, frame = cap.read()

        if success:
            frame = cv2.flip(frame, 1)
            background = frame.copy()

    if background is None:
        print("Background capture failed!")
        cap.release()
        return

    print("Background captured!")
    print("Wear a RED cloth to test invisibility.")
    print("Press Q to quit.")

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        # Convert frame to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Detect red colour
        lower_red1 = np.array([0, 100, 70])
        upper_red1 = np.array([10, 255, 255])

        lower_red2 = np.array([170, 100, 70])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

        mask = mask1 + mask2

        # Remove noise
        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_DILATE, kernel
        )

        # Smooth the mask
        mask = cv2.GaussianBlur(mask, (7, 7), 0)

        # Create inverse mask
        inverse_mask = 255 - mask

        # Extract background and foreground
        background_part = cv2.bitwise_and(
            background, background, mask=mask
        )

        foreground_part = cv2.bitwise_and(
            frame, frame, mask=inverse_mask
        )

        # Combine both images
        result = cv2.add(
            background_part, foreground_part
        )

        cv2.imshow("VYON - Invisibility Effect", result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_invisibility()
