
import cv2
import numpy as np


class InvisibilityEffect:

    def __init__(self):
        self.background = None

    def capture_background(self, frame):
        self.background = frame.copy()
        print("Background captured successfully!")

    def reset_background(self):
        self.background = None
        print("Background reset!")

    def apply_invisibility(self, frame, center, radius, hand_points=None):

        if self.background is None:
            return frame

        height, width = frame.shape[:2]

        background = self.background

        if background.shape != frame.shape:
            background = cv2.resize(background, (width, height))

        # Create the circular portal mask
        portal_mask = np.zeros((height, width), dtype=np.uint8)

        cv2.circle(
            portal_mask,
            center,
            radius,
            255,
            -1
        )

        # Create a mask around the detected hand
        hand_mask = np.zeros((height, width), dtype=np.uint8)

        if hand_points is not None and len(hand_points) >= 3:

            points = np.array(hand_points, dtype=np.int32)

            hull = cv2.convexHull(points)

            cv2.fillConvexPoly(hand_mask, hull, 255)

            # Expand the protected area slightly around the hand
            kernel = np.ones((31, 31), dtype=np.uint8)

            hand_mask = cv2.dilate(
                hand_mask,
                kernel,
                iterations=1
            )

        # Remove the hand area from the invisibility mask
        invisibility_mask = cv2.bitwise_and(
            portal_mask,
            cv2.bitwise_not(hand_mask)
        )

        # Smooth portal edges
        invisibility_mask = cv2.GaussianBlur(
            invisibility_mask,
            (21, 21),
            0
        )

        # Protect the hand again after smoothing
        invisibility_mask[hand_mask > 0] = 0

        alpha = invisibility_mask.astype(np.float32) / 255.0
        alpha = alpha[:, :, np.newaxis]

        result = (
            frame.astype(np.float32) * (1 - alpha)
            + background.astype(np.float32) * alpha
        )

        return np.clip(result, 0, 255).astype(np.uint8)
