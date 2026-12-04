
import cv2
import numpy as np


class InvisibilityEffect:

    def __init__(self):
        self.background = None

    def capture_background(self, frame):
        self.background = frame.copy()
        print("Clean room background captured!")

    def reset_background(self):
        self.background = None
        print("Background reset!")

    def apply_invisibility(self, frame, portals):

        # Background must be captured first
        if self.background is None:
            return frame

        height, width = frame.shape[:2]

        background = self.background

        if background.shape[:2] != (height, width):
            background = cv2.resize(
                background,
                (width, height)
            )

        # We need TWO portals
        if len(portals) < 2:
            return frame

        # Get the two portal positions
        portal_data = sorted(
            portals,
            key=lambda item: item[0][0]
        )

        left_center, left_radius = (
            portal_data[0][0],
            portal_data[0][1]
        )

        right_center, right_radius = (
            portal_data[1][0],
            portal_data[1][1]
        )

        # Create the invisibility field between portals.
        # The field extends vertically across the camera view.
        left_x = max(0, left_center[0] - left_radius)
        right_x = min(width, right_center[0] + right_radius)

        if right_x <= left_x:
            return frame

        field_mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        field_mask[:, left_x:right_x] = 255

        # Detect objects/person by comparing with the clean background
        difference = cv2.absdiff(
            frame,
            background
        )

        gray_difference = cv2.cvtColor(
            difference,
            cv2.COLOR_BGR2GRAY
        )

        # Foreground mask
        _, foreground_mask = cv2.threshold(
            gray_difference,
            25,
            255,
            cv2.THRESH_BINARY
        )

        # Remove small noise and fill small gaps
        kernel = np.ones(
            (5, 5),
            dtype=np.uint8
        )

        foreground_mask = cv2.morphologyEx(
            foreground_mask,
            cv2.MORPH_OPEN,
            kernel
        )

        foreground_mask = cv2.morphologyEx(
            foreground_mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # Keep only foreground pixels inside the invisibility field
        invisibility_mask = cv2.bitwise_and(
            foreground_mask,
            field_mask
        )

        # Smooth the mask edges
        invisibility_mask = cv2.GaussianBlur(
            invisibility_mask,
            (7, 7),
            0
        )

        # Replace detected foreground with the captured room
        alpha = invisibility_mask.astype(
            np.float32
        ) / 255.0

        alpha = alpha[:, :, np.newaxis]

        result = (
            frame.astype(np.float32) * (1 - alpha)
            + background.astype(np.float32) * alpha
        )

        return np.clip(
            result,
            0,
            255
        ).astype(np.uint8)
