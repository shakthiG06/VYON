
import cv2
import numpy as np
import math




CYAN = (255, 255, 0)
LIGHT_CYAN = (255, 255, 220)
BLUE = (255, 120, 0)
WHITE = (255, 255, 255)


def draw_portal(frame, center, radius, elapsed_time, portal_id=0):

    x, y = center

    # Portal animation speed
    rotation = elapsed_time * 100

    
    glow = np.zeros_like(frame)

    cv2.circle(
        glow,
        (x, y),
        radius + 12,
        CYAN,
        12,
        cv2.LINE_AA
    )

    cv2.circle(
        glow,
        (x, y),
        radius,
        LIGHT_CYAN,
        3,
        cv2.LINE_AA
    )

    frame[:] = cv2.addWeighted(
        frame,
        1.0,
        glow,
        0.35,
        0
    )

    
    cv2.circle(
        frame,
        (x, y),
        radius + 8,
        CYAN,
        2,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        (x, y),
        radius,
        LIGHT_CYAN,
        3,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        (x, y),
        radius - 7,
        BLUE,
        2,
        cv2.LINE_AA
    )

   
    for i in range(3):

        arc_radius = radius + 15 + (i * 5)

        start_angle = int(rotation + i * 120)

        end_angle = start_angle + 100

        cv2.ellipse(
            frame,
            (x, y),
            (arc_radius, arc_radius),
            0,
            start_angle,
            end_angle,
            CYAN,
            3,
            cv2.LINE_AA
        )

    
    for i in range(12):

        angle = math.radians(
            rotation + (i * 30) + (portal_id * 45)
        )

        particle_radius = radius + 22 + (
            5 * math.sin(elapsed_time * 4 + i)
        )

        px = int(x + particle_radius * math.cos(angle))
        py = int(y + particle_radius * math.sin(angle))

        cv2.circle(
            frame,
            (px, py),
            3,
            WHITE,
            -1,
            cv2.LINE_AA
        )

    
    cv2.circle(
        frame,
        (x, y),
        5,
        WHITE,
        -1,
        cv2.LINE_AA
    )

    return frame
