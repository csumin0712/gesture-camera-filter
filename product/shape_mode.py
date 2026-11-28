import cv2
import numpy as np


def get_hand_points(result, width, height):
    if len(result.hand_landmarks) < 2:
        return None

    hand1 = result.hand_landmarks[0]
    hand2 = result.hand_landmarks[1]

    points = [
        (int(hand1[4].x * width),int(hand1[4].y * height)),
        (int(hand1[8].x * width),int(hand1[8].y * height)),
        (int(hand2[8].x * width),int(hand2[8].y * height)),
        (int(hand2[4].x * width),int(hand2[4].y * height))
    ]

    return points


def order_points(points):
    points = np.array(points, dtype=np.int32)
    
    center = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    order = np.argsort(angles)

    return points[order]


def apply_shape_filter(frame, points, filter_function, show_boundary=True):
    if points is None:
        return frame

    polygon = order_points(points)

    # polygon mask
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    cv2.fillPoly(mask, [polygon], 255)

    # soften filter edge
    mask = cv2.GaussianBlur(mask, (9, 9), 0)

    # filtered camera
    filtered = filter_function(frame.copy())

    # alpha mask
    mask_float = (mask.astype(np.float32) / 255.0)

    mask_float = mask_float[:, :, None]

    # filter inside polygon
    result = (
        filtered.astype(np.float32)
        * mask_float
        +
        frame.astype(np.float32)
        * (1.0 - mask_float)
    )

    result = np.clip(
        result,
        0,
        255
    ).astype(np.uint8)

    # clean boundary
    if show_boundary:

        # shadow
        cv2.polylines(
            result,
            [polygon],
            True,
            (30, 30, 30),
            5
        )

        # white outline
        cv2.polylines(
            result,
            [polygon],
            True,
            (235, 235, 235),
            2
        )

    return result


def draw_shape_debug(frame, points):
    if points is None:
        return frame

    polygon = order_points(points)

    # yellow debug outline
    cv2.polylines(
        frame,
        [polygon],
        True,
        (0, 255, 255),
        2
    )

    # fingertip points
    for point in polygon:
        cv2.circle(
            frame,
            tuple(point),
            7,
            (0, 255, 255),
            -1
        )

    return frame