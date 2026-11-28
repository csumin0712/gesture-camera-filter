"""
gesture -> Filter
    - open -> original
    - fist -> comic filter

if fingertip above joint -> finger is open
- smaller y value = higher position
- larger y value = lower position

week 5:
triangle gesture -> comic filter
triangle should stay detected for a short time before filter turns on
"""

import cv2
import mediapipe as mp
import os
import time
import math
import itertools
from datetime import datetime

# model file
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "hand_landmarker.task"
)

# mediapipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = HandLandmarker.create_from_options(options)

# open camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera.")
    exit()


# distance between two points
def distance(p1, p2):
    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2
    )


# triangle area
def triangle_area(a, b, c):
    return abs(
        a.x * (b.y - c.y)
        + b.x * (c.y - a.y)
        + c.x * (a.y - b.y)
    ) / 2


# check if 3 points make a usable triangle
def valid_triangle(a, b, c):
    ab = distance(a, b)
    bc = distance(b, c)
    ca = distance(c, a)

    area = triangle_area(a, b, c)

    if min(ab, bc, ca) < 0.06:
        return False

    if area < 0.008:
        return False

    longest = max(ab, bc, ca)
    shortest = min(ab, bc, ca)

    if longest / shortest > 3.0:
        return False

    return True


# comic filter
def comic_filter(frame):
    # reduce image size for smoother colors
    small = cv2.resize(
        frame,
        None,
        fx=0.5,
        fy=0.5
    )

    # smooth colors
    color = cv2.bilateralFilter(
        small,
        9,
        150,
        150
    )

    # reduce number of colors
    color = color // 48 * 48

    # return to original size
    color = cv2.resize(
        color,
        (frame.shape[1], frame.shape[0])
    )

    # make edges
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.medianBlur(
        gray,
        5
    )

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        9,
        7
    )

    edges = cv2.cvtColor(
        edges,
        cv2.COLOR_GRAY2BGR
    )

    # combine color and edges
    comic = cv2.bitwise_and(
        color,
        edges
    )

    return comic


# triangle hold time
triangle_start_time = None
FILTER_DELAY = 0.4

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # flip camera
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # convert to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # mediapipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # timestamp for mediapipe
    timestamp_ms = time.monotonic_ns() // 1_000_000

    # detect hands
    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )

    left_hand = None
    right_hand = None

    if result.hand_landmarks:

        for hand_index, hand_landmarks in enumerate(
            result.hand_landmarks
        ):

            label = result.handedness[
                hand_index
            ][0].category_name

            label = "Right" if label == "Left" else "Left"

            if label == "Left":
                left_hand = hand_landmarks

            elif label == "Right":
                right_hand = hand_landmarks

            # draw landmarks
            for landmark in hand_landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

            # show hand label
            wrist = hand_landmarks[0]

            wrist_x = int(wrist.x * width)
            wrist_y = int(wrist.y * height)

            cv2.putText(
                frame,
                label,
                (wrist_x, wrist_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

    gesture = "NO TRIANGLE"
    triangle_points = None

    # check triangle
    if left_hand is not None and right_hand is not None:

        candidates = [
            left_hand[4],
            left_hand[8],
            right_hand[4],
            right_hand[8]
        ]

        for combo in itertools.combinations(
            candidates,
            3
        ):

            a, b, c = combo

            if valid_triangle(a, b, c):
                gesture = "TRIANGLE"
                triangle_points = combo
                break

    # check how long triangle stays detected
    if gesture == "TRIANGLE":

        if triangle_start_time is None:
            triangle_start_time = time.time()

        triangle_duration = (
            time.time() - triangle_start_time
        )

    else:
        triangle_start_time = None
        triangle_duration = 0

    # turn filter on after delay
    filter_on = (
        gesture == "TRIANGLE"
        and triangle_duration >= FILTER_DELAY
    )

    # apply filter
    if filter_on:
        output = comic_filter(frame)
    else:
        output = frame.copy()

    # draw triangle
    if triangle_points is not None:

        a, b, c = triangle_points

        pa = (
            int(a.x * width),
            int(a.y * height)
        )

        pb = (
            int(b.x * width),
            int(b.y * height)
        )

        pc = (
            int(c.x * width),
            int(c.y * height)
        )

        cv2.line(
            output,
            pa,
            pb,
            (255, 0, 255),
            3
        )

        cv2.line(
            output,
            pb,
            pc,
            (255, 0, 255),
            3
        )

        cv2.line(
            output,
            pc,
            pa,
            (255, 0, 255),
            3
        )

    # show time
    current_time = datetime.now().strftime(
        "%H:%M:%S"
    )

    cv2.putText(
        output,
        current_time,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # show status
    if filter_on:
        status = "COMIC FILTER"
        color = (0, 255, 0)

    elif gesture == "TRIANGLE":
        status = "HOLD..."
        color = (0, 255, 255)

    else:
        status = "NO TRIANGLE"
        color = (0, 0, 255)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2

    text_size = cv2.getTextSize(
        status,
        font,
        font_scale,
        thickness
    )[0]

    text_x = width - text_size[0] - 20

    cv2.putText(
        output,
        status,
        (text_x, 40),
        font,
        font_scale,
        color,
        thickness
    )

    cv2.imshow(
        "Week 5 - Triangle Filter",
        output
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break


cap.release()
landmarker.close()
cv2.destroyAllWindows()