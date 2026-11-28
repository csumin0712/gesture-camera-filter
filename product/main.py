import cv2
import os
import time

from winter_mode import WinterMode
from face_tracking import FaceTracker
from shape_mode import get_hand_points, apply_shape_filter, draw_shape_debug
from hand_tracking import HandTracker
from ui import UIManager
from gestures import detect_gesture, finger_open
from filters import original_filter, black_white_filter, comic_filter


MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "hand_landmarker.task")
FACE_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "face_landmarker.task")

tracker = HandTracker(MODEL_PATH)
face_tracker = FaceTracker(FACE_MODEL_PATH)
ui = UIManager()
winter = WinterMode()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open camera.")
    exit()

current_filter = "ORIGINAL"

gesture_candidate = None
gesture_start_time = None
GESTURE_HOLD_TIME = 0.4

frame_count = 0
last_mouth_position = None
last_mouth_open = False
last_mouth_ratio = 0


while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not read frame.")
        break

    frame_count += 1
    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    # hand tracking
    result = tracker.detect(frame)
    fingertip = tracker.get_index_finger(result, width, height)

    gesture = "NONE"
    if result.hand_landmarks:
        gesture = detect_gesture(result.hand_landmarks[0])

    # face tracking only for winter mode
    mouth_position = None
    mouth_open = False
    mouth_ratio = 0

    if ui.current_mode == "WINTER":
        if frame_count % 2 == 0:
            face_result = face_tracker.detect(frame)
            (
                last_mouth_position,
                last_mouth_open,
                last_mouth_ratio
            ) = face_tracker.get_mouth_info(face_result, width, height)

        mouth_position = last_mouth_position
        mouth_open = last_mouth_open
        mouth_ratio = last_mouth_ratio

    shape_points = None
    gesture_progress = 0.0

    # normal mode
    if ui.current_mode == "NORMAL":
        if gesture in ["FIST", "PEACE", "OPEN"]:
            if gesture != gesture_candidate:
                gesture_candidate = gesture
                gesture_start_time = time.time()
            else:
                held_time = time.time() - gesture_start_time

                if held_time >= GESTURE_HOLD_TIME:
                    if gesture == "FIST":
                        current_filter = "COMIC"
                    elif gesture == "PEACE":
                        current_filter = "BLACK_WHITE"
                    elif gesture == "OPEN":
                        current_filter = "ORIGINAL"
        else:
            gesture_candidate = None
            gesture_start_time = None

        if gesture_candidate is not None and gesture_start_time is not None:
            gesture_progress = min(
                (time.time() - gesture_start_time) / GESTURE_HOLD_TIME,
                1.0
            )

        if current_filter == "COMIC":
            frame = comic_filter(frame)
        elif current_filter == "BLACK_WHITE":
            frame = black_white_filter(frame)
        else:
            frame = original_filter(frame)

    # shape mode
    elif ui.current_mode == "SHAPE":
        shape_points = get_hand_points(result, width, height)
        frame = apply_shape_filter(frame, shape_points, comic_filter, show_boundary=True)

    # winter mode
    elif ui.current_mode == "WINTER":
        index_open = False

        if result.hand_landmarks:
            index_open = finger_open(result.hand_landmarks[0], 8, 6)

        drawing_fingertip = fingertip

        if ui.is_over_button(fingertip, width):
            drawing_fingertip = None

        frame = winter.update(
            frame,
            drawing_fingertip,
            index_open,
            mouth_position,
            mouth_open
        )

    # debug landmarks
    if ui.show_landmarks:
        frame = tracker.draw_landmarks(frame, result)

        if ui.current_mode == "SHAPE" and shape_points is not None:
            frame = draw_shape_debug(frame, shape_points)

        if fingertip is not None:
            cv2.circle(frame, fingertip, 10, (0, 255, 255), -1)

    # gesture hold bar
    if ui.current_mode == "NORMAL" and gesture_candidate is not None and ui.show_landmarks:
        bar_width = 120
        x = 20
        y = height - 125

        cv2.rectangle(frame, (x, y), (x + bar_width, y + 10), (100, 100, 100), -1)
        cv2.rectangle(
            frame,
            (x, y),
            (x + int(bar_width * gesture_progress), y + 10),
            (255, 255, 255),
            -1
        )

    # buttons
    frame, ui_action = ui.draw_buttons(frame, fingertip)

    if ui_action == "RESET":
        winter.clear_frost()

    # status text
    if ui.show_landmarks:
        if ui.current_mode == "NORMAL":
            cv2.putText(
                frame, f"Filter: {current_filter}", (20, height - 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )

        cv2.putText(
            frame, f"Gesture: {gesture}", (20, height - 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
        )
        cv2.putText(
            frame, f"Mode: {ui.current_mode}", (20, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
        )

        if ui.current_mode == "WINTER":
            cv2.putText(
                frame, f"Mouth: {mouth_ratio:.2f}", (width - 170, height - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
            )
    else:
        label = f"NORMAL | {current_filter}" if ui.current_mode == "NORMAL" else ui.current_mode
        cv2.putText(
            frame, label, (20, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )

    cv2.imshow("Gesture Camera", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27:
        break


cap.release()
tracker.close()
face_tracker.close()
cv2.destroyAllWindows()
