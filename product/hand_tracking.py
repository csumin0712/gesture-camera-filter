import cv2
import mediapipe as mp
import time


class HandTracker:
    def __init__(self, model_path):
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.landmarker = HandLandmarker.create_from_options(options)

    def detect(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = time.monotonic_ns() // 1_000_000
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def get_index_finger(self, result, width, height):
        if not result.hand_landmarks:
            return None

        index_tip = result.hand_landmarks[0][8]
        x = int(index_tip.x * width)
        y = int(index_tip.y * height)
        return x, y

    def draw_landmarks(self, frame, result):
        if not result.hand_landmarks:
            return frame

        height, width, _ = frame.shape
        connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

        for hand in result.hand_landmarks:
            for connection in connections:
                start = hand[connection.start]
                end = hand[connection.end]

                p1 = (int(start.x * width), int(start.y * height))
                p2 = (int(end.x * width), int(end.y * height))
                cv2.line(frame, p1, p2, (255, 255, 255), 2)

            for landmark in hand:
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        return frame

    def close(self):
        self.landmarker.close()
