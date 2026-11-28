import cv2
import mediapipe as mp
import time
import math


class FaceTracker:
    def __init__(self, model_path):
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_faces=1
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

    def detect(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = time.monotonic_ns() // 1_000_000
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def get_mouth_info(self, result, width, height):
        if not result.face_landmarks:
            return None, False, 0

        face = result.face_landmarks[0]
        upper_lip = face[13]
        lower_lip = face[14]
        left_corner = face[61]
        right_corner = face[291]

        mouth_x = int((upper_lip.x + lower_lip.x) / 2 * width)
        mouth_y = int((upper_lip.y + lower_lip.y) / 2 * height)

        vertical = math.sqrt(
            (upper_lip.x - lower_lip.x) ** 2 +
            (upper_lip.y - lower_lip.y) ** 2
        )
        horizontal = math.sqrt(
            (left_corner.x - right_corner.x) ** 2 +
            (left_corner.y - right_corner.y) ** 2
        )

        if horizontal == 0:
            return (mouth_x, mouth_y), False, 0

        mouth_ratio = vertical / horizontal
        mouth_open = mouth_ratio > 0.12
        return (mouth_x, mouth_y), mouth_open, mouth_ratio

    def close(self):
        self.landmarker.close()
