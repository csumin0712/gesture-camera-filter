import cv2
import numpy as np


class WinterMode:
    def __init__(self):
        self.frost_mask = None
        self.brush_size = 22

        self.previous_point = None
        self.previous_mouth = None

    def reset_mask(self, width, height):
        self.frost_mask = np.zeros((height, width), dtype=np.float32)
        self.previous_point = None

    def clear_frost(self):
        if self.frost_mask is not None:
            self.frost_mask[:] = 0.0

        self.previous_point = None
        self.previous_mouth = None

    def update(self, frame, fingertip, index_open, mouth_position=None, mouth_open=False):
        height, width, _ = frame.shape

        if self.frost_mask is None or self.frost_mask.shape != (height, width):
            self.reset_mask(width, height)

        if mouth_open and mouth_position is not None:
            self.add_breath_frost(mouth_position, width, height)
        else:
            self.previous_mouth = None

        if fingertip is not None and index_open:
            if self.previous_point is not None:
                cv2.line(
                    self.frost_mask,
                    self.previous_point,
                    fingertip,
                    0.0,
                    self.brush_size * 2
                )

            cv2.circle(self.frost_mask, fingertip, self.brush_size, 0.0, -1)
            self.previous_point = fingertip
        else:
            self.previous_point = None

        blurred = cv2.GaussianBlur(frame, (41, 41), 0)
        white = np.full_like(frame, 245)
        frost_image = cv2.addWeighted(blurred, 0.55, white, 0.45, 0)

        noise = np.random.normal(0, 4, frame.shape).astype(np.float32)
        frost_image = frost_image.astype(np.float32) + noise
        frost_image = np.clip(frost_image, 0, 255).astype(np.uint8)

        alpha = np.clip(self.frost_mask, 0.0, 1.0)[:, :, None]

        result = (
            frame.astype(np.float32) * (1.0 - alpha) +
            frost_image.astype(np.float32) * alpha
        )

        return np.clip(result, 0, 255).astype(np.uint8)

    def add_breath_frost(self, mouth_position, width, height):
        x, y = mouth_position
        current_point = (x, y + 35)

        if self.previous_mouth is None:
            points = [current_point]
        else:
            old_x, old_y = self.previous_mouth
            new_x, new_y = current_point

            distance = np.sqrt((new_x - old_x) ** 2 + (new_y - old_y) ** 2)
            steps = max(1, int(distance / 15))

            points = []
            for i in range(steps + 1):
                t = i / steps
                px = int(old_x + (new_x - old_x) * t)
                py = int(old_y + (new_y - old_y) * t)
                points.append((px, py))

        fog = np.zeros((height, width), dtype=np.float32)

        for point in points:
            cv2.ellipse(fog, point, (110, 75), 0, 0, 360, 1.0, -1)

        fog = cv2.GaussianBlur(fog, (131, 131), 0)
        fog *= 0.55

        self.frost_mask = np.clip(self.frost_mask + fog, 0.0, 1.0)
        self.previous_mouth = current_point
