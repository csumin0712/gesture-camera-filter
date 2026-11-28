import cv2
import time


class UIManager:
    def __init__(self):
        self.current_mode = "NORMAL"
        self.show_landmarks = True

        self.hover_button = None
        self.hover_start = None
        self.last_action = None

        self.dwell_time = 2.0

    def get_buttons(self, width):
        button_width = 140
        button_height = 50
        gap = 10
        x = 20
        y = 20

        buttons = {}

        for name in ["NORMAL", "SHAPE", "WINTER", "LANDMARKS"]:
            buttons[name] = (x, y, x + button_width, y + button_height)
            x += button_width + gap

        if self.current_mode == "WINTER":
            buttons["RESET"] = (20, 80, 160, 130)

        return buttons

    def inside_button(self, point, rect):
        if point is None:
            return False

        x, y = point
        x1, y1, x2, y2 = rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def update_hover(self, fingertip, buttons):
        hovered = None

        for name, rect in buttons.items():
            if self.inside_button(fingertip, rect):
                hovered = name
                break

        if hovered is None:
            self.hover_button = None
            self.hover_start = None
            return

        if hovered != self.hover_button:
            self.hover_button = hovered
            self.hover_start = time.time()
            return

        elapsed = time.time() - self.hover_start

        if elapsed >= self.dwell_time:
            if hovered == "LANDMARKS":
                self.show_landmarks = not self.show_landmarks
            elif hovered == "RESET":
                self.last_action = "RESET"
            else:
                self.current_mode = hovered

            self.hover_button = None
            self.hover_start = None

    def draw_buttons(self, frame, fingertip):
        _, width, _ = frame.shape
        buttons = self.get_buttons(width)
        self.update_hover(fingertip, buttons)

        for name, rect in buttons.items():
            x1, y1, x2, y2 = rect

            active = name == self.current_mode
            if name == "LANDMARKS" and self.show_landmarks:
                active = True

            overlay = frame.copy()

            if active:
                bg_color = (50, 120, 50)
                border_color = (220, 255, 220)
            else:
                bg_color = (40, 40, 40)
                border_color = (180, 180, 180)

            cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
            frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2)
            cv2.putText(
                frame, name, (x1 + 10, y1 + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2
            )

            if name == self.hover_button and self.hover_start is not None:
                elapsed = time.time() - self.hover_start
                progress = min(elapsed / self.dwell_time, 1.0)
                progress_width = int((x2 - x1) * progress)

                cv2.rectangle(
                    frame,
                    (x1, y2 - 5),
                    (x1 + progress_width, y2),
                    (255, 255, 255),
                    -1
                )

        action = self.last_action
        self.last_action = None
        return frame, action

    def is_over_button(self, fingertip, width):
        if fingertip is None:
            return False

        buttons = self.get_buttons(width)

        for rect in buttons.values():
            if self.inside_button(fingertip, rect):
                return True

        return False
