import cv2


def original_filter(frame):
    return frame


def black_white_filter(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def comic_filter(frame):
    # smooth colors
    color = cv2.bilateralFilter(frame, 9, 150, 150)
    color = color // 48 * 48

    # make edges
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        9, 7
    )
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    return cv2.bitwise_and(color, edges)
