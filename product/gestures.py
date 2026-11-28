def finger_open(hand, tip_id, joint_id):
    return hand[tip_id].y < hand[joint_id].y


def detect_gesture(hand):
    index_open = finger_open(hand, 8, 6)
    middle_open = finger_open(hand, 12, 10)
    ring_open = finger_open(hand, 16, 14)
    pinky_open = finger_open(hand, 20, 18)

    open_count = sum([index_open, middle_open, ring_open, pinky_open])

    if open_count == 4:
        return "OPEN"

    if open_count == 0:
        return "FIST"

    if index_open and middle_open and not ring_open and not pinky_open:
        return "PEACE"

    return "OTHER"
