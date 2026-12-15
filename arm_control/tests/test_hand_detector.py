from types import SimpleNamespace

import numpy as np

from arm_control.scripts.TestingHandDetector import draw_detections


def test_draw_detections_marks_hand_landmarks():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    hand_landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    hand_landmarks[0] = SimpleNamespace(x=0.1, y=0.5)
    hand_landmarks[1] = SimpleNamespace(x=0.9, y=0.5)
    result = SimpleNamespace(hand_landmarks=[hand_landmarks])

    drawn_frame = draw_detections(frame, result)

    assert drawn_frame is frame
    assert frame[50, 10].tolist() == [0, 0, 255]
    assert frame[50, 30].tolist() == [0, 255, 0]
