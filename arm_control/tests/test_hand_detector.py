import pytest
import numpy as np
from types import SimpleNamespace
from zope.interface.verify import verifyClass
from arm_control.utils.Configurator import Configurator
from arm_control.perception.HandDetector import HandDetector
from arm_control.interfaces.IHandDetector import IHandDetector

def makeResult(x=0.5, y=0.5, label="Right", score=0.9):
    landmarks = [SimpleNamespace(x=x, y=y, z=0.0) for _ in range(21)]
    world = [SimpleNamespace(x=0.01 * i, y=0.0, z=0.0) for i in range(21)]
    handedness = [[SimpleNamespace(category_name=label, score=score)]]
    return SimpleNamespace(hand_landmarks=[landmarks], hand_world_landmarks=[world], handedness=handedness)

def emptyResult():
    return SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])

class FakeLandmarker:
    def __init__(self, result):
        self.result = result
        self.timestamps = []
        self.closed = False

    def detect_for_video(self, image, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        return self.result

    def close(self):
        self.closed = True

def makeDetector(result, cfg=None, clock=lambda: 12.5):
    landmarker = FakeLandmarker(result)
    return HandDetector(cfg or {}, landmarker=landmarker, clock=clock), landmarker

FRAME = np.zeros((360, 640, 3), dtype=np.uint8)

def test_detector_implements_the_interface():
    assert verifyClass(IHandDetector, HandDetector)

def test_landmarks_are_converted_to_pixels():
    detector, _ = makeDetector(makeResult(x=0.25, y=0.5))
    obs = detector.detect(FRAME)
    assert obs.landmarks_px.shape == (21, 2)
    assert np.allclose(obs.landmarks_px[0], [160.0, 180.0])     # 0.25 * 640, 0.5 * 360

def test_world_landmarks_are_copied_unchanged():
    detector, _ = makeDetector(makeResult())
    obs = detector.detect(FRAME)
    assert obs.world_landmarks.shape == (21, 3)
    assert np.allclose(obs.world_landmarks[:, 0], 0.01 * np.arange(21))

def test_no_hand_returns_none():
    detector, _ = makeDetector(emptyResult())
    assert detector.detect(FRAME) is None

def test_non_finite_landmarks_return_none():
    detector, _ = makeDetector(makeResult(x=float("nan")))
    assert detector.detect(FRAME) is None

def test_handedness_is_swapped_for_raw_frames():
    detector, _ = makeDetector(makeResult(label="Left"))
    assert detector.detect(FRAME).handedness == "Right"

def test_handedness_is_kept_for_mirrored_frames():
    detector, _ = makeDetector(makeResult(label="Left"), cfg={"input_is_mirrored": True})
    assert detector.detect(FRAME).handedness == "Left"

def test_score_and_timestamp_are_filled():
    detector, _ = makeDetector(makeResult(score=0.83), clock=lambda: 12.5)
    obs = detector.detect(FRAME)
    assert obs.handedness_score == pytest.approx(0.83)
    assert obs.timestamp_s == 12.5

def test_timestamps_sent_to_mediapipe_strictly_increase():
    detector, landmarker = makeDetector(makeResult(), clock=lambda: 12.5)   # clock never advances
    for _ in range(3):
        detector.detect(FRAME)
    assert landmarker.timestamps == [12500, 12501, 12502]

def test_non_bgr_frame_raises():
    detector, _ = makeDetector(makeResult())
    with pytest.raises(ValueError):
        detector.detect(np.zeros((360, 640), dtype=np.uint8))

def test_close_releases_the_landmarker():
    detector, landmarker = makeDetector(makeResult())
    detector.close()
    assert landmarker.closed

def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        HandDetector({"model_path": str(tmp_path / "nope.task")})

REAL_MODEL = Configurator.resolvePath("models/hand_landmarker.task")

@pytest.mark.skipif(not __import__("os").path.isfile(REAL_MODEL), reason="model file not present")
def test_real_model_finds_no_hand_in_a_blank_frame():
    detector = HandDetector({"model_path": "models/hand_landmarker.task"})
    try:
        assert detector.detect(np.zeros((360, 640, 3), dtype=np.uint8)) is None
        assert detector.detect(np.zeros((360, 640, 3), dtype=np.uint8)) is None   # second call: timestamps still valid
    finally:
        detector.close()