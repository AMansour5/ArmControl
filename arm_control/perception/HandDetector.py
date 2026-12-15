import cv2
import time
import numpy as np
import mediapipe as mp
from pathlib import Path
from typing import Optional
from zope.interface import implementer
from arm_control.utils.Configurator import Configurator
from arm_control.interfaces.IHandDetector import IHandDetector
from arm_control.dtos.HandObservationsDTO import HandObservationsDTO

@implementer(IHandDetector)
class HandDetector:
    """Finds one hand in a frame with MediaPipe's HandLandmarker.

    Runs in VIDEO mode, so detect() is synchronous: the observation it returns
    belongs to the frame you passed in. This is the only module that imports mediapipe.

    The frame must be the RAW camera frame (not mirrored), so pixel coordinates
    match the camera calibration. MediaPipe's Left/Right label assumes a mirrored
    image, so for raw frames the label is swapped to name the user's real hand
    (set input_is_mirrored: true in tracker.yaml if you ever feed mirrored frames).
    """

    def __init__(self, tracker_cfg: dict, landmarker=None, clock=time.monotonic):
        self._clock = clock
        self._last_timestamp_ms = -1
        self._input_is_mirrored = bool(tracker_cfg.get("input_is_mirrored", False))
        self._landmarker = landmarker if landmarker is not None else self._createLandmarker(tracker_cfg)

    @staticmethod
    def _createLandmarker(cfg: dict):
        model_path = Path(Configurator.resolvePath(cfg.get("model_path", "models/hand_landmarker.task")))
        if not model_path.is_file():
            raise FileNotFoundError(f"Hand landmarker model not found: {model_path}")
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=cfg.get("detection_confidence", 0.5),
            min_tracking_confidence=cfg.get("tracking_confidence", 0.5),
        )
        return vision.HandLandmarker.create_from_options(options)

    def detect(self, frame: np.ndarray) -> Optional[HandObservationsDTO]:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected a BGR frame of shape (H, W, 3), got {frame.shape}")
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        now = self._clock()
        result = self._landmarker.detect_for_video(image, self._nextTimestampMs(now))
        return self._toObservation(result, width, height, now)

    def close(self) -> None:
        self._landmarker.close()

    def _nextTimestampMs(self, now_s: float) -> int:
        """MediaPipe needs strictly increasing integer milliseconds."""
        timestamp_ms = max(self._last_timestamp_ms + 1, int(now_s * 1000))
        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms

    def _toObservation(self, result, width: int, height: int, timestamp_s: float) -> Optional[HandObservationsDTO]:
        if not result.hand_landmarks:
            return None
        landmarks_px = np.array([[p.x * width, p.y * height] for p in result.hand_landmarks[0]], dtype=float)
        world = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]], dtype=float)
        if not (np.isfinite(landmarks_px).all() and np.isfinite(world).all()):
            return None
        category = result.handedness[0][0]
        return HandObservationsDTO(
            landmarks_px=landmarks_px,
            world_landmarks=world,
            handedness=self._userHand(category.category_name),
            handedness_score=float(category.score),
            timestamp_s=timestamp_s,
        )

    def _userHand(self, label: str) -> str:
        if self._input_is_mirrored:
            return label
        return {"Left": "Right", "Right": "Left"}.get(label, label)
