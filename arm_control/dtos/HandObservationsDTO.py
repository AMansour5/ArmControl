import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class HandObservationsDTO:
    """One detected hand in one frame.

    landmarks_px:    (21, 2) pixels, x right / y down, in the raw (unmirrored) frame
    world_landmarks: (21, 3) meters, MediaPipe's hand-centered world frame
    handedness:      "Left" or "Right"
    handedness_score: 0..1
    timestamp_s:     monotonic clock, seconds
    """
    landmarks_px: np.ndarray
    world_landmarks: np.ndarray
    handedness: str
    handedness_score: float
    timestamp_s: float

    def __post_init__(self):
        for name, shape in (("landmarks_px", (21, 2)), ("world_landmarks", (21, 3))):
            arr = np.array(getattr(self, name), dtype=float)   # private copy
            if arr.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)                # frozen: bypass setattr