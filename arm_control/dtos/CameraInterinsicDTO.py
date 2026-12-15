import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class CameraInterinsicDTO:
    """Pinhole camera parameters for one camera at one resolution."""
    fx: float
    fy: float
    cx: float
    cy: float
    image_width: int
    image_height: int
    distortion_coeffs: tuple

    @property
    def K(self) -> np.ndarray:
        """Return the camera intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])

