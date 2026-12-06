import numpy as np
from arm_control.utils.Configurator import Configurator
from arm_control.dtos.CameraInterinsicDTO import CameraInterinsicDTO
from arm_control.exceptions.DifferentImageSizeError import DifferentImageSizeError

class CameraIntrinsicLoader:
    @staticmethod
    def load() -> CameraInterinsicDTO:
        """Load camera intrinsic parameters from the calibration file.
        returns: CameraInterinsicDTO"""
        config = Configurator().fetchData(Configurator.CAMERA)
        calib_path = config.get("calibration_path")
        if not calib_path:
            raise ValueError("Calibration path not found in configuration.")
        data = np.load(Configurator.resolvePath(calib_path))
        if "K" not in data:
            raise ValueError("Calibration data missing 'K' matrix.")
        if "D" not in data:
            raise ValueError("Calibration data missing 'D' array.")
        if "img_size" not in data:
            raise ValueError("Calibration data missing 'img_size'.")
        k = np.asarray(data["K"], dtype=float)
        D = np.asarray(data["D"], dtype=float).ravel()
        width, height = (int(v) for v in np.asarray(data["img_size"]).ravel()[:2])
        CameraIntrinsicLoader.__checkData(k, D, width, height, config)
        return CameraInterinsicDTO(
            fx=k[0, 0],
            fy=k[1, 1],
            cx=k[0, 2],
            cy=k[1, 2],
            image_width=width,
            image_height=height,
            distortion_coeffs=tuple(D.tolist())
        )

    @staticmethod
    def __checkData(k, D, width, height, config):
        if k.shape != (3, 3):
            raise ValueError(f"K must be 3x3, got {k.shape}")
        if D.ndim != 1:
            raise ValueError(f"D must be a 1-dimensional array, got {D.shape}")
        if (width, height) != (config.get("width"), config.get("height")):
            raise DifferentImageSizeError(f"Image size mismatch: expected ({config.get('width')}, {config.get('height')}), got ({width}, {height})")
