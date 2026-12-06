import pytest
import numpy as np
from arm_control.utils.Configurator import Configurator
from arm_control.perception.CameraIntrinsicLoader import CameraIntrinsicLoader


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    path = tmp_path / "calibration.npz"
    monkeypatch.setattr(
        Configurator,
        "fetchData",
        lambda self, data_type: {
            "calibration_path": str(path),
            "width": 640,
            "height": 480,
        },
    )
    return path


@pytest.fixture
def calibration_data():
    return {
        "K": np.array([[800, 0, 320], [0, 810, 240], [0, 0, 1]]),
        "D": np.array([[0.1, -0.2, 0.01, 0.02, 0.3]]),
        "img_size": np.array([640, 480]),
    }


def test_load_camera_intrinsic(calibration, calibration_data):
    np.savez(calibration, **calibration_data)

    intrinsic = CameraIntrinsicLoader.load()

    assert (intrinsic.fx, intrinsic.fy, intrinsic.cx, intrinsic.cy) == (
        800, 810, 320, 240
    )
    assert (intrinsic.image_width, intrinsic.image_height) == (640, 480)
    assert intrinsic.distortion_coeffs == (0.1, -0.2, 0.01, 0.02, 0.3)


def test_missing_calibration_file(calibration):
    with pytest.raises(FileNotFoundError):
        CameraIntrinsicLoader.load()


@pytest.mark.parametrize("missing_key", ["K", "D", "img_size"])
def test_missing_calibration_key(calibration, calibration_data, missing_key):
    del calibration_data[missing_key]
    np.savez(calibration, **calibration_data)

    with pytest.raises(ValueError, match=f"missing '{missing_key}'"):
        CameraIntrinsicLoader.load()


def test_wrong_k_shape(calibration, calibration_data):
    calibration_data["K"] = np.eye(2)
    np.savez(calibration, **calibration_data)

    with pytest.raises(ValueError, match="K must be 3x3"):
        CameraIntrinsicLoader.load()
