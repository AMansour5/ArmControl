import pytest
import numpy as np
from arm_control.visualization.Viewer import Viewer

def test_resize_keeps_aspect_ratio_when_shrinking():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    resized = Viewer(preview_width=640).resizeForPreview(frame)
    assert resized.shape == (360, 640, 3)


def test_resize_keeps_aspect_ratio_when_enlarging():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    resized = Viewer(preview_width=1280).resizeForPreview(frame)
    assert resized.shape == (720, 1280, 3)


def test_resize_does_not_modify_the_input_frame():
    frame = np.full((360, 640, 3), 7, dtype=np.uint8)
    Viewer(preview_width=320).resizeForPreview(frame)
    assert frame.shape == (360, 640, 3)
    assert int(frame.max()) == 7


def test_resize_accepts_grayscale_frames():
    frame = np.zeros((360, 640), dtype=np.uint8)
    resized = Viewer(preview_width=320).resizeForPreview(frame)
    assert resized.shape == (180, 320)


@pytest.mark.parametrize("width", [0, -5])
def test_non_positive_preview_width_is_rejected(width):
    with pytest.raises(ValueError):
        Viewer(preview_width=width)


def test_quit_key_must_be_one_character():
    with pytest.raises(ValueError):
        Viewer(quit_key="quit")