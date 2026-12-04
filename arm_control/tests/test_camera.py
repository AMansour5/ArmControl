from arm_control.perception.Camera import Camera
from arm_control.utils.Configurator import Configurator

def test_camera_open():
    """Test if the  camera can be opened successfully."""
    configurator = Configurator()
    camera_cfg = configurator.fetchData(Configurator.CAMERA)
    camera = Camera(camera_cfg)
    camera.open()
    capture = camera.getCapture()
    assert capture is not None and capture.isOpened(), "Failed to open  camera."
    camera.release()

def test_frame_capture():
    """Test if a frame can be captured from the  camera."""
    configurator = Configurator()
    camera_cfg = configurator.fetchData(Configurator.CAMERA)
    camera = Camera(camera_cfg)
    camera.open()
    frame = camera.getFrames()
    assert frame is not None, "Failed to capture frame."
    camera.release()
