import cv2
from arm_control.services.Camera import Camera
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

def test_view_feed():
    """Test if the  camera feed can be viewed."""
    configurator = Configurator()
    camera_cfg = configurator.fetchData(Configurator.CAMERA)
    camera = Camera(camera_cfg)
    camera.open()
    while True:
        frame = camera.getFrames()
        if frame is None:
            print("Failed to capture frame. Exiting.")
            break

        frame_resized = camera.resize_for_preview(frame)

        cv2.imshow(" Camera Feed", frame_resized)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    camera.release()
