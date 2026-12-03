import cv2
from zope.interface import implementer
from arm_control.interfaces.ICamera import ICamera
from arm_control.exceptions.DifferentImageSizeError import DifferentImageSizeError

@implementer(ICamera)
class Camera:
    def __init__(self, camera_cfg: dict):
        self.camera_index = camera_cfg.get("camera_index", 0)
        self.width = camera_cfg.get("width", 1280)
        self.height = camera_cfg.get("height", 720)
        self.preview_width = camera_cfg.get("preview_width", 640)
        self.fps = camera_cfg.get("fps", 30)
        self.__capture = None

    def open(self):
        try:
            self.__capture = cv2.VideoCapture(self.camera_index)
            if not self.__capture.isOpened():
                raise RuntimeError(f"Could not open camera index {self.camera_index}")
            self.__setupCamera()
        except Exception as e:
            raise RuntimeError(f"Failed to open camera: {e}")

    def __setupCamera(self):
        try:
            if self.__capture is not None:
                self.__capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.__capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.__capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                self.__capture.set(cv2.CAP_PROP_FPS, self.fps)

                actual_w = int(self.__capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_h = int(self.__capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Requested {self.width}x{self.height}, camera reports {actual_w}x{actual_h}")
                if actual_w != self.width or actual_h != self.height:
                    raise DifferentImageSizeError("WARNING: camera did not accept the requested resolution. "
                          "Update width/height to match what it reports.")
        except Exception as e:
            raise RuntimeError(f"Error setting up camera: {e}")

    def getFrames(self):
        """Capture a frame from the camera."""
        if self.__capture is not None:
            ret, frame = self.__capture.read()
            if not ret:
                print("Failed to grab frame")
                return None
            return frame
        else:
            raise RuntimeError("Camera is not opened.")

    def getCapture(self):
        return self.__capture
    
    def release(self):
        if self.__capture is not None:
            self.__capture.release()
            self.__capture = None

    def resize_for_preview(self, img):
        h, w = img.shape[:2]
        scale = self.preview_width / w
        return cv2.resize(img, (self.preview_width, int(h * scale)))