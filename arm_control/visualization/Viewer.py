import cv2
import numpy as np

class Viewer:
    """Shows frames in a preview window. Display only: no capture, no detection."""

    def __init__(self, window_name: str = "Preview", preview_width: int = 640, quit_key: str = "q"):
        if preview_width <= 0:
            raise ValueError("preview_width must be positive")
        if len(quit_key) != 1:
            raise ValueError("quit_key must be a single character")
        self.window_name = window_name
        self.preview_width = preview_width
        self.quit_key = quit_key

    def resizeForPreview(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of the frame scaled to preview_width, keeping the aspect ratio."""
        height, width = frame.shape[:2]
        scale = self.preview_width / width
        new_height = max(1, int(round(height * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        return cv2.resize(frame, (self.preview_width, new_height), interpolation=interpolation)

    def show(self, frame: np.ndarray) -> None:
        """Resize the frame for preview and display it."""
        cv2.imshow(self.window_name, self.resizeForPreview(frame))

    def shouldClose(self) -> bool:
        """Process window events and report whether the quit key was pressed."""
        return (cv2.waitKey(1) & 0xFF) == ord(self.quit_key)

    def close(self) -> None:
        cv2.destroyWindow(self.window_name)