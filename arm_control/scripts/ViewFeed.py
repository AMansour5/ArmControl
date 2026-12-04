"""Live camera preview. Press 'q' in the window to quit.

Run from the repo root:  python3 scripts/ViewFeed.py
"""
from arm_control.perception.Camera import Camera
from arm_control.visualization.Viewer import Viewer
from arm_control.utils.Configurator import Configurator

def main():
    camera_cfg = Configurator().fetchData(Configurator.CAMERA)
    camera = Camera(camera_cfg)
    viewer = Viewer("Camera Feed", camera_cfg.get("preview_width", 640))
    camera.open()
    try:
        while True:
            frame = camera.getFrames()
            if frame is None:
                print("Failed to capture frame. Exiting.")
                break
            viewer.show(frame)
            if viewer.shouldClose():
                break
    finally:
        viewer.close()
        camera.release()

if __name__ == "__main__":
    main()