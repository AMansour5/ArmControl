import cv2
import time
import threading
import mediapipe as mp
from pathlib import Path

def draw_detections(frame, result):
    height, width = frame.shape[:2]
    connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    for hand_landmarks in result.hand_landmarks:
        points = [
            (
                min(max(int(landmark.x * width), 0), width - 1),
                min(max(int(landmark.y * height), 0), height - 1),
            )
            for landmark in hand_landmarks
        ]

        for connection in connections:
            cv2.line(
                frame,
                points[connection.start],
                points[connection.end],
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        for point in points:
            cv2.circle(frame, point, 4, (0, 0, 255), -1, cv2.LINE_AA)

    cv2.putText(
        frame,
        f"Hands detected: {len(result.hand_landmarks)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return frame

def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Could not open camera index 0")

    result_lock = threading.Lock()
    latest_result = [None]

    def on_result(result, output_image, timestamp_ms):
        with result_lock:
            latest_result[0] = result

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(Path(__file__).with_name("hand_landmarker.task"))
        ),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=on_result,
    )

    start_time = time.monotonic()
    timestamp_ms = 0
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while capture.isOpened():
                ret, frame = capture.read()
                if not ret:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                timestamp_ms = max(
                    timestamp_ms + 1,
                    int((time.monotonic() - start_time) * 1000),
                )
                landmarker.detect_async(mp_image, timestamp_ms)

                with result_lock:
                    result = latest_result[0]
                if result is not None:
                    draw_detections(frame, result)

                cv2.imshow("Hand Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
