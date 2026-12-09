import sys
from time import perf_counter

import cv2
from ultralytics import YOLO


CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_FOURCC = "MJPG"
MODEL_PATH = "yolo26n.pt"
DETECTION_CONFIDENCE = 0.10
MODEL_IMAGE_SIZE = 640
TRACKER_CONFIG = "bytetrack.yaml"
WINDOW_NAME = "YOLO + ByteTrack Webcam"


def open_webcam() -> cv2.VideoCapture:
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    capture = cv2.VideoCapture(CAMERA_INDEX, backend)
    capture.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*CAMERA_FOURCC),
    )
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    capture.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    return capture


def build_status_lines(
    visible_ids: int,
    known_ids: int,
    processing_fps: float,
) -> tuple[str, str, str]:
    return (
        f"Visible IDs: {visible_ids}",
        f"Known IDs: {known_ids}",
        f"Processing FPS: {processing_fps:.1f}",
    )


def draw_status(frame, status_lines: tuple[str, ...]) -> None:
    for line_number, line in enumerate(status_lines):
        cv2.putText(
            frame,
            line,
            (20, 35 + line_number * 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def run_webcam(model: YOLO, capture: cv2.VideoCapture) -> None:
    known_ids: set[int] = set()

    try:
        if not capture.isOpened():
            raise RuntimeError(
                f"OpenCV 無法開啟 Webcam index {CAMERA_INDEX}；"
                "若電腦有多個鏡頭，請依序嘗試 1、2"
            )

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        print("Webcam 已開啟；按 q 或 Esc 結束", flush=True)

        while True:
            frame_started_at = perf_counter()
            ret, frame = capture.read()

            if not ret:
                raise RuntimeError("無法從 Webcam 讀取畫面")

            result = model.track(
                frame,
                persist=True,
                tracker=TRACKER_CONFIG,
                conf=DETECTION_CONFIDENCE,
                imgsz=MODEL_IMAGE_SIZE,
                verbose=False,
            )[0]

            current_ids: set[int] = set()

            if result.boxes.id is not None:
                current_ids = set(result.boxes.id.int().cpu().tolist())
                known_ids.update(current_ids)

            annotated_frame = result.plot()
            elapsed = perf_counter() - frame_started_at
            processing_fps = 1.0 / max(elapsed, 0.000001)
            status_lines = build_status_lines(
                visible_ids=len(current_ids),
                known_ids=len(known_ids),
                processing_fps=processing_fps,
            )
            draw_status(annotated_frame, status_lines)

            cv2.imshow(WINDOW_NAME, annotated_frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    model = YOLO(MODEL_PATH)
    capture = open_webcam()
    run_webcam(model, capture)


if __name__ == "__main__":
    main()
