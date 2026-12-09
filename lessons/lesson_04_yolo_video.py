from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO


VIDEO_PATH = Path("inputs/input.mp4")
OUTPUT_PATH = Path("outputs/lesson_04_yolo_video.mp4")
MODEL_PATH = Path("yolo26n.pt")
CONFIDENCE_THRESHOLD = 0.25
MODEL_IMAGE_SIZE = 640


if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"找不到影片：{VIDEO_PATH}")

model = YOLO(str(MODEL_PATH))
capture = cv2.VideoCapture(str(VIDEO_PATH))
writer = None
processed_frames = 0
total_detections = 0
started_at = perf_counter()

try:
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV 無法開啟影片：{VIDEO_PATH}")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if source_fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("影片的 FPS、寬度或高度資料無效")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        codec,
        source_fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(f"OpenCV 無法建立輸出影片：{OUTPUT_PATH}")

    print(
        f"輸入：{width}x{height}, "
        f"FPS={source_fps:.3f}, "
        f"宣告 frame 數={declared_frames}",
        flush=True,
    )

    while True:
        ret, frame = capture.read()

        if not ret:
            break

        results = model(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=MODEL_IMAGE_SIZE,
            verbose=False,
        )
        result = results[0]
        detection_count = len(result.boxes)
        annotated_frame = result.plot()

        writer.write(annotated_frame)

        processed_frames += 1
        total_detections += detection_count

        if processed_frames == 1 or processed_frames % 100 == 0:
            elapsed = perf_counter() - started_at
            processing_fps = processed_frames / elapsed
            print(
                f"frame={processed_frames}/{declared_frames}, "
                f"detections={detection_count}, "
                f"processing FPS={processing_fps:.2f}",
                flush=True,
            )

    if processed_frames == 0:
        raise RuntimeError("沒有成功解碼任何 frame")

finally:
    capture.release()

    if writer is not None:
        writer.release()


elapsed = perf_counter() - started_at
average_detections = total_detections / processed_frames

print("處理完成")
print("實際處理 frame 數：", processed_frames)
print("平均每幀 detections：", f"{average_detections:.2f}")
print("總處理時間（秒）：", f"{elapsed:.2f}")
print("平均處理 FPS：", f"{processed_frames / elapsed:.2f}")
print("輸出影片：", OUTPUT_PATH)
