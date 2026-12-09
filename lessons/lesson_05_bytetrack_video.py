import csv
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO


VIDEO_PATH = Path("inputs/input.mp4")
OUTPUT_VIDEO_PATH = Path("outputs/lesson_05_bytetrack_video.mp4")
OUTPUT_EVENTS_PATH = Path("outputs/lesson_05_track_events.csv")
MODEL_PATH = Path("yolo26n.pt")
DETECTION_CONFIDENCE = 0.10
MODEL_IMAGE_SIZE = 640
TRACKER_CONFIG = "bytetrack.yaml"


if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"找不到影片：{VIDEO_PATH}")

model = YOLO(str(MODEL_PATH))
capture = cv2.VideoCapture(str(VIDEO_PATH))
writer = None
events_file = None
processed_frames = 0
total_tracked_boxes = 0
missing_events = 0
return_events = 0
previous_visible_ids: set[int] = set()
last_visible_frame: dict[int, int] = {}
last_class_name: dict[int, str] = {}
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

    OUTPUT_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO_PATH),
        codec,
        source_fps,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError(f"OpenCV 無法建立輸出影片：{OUTPUT_VIDEO_PATH}")

    events_file = OUTPUT_EVENTS_PATH.open("w", newline="", encoding="utf-8")
    events_writer = csv.writer(events_file)
    events_writer.writerow(
        ["frame", "event", "track_id", "class_name", "confidence"]
    )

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

        processed_frames += 1

        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER_CONFIG,
            conf=DETECTION_CONFIDENCE,
            imgsz=MODEL_IMAGE_SIZE,
            verbose=False,
        )
        result = results[0]
        boxes = result.boxes
        current_visible_ids: set[int] = set()

        if boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
            class_ids = boxes.cls.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()

            for track_id, class_id, confidence in zip(
                track_ids,
                class_ids,
                confidences,
                strict=True,
            ):
                current_visible_ids.add(track_id)
                class_name = result.names[class_id]

                if track_id not in last_visible_frame:
                    events_writer.writerow(
                        [
                            processed_frames,
                            "first_seen",
                            track_id,
                            class_name,
                            f"{confidence:.3f}",
                        ]
                    )
                elif last_visible_frame[track_id] < processed_frames - 1:
                    return_events += 1
                    events_writer.writerow(
                        [
                            processed_frames,
                            "returned_to_output",
                            track_id,
                            class_name,
                            f"{confidence:.3f}",
                        ]
                    )

                last_visible_frame[track_id] = processed_frames
                last_class_name[track_id] = class_name

        disappeared_ids = previous_visible_ids - current_visible_ids

        for track_id in sorted(disappeared_ids):
            missing_events += 1
            events_writer.writerow(
                [
                    processed_frames,
                    "missing_from_output",
                    track_id,
                    last_class_name[track_id],
                    "",
                ]
            )

        previous_visible_ids = current_visible_ids
        total_tracked_boxes += len(current_visible_ids)

        annotated_frame = result.plot()
        writer.write(annotated_frame)

        if processed_frames == 1 or processed_frames % 100 == 0:
            elapsed = perf_counter() - started_at
            processing_fps = processed_frames / elapsed
            print(
                f"frame={processed_frames}/{declared_frames}, "
                f"visible IDs={len(current_visible_ids)}, "
                f"known IDs={len(last_visible_frame)}, "
                f"processing FPS={processing_fps:.2f}",
                flush=True,
            )

    if processed_frames == 0:
        raise RuntimeError("沒有成功解碼任何 frame")

finally:
    capture.release()

    if writer is not None:
        writer.release()

    if events_file is not None:
        events_file.close()


elapsed = perf_counter() - started_at

print("處理完成")
print("實際處理 frame 數：", processed_frames)
print("唯一 track ID 數：", len(last_visible_frame))
print("missing_from_output 事件數：", missing_events)
print("returned_to_output 事件數：", return_events)
print("平均每幀可見 tracked boxes：", f"{total_tracked_boxes / processed_frames:.2f}")
print("總處理時間（秒）：", f"{elapsed:.2f}")
print("平均處理 FPS：", f"{processed_frames / elapsed:.2f}")
print("輸出影片：", OUTPUT_VIDEO_PATH)
print("Track lifecycle 事件：", OUTPUT_EVENTS_PATH)
