import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
from ultralytics import YOLO


VIDEO_PATH = Path("inputs/input.mp4")
MODEL_PATH = Path("yolo26n.pt")
OUTPUT_DIR = Path("outputs/comparison")
DETECTION_CONFIDENCE = 0.10
MODEL_IMAGE_SIZE = 640
PERSON_CLASS_ID = 0
PREVIEW_SCALE = 0.5


@dataclass(frozen=True)
class TrackerVariant:
    name: str
    config_path: Path
    uses_gmc: bool
    uses_reid: bool
    track_buffer: int


VARIANTS = (
    TrackerVariant(
        name="a_bytetrack_buffer30",
        config_path=Path("configs/bytetrack_buffer30.yaml"),
        uses_gmc=False,
        uses_reid=False,
        track_buffer=30,
    ),
    TrackerVariant(
        name="b_botsort_gmc_buffer30",
        config_path=Path("configs/botsort_gmc_buffer30.yaml"),
        uses_gmc=True,
        uses_reid=False,
        track_buffer=30,
    ),
    TrackerVariant(
        name="c_botsort_gmc_reid_buffer30",
        config_path=Path("configs/botsort_gmc_reid_buffer30.yaml"),
        uses_gmc=True,
        uses_reid=True,
        track_buffer=30,
    ),
    TrackerVariant(
        name="d_botsort_gmc_reid_buffer90",
        config_path=Path("configs/botsort_gmc_reid_buffer90.yaml"),
        uses_gmc=True,
        uses_reid=True,
        track_buffer=90,
    ),
)


def run_variant(variant: TrackerVariant) -> dict[str, int | float | str | bool]:
    model = YOLO(str(MODEL_PATH))
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    video_writer = None
    processed_frames = 0
    total_visible_tracks = 0
    missing_events = 0
    return_events = 0
    previous_visible_ids: set[int] = set()
    last_visible_frame: dict[int, int] = {}
    last_class_name: dict[int, str] = {}
    started_at = perf_counter()

    video_path = OUTPUT_DIR / f"{variant.name}.mp4"
    events_path = OUTPUT_DIR / f"{variant.name}_events.csv"
    predictions_path = OUTPUT_DIR / f"{variant.name}_mot.txt"

    try:
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV 無法開啟影片：{VIDEO_PATH}")

        source_fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        preview_width = int(width * PREVIEW_SCALE)
        preview_height = int(height * PREVIEW_SCALE)

        if source_fps <= 0 or width <= 0 or height <= 0:
            raise RuntimeError("影片的 FPS、寬度或高度資料無效")

        codec = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            str(video_path),
            codec,
            source_fps,
            (preview_width, preview_height),
        )

        if not video_writer.isOpened():
            raise RuntimeError(f"OpenCV 無法建立輸出影片：{video_path}")

        with (
            events_path.open("w", newline="", encoding="utf-8") as events_file,
            predictions_path.open("w", newline="", encoding="utf-8") as predictions_file,
        ):
            events_writer = csv.writer(events_file)
            predictions_writer = csv.writer(predictions_file)
            events_writer.writerow(
                ["frame", "event", "track_id", "class_name", "confidence"]
            )

            print(f"\n開始 {variant.name}", flush=True)

            while True:
                ret, frame = capture.read()

                if not ret:
                    break

                processed_frames += 1
                result = model.track(
                    frame,
                    persist=True,
                    tracker=str(variant.config_path),
                    conf=DETECTION_CONFIDENCE,
                    imgsz=MODEL_IMAGE_SIZE,
                    classes=[PERSON_CLASS_ID],
                    verbose=False,
                )[0]
                boxes = result.boxes
                current_visible_ids: set[int] = set()

                if boxes.id is not None:
                    track_ids = boxes.id.int().cpu().tolist()
                    class_ids = boxes.cls.int().cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    coordinates = boxes.xyxy.cpu().tolist()

                    for track_id, class_id, confidence, xyxy in zip(
                        track_ids,
                        class_ids,
                        confidences,
                        coordinates,
                        strict=True,
                    ):
                        current_visible_ids.add(track_id)
                        class_name = result.names[class_id]
                        x1, y1, x2, y2 = xyxy

                        predictions_writer.writerow(
                            [
                                processed_frames,
                                track_id,
                                f"{x1:.3f}",
                                f"{y1:.3f}",
                                f"{x2 - x1:.3f}",
                                f"{y2 - y1:.3f}",
                                f"{confidence:.6f}",
                                -1,
                                -1,
                                -1,
                            ]
                        )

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

                for track_id in sorted(previous_visible_ids - current_visible_ids):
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
                total_visible_tracks += len(current_visible_ids)

                annotated_frame = result.plot()
                preview_frame = cv2.resize(
                    annotated_frame,
                    (preview_width, preview_height),
                    interpolation=cv2.INTER_AREA,
                )
                video_writer.write(preview_frame)

                if processed_frames == 1 or processed_frames % 250 == 0:
                    elapsed = perf_counter() - started_at
                    print(
                        f"{variant.name}: "
                        f"frame={processed_frames}/{declared_frames}, "
                        f"known IDs={len(last_visible_frame)}, "
                        f"FPS={processed_frames / elapsed:.2f}",
                        flush=True,
                    )

        if processed_frames == 0:
            raise RuntimeError("沒有成功解碼任何 frame")

    finally:
        capture.release()

        if video_writer is not None:
            video_writer.release()

    elapsed = perf_counter() - started_at

    return {
        "variant": variant.name,
        "uses_gmc": variant.uses_gmc,
        "uses_reid": variant.uses_reid,
        "track_buffer": variant.track_buffer,
        "processed_frames": processed_frames,
        "unique_ids": len(last_visible_frame),
        "missing_events": missing_events,
        "return_events": return_events,
        "average_visible_tracks": total_visible_tracks / processed_frames,
        "elapsed_seconds": elapsed,
        "processing_fps": processed_frames / elapsed,
    }


def main() -> None:
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"找不到影片：{VIDEO_PATH}")

    for variant in VARIANTS:
        if not variant.config_path.exists():
            raise FileNotFoundError(f"找不到 tracker config：{variant.config_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "summary.csv"
    fieldnames = [
        "variant",
        "uses_gmc",
        "uses_reid",
        "track_buffer",
        "processed_frames",
        "unique_ids",
        "missing_events",
        "return_events",
        "average_visible_tracks",
        "elapsed_seconds",
        "processing_fps",
    ]

    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        summary_writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        summary_writer.writeheader()

        for variant in VARIANTS:
            summary = run_variant(variant)
            summary_writer.writerow(summary)
            summary_file.flush()
            print("完成：", summary, flush=True)

    print("\n比較摘要：", summary_path)
    print("注意：摘要是診斷 proxy；正式 MOTA/IDF1/HOTA 仍需 ground truth。")


if __name__ == "__main__":
    main()
