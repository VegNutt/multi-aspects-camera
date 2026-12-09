from pathlib import Path

import cv2
from ultralytics import YOLO


VIDEO_PATH = Path("inputs/input.mp4")
OUTPUT_PATH = Path("outputs/lesson_03_first_frame.jpg")
MODEL_NAME = "yolo26n.pt"
CONFIDENCE_THRESHOLD = 0.25


if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"找不到影片：{VIDEO_PATH}")

capture = cv2.VideoCapture(str(VIDEO_PATH))

try:
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV 無法開啟影片：{VIDEO_PATH}")

    ret, frame = capture.read()

    if not ret or frame is None:
        raise RuntimeError("影片已開啟，但無法解碼第一個 frame")

    print("frame 型別：", type(frame))
    print("frame shape：", frame.shape)

finally:
    capture.release()
    print("VideoCapture 已釋放")


model = YOLO(MODEL_NAME)

print("model 型別：", type(model))

results = model(
    frame,
    conf=CONFIDENCE_THRESHOLD,
    verbose=False,
)

print("results 型別：", type(results))
print("results 數量：", len(results))

result = results[0]
boxes = result.boxes

print("result 型別：", type(result))
print("boxes 型別：", type(boxes))
print("偵測框數量：", len(boxes))

if len(boxes) == 0:
    print("第一個 frame 沒有高於 confidence threshold 的 detection")
else:
    print("xyxy shape：", boxes.xyxy.shape)
    print("conf shape：", boxes.conf.shape)
    print("cls shape：", boxes.cls.shape)

    for index in range(min(5, len(boxes))):
        xyxy = boxes.xyxy[index].cpu().tolist()
        confidence = float(boxes.conf[index].cpu())
        class_id = int(boxes.cls[index].cpu())
        class_name = result.names[class_id]

        print(
            f"detection {index}: "
            f"class={class_name}, "
            f"confidence={confidence:.3f}, "
            f"xyxy={xyxy}"
        )

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
annotated_frame = result.plot()

if not cv2.imwrite(str(OUTPUT_PATH), annotated_frame):
    raise RuntimeError(f"無法寫入圖片：{OUTPUT_PATH}")

print("標註結果已儲存：", OUTPUT_PATH)
