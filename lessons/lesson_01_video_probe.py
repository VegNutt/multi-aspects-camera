from pathlib import Path

import cv2


video_path = Path("inputs/input.mp4")

if not video_path.exists():
    raise FileNotFoundError(f"找不到影片：{video_path}")

capture = cv2.VideoCapture(str(video_path))

try:
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV 無法開啟影片：{video_path}")

    ret, frame = capture.read()

    print("ret 的值：", ret)
    print("ret 的型別：", type(ret))
    print("frame 的型別：", type(frame))

    if not ret or frame is None:
        raise RuntimeError("影片已開啟，但無法解碼第一個 frame")

    print("frame.shape：", frame.shape)
    print("frame.dtype：", frame.dtype)
    print("左上角 pixel：", frame[0, 0])

finally:
    capture.release()
    print("release 後是否開啟：", capture.isOpened())