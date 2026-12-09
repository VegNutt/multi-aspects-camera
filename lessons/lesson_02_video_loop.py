from pathlib import Path

import cv2


video_path = Path("inputs/input.mp4")

if not video_path.exists():
    raise FileNotFoundError(f"找不到影片：{video_path}")

capture = cv2.VideoCapture(str(video_path))

try:
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV 無法開啟影片：{video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("影片寬度：", width)
    print("影片高度：", height)
    print("FPS：", fps)
    print("影片宣告的 frame 數：", declared_frames)

    decoded_frames = 0

    while True:
        ret, frame = capture.read()

        if not ret:
            break

        decoded_frames += 1

        if decoded_frames == 1 or decoded_frames % 100 == 0:
            print(
                "目前 frame：",
                decoded_frames,
                "shape：",
                frame.shape,
            )

    print("實際成功解碼的 frame 數：", decoded_frames)

    if fps > 0:
        duration = decoded_frames / fps
        print("影片長度（秒）：", duration)

finally:
    capture.release()
    print("VideoCapture 已釋放")