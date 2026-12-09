import pytest

from lessons import lesson_07_webcam as webcam_lesson


class FakeIds:
    def int(self):
        return self

    def cpu(self):
        return self

    def tolist(self) -> list[int]:
        return [3, 8]


class FakeCapture:
    def __init__(self) -> None:
        self.frame = object()
        self.released = False
        self.set_calls: list[tuple[int, float]] = []

    def isOpened(self) -> bool:
        return True

    def read(self):
        return True, self.frame

    def release(self) -> None:
        self.released = True

    def set(self, prop_id: int, value: float) -> bool:
        self.set_calls.append((prop_id, value))
        return True


class FakeResult:
    def __init__(self) -> None:
        self.boxes = type("FakeBoxes", (), {"id": FakeIds()})()
        self.annotated_frame = object()

    def plot(self):
        return self.annotated_frame


class FakeModel:
    def __init__(self) -> None:
        self.result = FakeResult()
        self.track_calls: list[tuple[object, dict]] = []

    def track(self, frame, **kwargs):
        self.track_calls.append((frame, kwargs))
        return [self.result]


def test_open_webcam_uses_working_wsl_v4l2_mjpg_format(monkeypatch) -> None:
    capture = FakeCapture()
    open_calls: list[tuple[int, int]] = []

    def fake_video_capture(camera_index: int, backend: int) -> FakeCapture:
        open_calls.append((camera_index, backend))
        return capture

    monkeypatch.setattr(webcam_lesson.cv2, "VideoCapture", fake_video_capture)

    opened_capture = webcam_lesson.open_webcam()

    assert opened_capture is capture
    assert open_calls == [(0, webcam_lesson.cv2.CAP_V4L2)]
    assert capture.set_calls == [
        (
            webcam_lesson.cv2.CAP_PROP_FOURCC,
            webcam_lesson.cv2.VideoWriter_fourcc(*"MJPG"),
        ),
        (webcam_lesson.cv2.CAP_PROP_FRAME_WIDTH, 640),
        (webcam_lesson.cv2.CAP_PROP_FRAME_HEIGHT, 480),
        (webcam_lesson.cv2.CAP_PROP_FPS, 30),
    ]


def test_build_status_lines_reports_live_tracking_statistics() -> None:
    assert webcam_lesson.build_status_lines(
        visible_ids=2,
        known_ids=7,
        processing_fps=18.456,
    ) == (
        "Visible IDs: 2",
        "Known IDs: 7",
        "Processing FPS: 18.5",
    )


def test_run_webcam_tracks_and_displays_until_q(monkeypatch) -> None:
    model = FakeModel()
    capture = FakeCapture()
    displayed_frames: list[object] = []
    destroyed_windows: list[bool] = []

    monkeypatch.setattr(webcam_lesson.cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(webcam_lesson.cv2, "putText", lambda *args: None)
    monkeypatch.setattr(
        webcam_lesson.cv2,
        "imshow",
        lambda _name, frame: displayed_frames.append(frame),
    )
    monkeypatch.setattr(webcam_lesson.cv2, "waitKey", lambda _delay: ord("q"))
    monkeypatch.setattr(
        webcam_lesson.cv2,
        "destroyAllWindows",
        lambda: destroyed_windows.append(True),
    )

    webcam_lesson.run_webcam(model, capture)

    assert model.track_calls == [
        (
            capture.frame,
            {
                "persist": True,
                "tracker": "bytetrack.yaml",
                "conf": 0.10,
                "imgsz": 640,
                "verbose": False,
            },
        )
    ]
    assert displayed_frames == [model.result.annotated_frame]
    assert capture.released is True
    assert destroyed_windows == [True]


def test_run_webcam_releases_resources_when_tracking_fails(monkeypatch) -> None:
    class FailingModel:
        def track(self, _frame, **_kwargs):
            raise RuntimeError("tracking failed")

    capture = FakeCapture()
    destroyed_windows: list[bool] = []

    monkeypatch.setattr(webcam_lesson.cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(
        webcam_lesson.cv2,
        "destroyAllWindows",
        lambda: destroyed_windows.append(True),
    )

    with pytest.raises(RuntimeError, match="tracking failed"):
        webcam_lesson.run_webcam(FailingModel(), capture)

    assert capture.released is True
    assert destroyed_windows == [True]
