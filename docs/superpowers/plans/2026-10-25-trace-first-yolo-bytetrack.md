# Trace-first YOLO + ByteTrack Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an MP4-to-YOLO-to-ByteTrack program while teaching how to trace data, objects, functions, state, lifecycle, and failures.

**Architecture:** Add one executable lesson at a time. Each lesson exposes its inputs, outputs, object types, and lifecycle before adding the next library; observation output and deliberate failure experiments are part of the deliverable rather than extra debugging.

**Tech Stack:** Python, OpenCV, Ultralytics YOLO, ByteTrack, pytest

**Spec:** `README.md` and `CONCEPTS.md`

## Global Constraints

- Run the MP4 version in WSL before creating the Windows webcam version.
- Keep each lesson runnable by itself and small enough to trace from top to bottom.
- Use the pretrained small YOLO model first; custom training is out of scope.
- Do not commit the 80 MB input video, generated videos, model weights, or virtual environment.
- At every stage, identify the data contract, lifecycle, and likely failure boundary.

## Review Focus

- A missing or wrong video path must produce a clear error before frame processing.
- A readable container with an undecodable first frame must not be reported as a successful open.
- End-of-video must exit normally and release `VideoCapture` and `VideoWriter` resources.
- A frame with zero YOLO detections must remain valid input to the tracker and renderer.
- A detection without a track ID must not be displayed as if ByteTrack assigned one.

---

### Task 1: Inspect one OpenCV frame

**Files:**
- Create: `requirements.txt`
- Create: `lesson_01_video_probe.py`
- Create: `tests/test_video_probe.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: path to an MP4 file.
- Produces: `probe_video(path: Path) -> VideoProbe`, containing video metadata and first-frame `shape`/`dtype`.

- [ ] Write tests for a missing path and for the supplied MP4's first readable frame.
- [ ] Run the tests and verify that they fail because `probe_video` does not exist.
- [ ] Create a virtual environment and install only OpenCV and pytest.
- [ ] Implement `probe_video()` with `cv2.VideoCapture`, `read()`, and `try/finally release()`.
- [ ] Print the concrete types and values of `capture`, `ret`, and `frame` in `main()`.
- [ ] Run the targeted tests and the script against `Adobe Express - IMG_2486.mp4`.
- [ ] Deliberately pass a wrong path and explain which check catches it.
- [ ] Commit only source, tests, dependency metadata, and ignore rules.

### Task 2: Trace the complete MP4 lifecycle

**Files:**
- Create: `lesson_02_video_loop.py`
- Create: `tests/test_video_loop.py`

**Interfaces:**
- Consumes: a readable MP4 path.
- Produces: `summarize_video(path: Path) -> VideoSummary` with decoded frame count, width, height, FPS, and duration estimate.

- [ ] Test normal end-of-video and resource release using the supplied MP4.
- [ ] Implement the `while capture.read()` loop without display or inference.
- [ ] Log the first frame, periodic frame numbers, and the final summary.
- [ ] Compare container metadata with the number of frames actually decoded.
- [ ] Commit the independently runnable lesson.

### Task 3: Inspect YOLO detections

**Files:**
- Modify: `requirements.txt`
- Create: `lesson_03_yolo_detections.py`
- Create: `tests/test_detection_view.py`

**Interfaces:**
- Consumes: OpenCV frames and a pretrained small YOLO checkpoint.
- Produces: normalized records with `xyxy`, `confidence`, `class_id`, and `class_name`.

- [ ] Test conversion of empty and populated YOLO `Boxes` into plain records.
- [ ] Install Ultralytics in the existing virtual environment.
- [ ] Run inference on selected frames before processing the full video.
- [ ] Print `Results` and `Boxes` types, shapes, and representative values.
- [ ] Change the confidence threshold and compare false-positive/false-negative behavior.
- [ ] Commit the independently runnable detection lesson.

### Task 4: Observe ByteTrack IDs and state continuity

**Files:**
- Create: `lesson_04_bytetrack.py`
- Create: `tests/test_track_view.py`

**Interfaces:**
- Consumes: sequential YOLO detections from one video stream.
- Produces: records with `frame_index`, `track_id`, `box`, `class`, and `confidence`.

- [ ] Test that detections without IDs are handled separately from confirmed tracks.
- [ ] Enable `tracker="bytetrack.yaml"` with persistence across sequential frames.
- [ ] Log when each ID first appears, continues, disappears, and reappears.
- [ ] Produce an annotated output video while guaranteeing writer release.
- [ ] Inspect one occlusion or disappearance and classify it as normal continuation, fragmentation, or ID switch.
- [ ] Commit the independently runnable tracking lesson.

### Task 5: Read the implementation by following one frame

**Files:**
- Create: `CODE_TRACE.md`

**Interfaces:**
- Consumes: one observed frame and its detection/tracking output from Task 4.
- Produces: a concrete call trace from video read through tracker update to rendering.

- [ ] Record each important function's input, output, side effects, and owned state.
- [ ] Trace the actual ByteTrack `update()` call into prediction, high-score association, low-score association, and state updates.
- [ ] Map runtime objects to `Tracked`, `Lost`, and `Removed` lifecycle transitions.
- [ ] Explain one real failure from the sample video using evidence from logs.
- [ ] Commit the trace document.

### Task 6: Replace MP4 input with Windows webcam input

**Files:**
- Create: `lesson_06_windows_webcam.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: webcam frames from `cv2.VideoCapture(0)` in a Windows Python environment.
- Produces: the same frame/detection/track records used by the MP4 pipeline.

- [ ] Recreate dependencies in a Windows virtual environment rather than copying WSL's environment.
- [ ] Verify webcam open/read/release without YOLO.
- [ ] Reuse the detector/tracker path without changing its data contract.
- [ ] Measure FPS and record the model/input-size tradeoff before Raspberry Pi migration.
- [ ] Document Windows startup and troubleshooting commands.
- [ ] Commit the webcam lesson and updated runbook.

