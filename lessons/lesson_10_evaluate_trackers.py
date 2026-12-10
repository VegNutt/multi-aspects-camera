"""
Lesson 10: 正式量化評測 6 組 Tracker — 驗證「讀取馬達角度補償鏡頭晃動 (Motor FK)」的效能與準確度！

讀取 Lesson 09 自動產生的機械手臂移動與遮擋資料集：
- 影片      ：outputs/arm_benchmark/arm_benchmark_raw.mp4
- 標準答案  ：outputs/arm_benchmark/gt.txt
- 馬達角度檔：outputs/arm_benchmark/joint_states.csv (僅讀取 4 顆 Servo 角度做純運動學推算)

同場 PK 的 6 組選手 (使用完全相同的 YOLO 偵測結果，並獨立計時純 Tracker CPU 耗時 ms/frame！)：
1. ByteTrack (無補償, buf=30)
2. ByteTrack + 馬達角度補償 (Motor FK, buf=30)      <-- 新增！零光流超高速補償
3. BoT-SORT + 光流 GMC (sparseOptFlow, buf=30)
4. BoT-SORT + 光流 GMC (sparseOptFlow, buf=90)
5. Norfair (無補償, buf=30)
6. Norfair + 馬達角度補償 (Motor FK, buf=30)        <-- 新增！世界桌面座標系追蹤

輸出成果：
- outputs/arm_benchmark/comparison_metrics.csv
- outputs/arm_benchmark/comparison_report.md
- outputs/arm_benchmark/quad_tracker_comparison.mp4 (精選 4 組代表選手四宮格對照影片，已自動轉 H.264)
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from typing import Any

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import norfair
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

from arm_control.motor_motion_compensation import (
    WORLD_BOX_IOU_DISTANCE,
    MotorCompensatedByteTracker,
    MotorFKTransformation,
    load_servo_transformations_from_csv,
)


BENCHMARK_DIR = Path("outputs/arm_benchmark")
RAW_VIDEO_PATH = BENCHMARK_DIR / "arm_benchmark_raw.mp4"
GT_PATH = BENCHMARK_DIR / "gt.txt"
JOINTS_CSV_PATH = BENCHMARK_DIR / "joint_states.csv"
MODEL_PATH = Path("yolo11s.pt")

SPORTS_BALL_CLASS_ID = 32
DETECTION_CONF = 0.15
IOU_EVAL_THRESHOLD = 0.50


@dataclass
class BoxRecord:
    track_id: int
    xywh: tuple[float, float, float, float]  # (left, top, width, height)
    score: float = 1.0

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        x, y, w, h = self.xywh
        return (x, y, x + w, y + h)


def compute_iou_xywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1e-9, union)


def load_ground_truth(gt_path: Path) -> tuple[dict[int, list[BoxRecord]], set[int]]:
    gt_by_frame: dict[int, list[BoxRecord]] = defaultdict(list)
    unique_gt_ids: set[int] = set()
    with gt_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row:
                continue
            frame_idx = int(row[0])
            gt_id = int(row[1])
            x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
            gt_by_frame[frame_idx].append(BoxRecord(track_id=gt_id, xywh=(x, y, w, h)))
            unique_gt_ids.add(gt_id)
    return gt_by_frame, unique_gt_ids


def evaluate_mot_metrics(
    gt_by_frame: dict[int, list[BoxRecord]],
    pred_by_frame: dict[int, list[BoxRecord]],
    total_frames: int,
    iou_thresh: float = IOU_EVAL_THRESHOLD,
) -> dict[str, int | float]:
    total_gt = 0
    total_pred = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_matches = 0
    total_match_iou = 0.0

    last_matched_pred_for_gt: dict[int, int] = {}
    prev_frame_active_pair: dict[int, int] = {}
    gt_was_tracked_prev_frame: dict[int, bool] = defaultdict(bool)
    gt_ever_tracked: set[int] = set()
    total_frag = 0

    unique_gt_ids: set[int] = set()
    unique_pred_ids: set[int] = set()
    pair_overlap_counts: dict[tuple[int, int], int] = defaultdict(int)

    for frame_idx in range(1, total_frames + 1):
        gts = gt_by_frame.get(frame_idx, [])
        preds = pred_by_frame.get(frame_idx, [])
        total_gt += len(gts)
        total_pred += len(preds)

        for g in gts:
            unique_gt_ids.add(g.track_id)
        for p in preds:
            unique_pred_ids.add(p.track_id)

        matched_gt_indices: set[int] = set()
        matched_pred_indices: set[int] = set()
        frame_matches: list[tuple[int, int, float]] = []

        pred_idx_by_id = {p.track_id: idx for idx, p in enumerate(preds)}
        for g_idx, g in enumerate(gts):
            prev_pid = prev_frame_active_pair.get(g.track_id)
            if prev_pid is not None and prev_pid in pred_idx_by_id:
                p_idx = pred_idx_by_id[prev_pid]
                if p_idx not in matched_pred_indices:
                    iou_val = compute_iou_xywh(g.xywh, preds[p_idx].xywh)
                    if iou_val >= iou_thresh:
                        matched_gt_indices.add(g_idx)
                        matched_pred_indices.add(p_idx)
                        frame_matches.append((g_idx, p_idx, iou_val))

        rem_g = [i for i in range(len(gts)) if i not in matched_gt_indices]
        rem_p = [j for j in range(len(preds)) if j not in matched_pred_indices]
        if rem_g and rem_p:
            cost = np.ones((len(rem_g), len(rem_p)), dtype=np.float64) * 1e6
            iou_mat = np.zeros((len(rem_g), len(rem_p)), dtype=np.float64)
            for ri, gi in enumerate(rem_g):
                for cj, pj in enumerate(rem_p):
                    val = compute_iou_xywh(gts[gi].xywh, preds[pj].xywh)
                    iou_mat[ri, cj] = val
                    if val >= iou_thresh:
                        cost[ri, cj] = 1.0 - val
            row_ind, col_ind = linear_sum_assignment(cost)
            for ri, cj in zip(row_ind, col_ind):
                if cost[ri, cj] < 1e5:
                    gi, pj = rem_g[ri], rem_p[cj]
                    matched_gt_indices.add(gi)
                    matched_pred_indices.add(pj)
                    frame_matches.append((gi, pj, float(iou_mat[ri, cj])))

        current_active_pair: dict[int, int] = {}
        matched_gt_ids_this_frame: set[int] = set()

        for gi, pj, iou_val in frame_matches:
            gid = gts[gi].track_id
            pid = preds[pj].track_id
            matched_gt_ids_this_frame.add(gid)
            current_active_pair[gid] = pid
            total_matches += 1
            total_match_iou += iou_val
            pair_overlap_counts[(gid, pid)] += 1

            if gid in last_matched_pred_for_gt and last_matched_pred_for_gt[gid] != pid:
                total_idsw += 1
            last_matched_pred_for_gt[gid] = pid

            if gid in gt_ever_tracked and not gt_was_tracked_prev_frame[gid]:
                total_frag += 1
            gt_ever_tracked.add(gid)

        for g in gts:
            gt_was_tracked_prev_frame[g.track_id] = g.track_id in matched_gt_ids_this_frame

        prev_frame_active_pair = current_active_pair
        total_fn += len(gts) - len(frame_matches)
        total_fp += len(preds) - len(frame_matches)

    gt_list = sorted(unique_gt_ids)
    pred_list = sorted(unique_pred_ids)
    idtp = 0
    if gt_list and pred_list:
        id_cost = np.zeros((len(gt_list), len(pred_list)), dtype=np.float64)
        for i, gid in enumerate(gt_list):
            for j, pid in enumerate(pred_list):
                id_cost[i, j] = -pair_overlap_counts.get((gid, pid), 0)
        r_ind, c_ind = linear_sum_assignment(id_cost)
        for i, j in zip(r_ind, c_ind):
            idtp += int(-id_cost[i, j])

    idfn = total_gt - idtp
    idfp = total_pred - idtp
    idf1 = (2.0 * idtp) / max(1.0, 2.0 * idtp + idfp + idfn)
    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1.0, float(total_gt))
    motp = total_match_iou / max(1, total_matches)

    return {
        "MOTA": mota * 100.0,
        "IDF1": idf1 * 100.0,
        "MOTP_IoU": motp * 100.0,
        "IDSW": total_idsw,
        "Frag": total_frag,
        "FP": total_fp,
        "FN": total_fn,
        "Unique_IDs": len(unique_pred_ids),
        "GT_Boxes": total_gt,
    }


def precompute_yolo_detections(frames: list[np.ndarray]) -> tuple[list[Any], float]:
    """
    預先用同一顆 YOLO 模型跑完所有影格的偵測框 (Boxes)，確保：
    1. 6 組 Tracker 吃到 100% 完全相同的偵測輸入，不會因 GPU 浮點數微差產生偏差。
    2. 可以精確分離出「純 Tracker + 運動補償演算法在 CPU 上的真實耗時 (ms/frame)」，直接評估未來上 Raspberry Pi 的算力差距！
    """
    model = YOLO(str(MODEL_PATH))
    # 暖機一幀排除 CUDA 初始化時間
    _ = model.predict(frames[0], conf=DETECTION_CONF, imgsz=640, classes=[SPORTS_BALL_CLASS_ID], verbose=False)

    boxes_per_frame: list[Any] = []
    t0 = perf_counter()
    for frm in frames:
        res = model.predict(frm, conf=DETECTION_CONF, imgsz=640, classes=[SPORTS_BALL_CLASS_ID], verbose=False)[0]
        boxes_per_frame.append(res.boxes.cpu().numpy())
    yolo_sec = perf_counter() - t0
    yolo_ms = (yolo_sec / len(frames)) * 1000.0
    return boxes_per_frame, yolo_ms


def run_byte_or_botsort(
    frames: list[np.ndarray],
    yolo_boxes: list[Any],
    config_path: Path,
    motor_transforms: dict[int, MotorFKTransformation] | None = None,
) -> tuple[dict[int, list[BoxRecord]], float]:
    cfg_dict = YAML.load(str(config_path))
    args = IterableSimpleNamespace(**cfg_dict)

    if motor_transforms is not None:
        tracker = MotorCompensatedByteTracker(args=args)
    elif cfg_dict["tracker_type"] == "botsort":
        tracker = BOTSORT(args=args)
    else:
        tracker = BYTETracker(args=args)

    pred_by_frame: dict[int, list[BoxRecord]] = defaultdict(list)

    t0 = perf_counter()
    for idx, (frm, det_boxes) in enumerate(zip(frames, yolo_boxes), start=1):
        if isinstance(tracker, MotorCompensatedByteTracker) and motor_transforms is not None:
            tracker.set_frame_transform(motor_transforms[idx])
        tracks = tracker.update(det_boxes, img=frm)
        # tracks shape: (N, 8) -> [x1, y1, x2, y2, track_id, score, cls, idx]
        for row in tracks:
            x1, y1, x2, y2, tid, score = float(row[0]), float(row[1]), float(row[2]), float(row[3]), int(row[4]), float(row[5])
            pred_by_frame[idx].append(
                BoxRecord(track_id=tid, xywh=(x1, y1, x2 - x1, y2 - y1), score=score)
            )
    tracker_ms = ((perf_counter() - t0) / len(frames)) * 1000.0
    return pred_by_frame, tracker_ms


def run_norfair(
    yolo_boxes: list[Any],
    motor_transforms: dict[int, MotorFKTransformation] | None = None,
) -> tuple[dict[int, list[BoxRecord]], float]:
    nf_tracker = norfair.Tracker(
        distance_function=WORLD_BOX_IOU_DISTANCE,
        distance_threshold=0.80,
        hit_counter_max=30,
        initialization_delay=1,
    )
    pred_by_frame: dict[int, list[BoxRecord]] = defaultdict(list)

    t0 = perf_counter()
    for idx, det_boxes in enumerate(yolo_boxes, start=1):
        nf_dets: list[norfair.Detection] = []
        if len(det_boxes) > 0:
            for conf, (x1, y1, x2, y2) in zip(det_boxes.conf, det_boxes.xyxy):
                if float(conf) >= 0.25:
                    pts = np.array([[float(x1), float(y1)], [float(x2), float(y2)]], dtype=np.float64)
                    scores = np.array([float(conf), float(conf)], dtype=np.float64)
                    nf_dets.append(norfair.Detection(points=pts, scores=scores))

        coord_tf = motor_transforms[idx] if motor_transforms is not None else None
        tracked_objs = nf_tracker.update(detections=nf_dets, coord_transformations=coord_tf)

        for obj in tracked_objs:
            if obj.id is None or not any(obj.live_points):
                continue
            # obj.estimate 自動透過 coord_tf.abs_to_rel 轉回當幀相機像素座標！
            est = obj.estimate
            xs = [float(est[0, 0]), float(est[1, 0])]
            ys = [float(est[0, 1]), float(est[1, 1])]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            if x2 > x1 and y2 > y1:
                pred_by_frame[idx].append(
                    BoxRecord(track_id=int(obj.id), xywh=(x1, y1, x2 - x1, y2 - y1))
                )
    tracker_ms = ((perf_counter() - t0) / len(yolo_boxes)) * 1000.0
    return pred_by_frame, tracker_ms


def render_quad_comparison_video(
    frames: list[np.ndarray],
    selected_names: list[str],
    all_preds: dict[str, dict[int, list[BoxRecord]]],
    metrics_map: dict[str, dict[str, int | float]],
    output_path: Path,
) -> None:
    h, w = frames[0].shape[:2]
    half_w, half_h = w // 2, h // 2
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))

    palette = [
        (80, 255, 80),
        (0, 200, 255),
        (255, 140, 60),
        (180, 105, 255),
        (80, 110, 255),
        (255, 255, 80),
    ]

    try:
        for f_idx, base_frame in enumerate(frames, start=1):
            tiles: list[np.ndarray] = []
            for name in selected_names:
                canvas = base_frame.copy()
                for box in all_preds[name].get(f_idx, []):
                    x1, y1, x2, y2 = map(int, box.xyxy)
                    col = palette[(box.track_id - 1) % len(palette)]
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(
                        canvas,
                        f"ID:{box.track_id}",
                        (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        col,
                        2,
                        cv2.LINE_AA,
                    )
                m = metrics_map[name]
                canvas[4:62, 6:634] = (canvas[4:62, 6:634].astype(np.float32) * 0.28).astype(np.uint8)
                cv2.putText(
                    canvas,
                    name,
                    (12, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (80, 230, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    f"MOTP:{m['MOTP_IoU']:.1f}% | IDF1:{m['IDF1']:.1f}% | IDSW:{m['IDSW']} | CPU:{m['Tracker_ms']:.2f}ms",
                    (12, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (120, 255, 120),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(cv2.resize(canvas, (half_w, half_h), interpolation=cv2.INTER_AREA))

            top = np.hstack([tiles[0], tiles[1]])
            bottom = np.hstack([tiles[2], tiles[3]])
            writer.write(np.vstack([top, bottom]))
    finally:
        writer.release()

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        tmp = output_path.with_name(f"_h264_{output_path.name}")
        res = subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(output_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
            check=False,
        )
        if res.returncode == 0 and tmp.exists():
            tmp.replace(output_path)


def main() -> None:
    if not RAW_VIDEO_PATH.exists() or not GT_PATH.exists() or not JOINTS_CSV_PATH.exists():
        raise FileNotFoundError("請先執行 lesson_09_generate_arm_benchmark.py 產生測試影片、gt.txt 與 joint_states.csv")

    cap = cv2.VideoCapture(str(RAW_VIDEO_PATH))
    frames: list[np.ndarray] = []
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        frames.append(frm)
    cap.release()
    total_frames = len(frames)
    print(f"已載入測試影片：{RAW_VIDEO_PATH} (共 {total_frames} 幀)")

    gt_by_frame, unique_gt_ids = load_ground_truth(GT_PATH)
    motor_tfs = load_servo_transformations_from_csv(JOINTS_CSV_PATH, fovy_deg=62.0)
    print(f"已載入純馬達角度正向運動學轉換器 (共 {len(motor_tfs)} 幀 Servo 狀態)")

    print("正在預先執行 YOLO 偵測 (確保 6 組 Tracker 接收 100% 相同偵測框並分離 CPU 耗時) ...", flush=True)
    yolo_boxes, yolo_ms = precompute_yolo_detections(frames)
    print(f"YOLO 平均推論耗時: {yolo_ms:.2f} ms/frame\n")

    experiments: list[tuple[str, str, Path | None, bool]] = [
        ("1. ByteTrack (無補償, buf=30)", "byte", Path("configs/bytetrack_buffer30.yaml"), False),
        ("2. ByteTrack + 馬達角度補償 (Motor FK)", "byte", Path("configs/bytetrack_buffer30.yaml"), True),
        ("3. BoT-SORT + 光流 GMC (buf=30)", "byte", Path("configs/botsort_gmc_buffer30.yaml"), False),
        ("4. BoT-SORT + 光流 GMC (buf=90)", "byte", Path("configs/botsort_gmc_buffer90.yaml"), False),
        ("5. Norfair (無補償, buf=30)", "norfair", None, False),
        ("6. Norfair + 馬達角度補償 (Motor FK)", "norfair", None, True),
    ]

    all_preds: dict[str, dict[int, list[BoxRecord]]] = {}
    metrics_map: dict[str, dict[str, int | float]] = {}

    for name, family, cfg_path, use_motor in experiments:
        tfs = motor_tfs if use_motor else None
        if family == "byte":
            assert cfg_path is not None
            preds, tracker_ms = run_byte_or_botsort(frames, yolo_boxes, cfg_path, motor_transforms=tfs)
        else:
            preds, tracker_ms = run_norfair(yolo_boxes, motor_transforms=tfs)

        m = evaluate_mot_metrics(gt_by_frame, preds, total_frames)
        m["Tracker_ms"] = tracker_ms
        m["Total_FPS"] = 1000.0 / (yolo_ms + tracker_ms)
        all_preds[name] = preds
        metrics_map[name] = m
        print(
            f"{name}\n"
            f"  -> IDF1={m['IDF1']:.1f}% | MOTA={m['MOTA']:.1f}% | MOTP={m['MOTP_IoU']:.1f}% | "
            f"IDSW={m['IDSW']} | Frag={m['Frag']} | IDs={m['Unique_IDs']}/3 | "
            f"Tracker CPU={tracker_ms:.2f} ms/frame (Total {m['Total_FPS']:.1f} FPS)\n",
            flush=True,
        )

    csv_path = BENCHMARK_DIR / "comparison_metrics.csv"
    md_path = BENCHMARK_DIR / "comparison_report.md"
    quad_video_path = BENCHMARK_DIR / "quad_tracker_comparison.mp4"

    fields = ["Tracker", "IDF1", "MOTA", "MOTP_IoU", "IDSW", "Frag", "Unique_IDs", "FP", "FN", "Tracker_CPU_ms", "Total_FPS"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)
        for name, m in metrics_map.items():
            writer.writerow([
                name,
                f"{m['IDF1']:.2f}",
                f"{m['MOTA']:.2f}",
                f"{m['MOTP_IoU']:.2f}",
                m["IDSW"],
                m["Frag"],
                m["Unique_IDs"],
                m["FP"],
                m["FN"],
                f"{m['Tracker_ms']:.3f}",
                f"{m['Total_FPS']:.1f}",
            ])

    md_lines = [
        "# 機械手臂移動鏡頭 + 遮擋場景：光流 GMC vs 馬達角度補償 (Motor FK) 正式量化評測報告",
        "",
        "## 1. 測試資料集與補償原理",
        f"- **模擬平台**：MuJoCo 3D (`SO-ARM100` 5 軸伺服桌面機械手臂 + 腕部 `640x480` Eye-in-Hand 虛擬相機)",
        f"- **總影格數**：`{total_frames}` 幀 (`30 FPS`，共 12 秒，含完整障礙物遮擋與最後 4 秒高頻甩頭抽搐測試)",
        "- **馬達角度正向運動學補償 (`motor_motion_compensation.py`)**：",
        "  - **不讀取模擬器上帝相機座標**，僅讀取 4 顆 Servo 關節角度 (`rotation`, `pitch`, `elbow`, `wrist_pitch`)，以純 NumPy 正向運動學推導手腕相機位姿變化，完全相容未來實體手臂 + Raspberry Pi。",
        "",
        "## 2. 六組 Tracker 正式量化指標比較表 (IoU 門檻 = 0.50)",
        "",
        "| Tracker 方案 | IDF1 (%) ↑ | MOTA (%) ↑ | MOTP 框貼合度 (%) ↑ | ID Switch ↓ | Frag ↓ | 總 ID 數 (真實=3) | FP ↓ | FN ↓ | 純 Tracker CPU 耗時 (ms/幀) ↓ | 總 FPS ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in metrics_map.items():
        md_lines.append(
            f"| {name} | **{m['IDF1']:.1f}** | **{m['MOTA']:.1f}** | **{m['MOTP_IoU']:.1f}** | "
            f"**{m['IDSW']}** | {m['Frag']} | {m['Unique_IDs']} | {m['FP']} | {m['FN']} | "
            f"**{m['Tracker_ms']:.2f} ms** | {m['Total_FPS']:.1f} |"
        )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 四宮格精選最具代表性的 4 組對決：ByteTrack 無補償 vs ByteTrack+馬達補償 vs BoT-SORT+光流GMC vs Norfair+馬達補償
    quad_selected = [
        "1. ByteTrack (無補償, buf=30)",
        "2. ByteTrack + 馬達角度補償 (Motor FK)",
        "3. BoT-SORT + 光流 GMC (buf=30)",
        "6. Norfair + 馬達角度補償 (Motor FK)",
    ]
    print("正在合成四宮格對決影片 (quad_tracker_comparison.mp4, H.264) ...", flush=True)
    render_quad_comparison_video(frames, quad_selected, all_preds, metrics_map, quad_video_path)
    print("全部完成！")


if __name__ == "__main__":
    main()
