"""
Lesson 11: 全即時互動展示主程式 — 自由切換 4 種 Tracker / YOLO-ONNX 模型 / 3D 彈跳球 / 髒亂雜物桌面！

【專為現場 Demo 給教授看設計的即時快捷鍵】：
- 按 [1] : 切換為 `1. ByteTrack (無補償)`             -> 觀察晃動時框容易落後
- 按 [2] : 切換為 `2. ByteTrack + 馬達補償 (Motor FK)` -> 預設主力！零光流、3D 彈跳與雜物下皆超穩！
- 按 [3] : 切換為 `3. BoT-SORT + 光流 GMC`            -> 觀察左上角 Tracker CPU 耗時飆高 10 倍！
- 按 [4] : 切換為 `4. Norfair + 平面補償 (z=0.046m)`   -> 在平面很穩，但按 [b] 開啟 3D 彈跳後框會因高度視差歪掉！
- 按 [m] : 切換偵測模型 `yolo26n.pt (GPU)` <-> `yolo26n.onnx (純 CPU 樹莓派模式)`
- 按 [b] : 即時開／關「球在半空中 3D 上下彈跳 (Z=5~28cm)」！
- 按 [t] : 即時開／關「髒亂堆滿立體雜物桌面 (Clutter)」！
- 按 [g] : 故意猛甩一下機械手臂 (Shake Jolt)，現場測試防震能力！
- [滑鼠左鍵點球] 或按 [n] : 鎖定指定球 ID | 按 [w]/[s] : 調整手臂前後跟隨距離 | 按 [c] : 解除鎖定 | 按 [q] : 離開
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import norfair
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

from arm_control.auto_calibrate_servos import DEFAULT_CALIB_PATH
from arm_control.motor_motion_compensation import (
    WORLD_BOX_IOU_DISTANCE,
    MotorCompensatedByteTracker,
    MotorFKTransformation,
    so_arm100_camera_fk,
    warp_xyxy_by_motor_fk,
)
from arm_control.robot_arm_hal import ArmJointState, create_arm_hal
from arm_control.target_recovery_reid import SmartTargetLockManager
from arm_control.urdf_kinematics import URDFKinematicsChain
from lessons.lesson_08_target_lock_servo import DetectedBox


WINDOW_NAME = "Lesson 11 - Live Interactive Demo (Press 1/2/3/4 Switch Tracker, b=Bounce, t=Clutter)"

TRACKER_MODES = {
    1: "1:ByteTrack(No-Comp)",
    2: "2:ByteTrack+MotorFK",
    3: "3:BoT-SORT+OptFlow",
    4: "4:Norfair+FlatPlaneFK",
}


class LiveSwitchableTracker:
    """封裝 4 種可即時按鍵 (1~4) 熱切換的 Tracker，並獨立計時純 Tracker CPU 毫秒數！"""

    def __init__(self, initial_mode: int = 2) -> None:
        self.mode = initial_mode
        bt_dict = dict(YAML.load("configs/bytetrack_buffer30.yaml"))
        # 即時互動場景中球會貼近鏡頭高速掠過：略放寬 IoU 配對門檻 (0.80->0.90) 並延長記憶 (30->60 幀) 防止近距高速斷 ID
        bt_dict["match_thresh"] = 0.90
        bt_dict["track_buffer"] = 60
        self._bt_cfg = IterableSimpleNamespace(**bt_dict)

        bs_dict = dict(YAML.load("configs/botsort_gmc_buffer30.yaml"))
        bs_dict["match_thresh"] = 0.90
        bs_dict["track_buffer"] = 60
        self._bs_cfg = IterableSimpleNamespace(**bs_dict)
        self._impl: Any = None
        self.set_mode(initial_mode)

    def set_mode(self, mode: int) -> None:
        self.mode = mode
        if mode == 1:
            self._impl = BYTETracker(self._bt_cfg)
        elif mode == 2:
            self._impl = MotorCompensatedByteTracker(self._bt_cfg)
        elif mode == 3:
            self._impl = BOTSORT(self._bs_cfg)
        elif mode == 4:
            self._impl = norfair.Tracker(
                distance_function=WORLD_BOX_IOU_DISTANCE,
                distance_threshold=0.80,
                hit_counter_max=30,
                initialization_delay=1,
            )
        else:
            raise ValueError(f"未知 Tracker 模式: {mode}")
        print(f"[切換 Tracker] 目前使用 -> {TRACKER_MODES[mode]}")

    @property
    def label(self) -> str:
        return TRACKER_MODES[self.mode]

    def update(
        self,
        yolo_res: Any,
        frame_bgr: np.ndarray,
        motor_tf: MotorFKTransformation,
        nominal_depth_m: float | None = None,
    ) -> tuple[list[DetectedBox], float]:
        boxes_np = yolo_res.boxes.cpu().numpy()
        names = yolo_res.names

        t0 = perf_counter()
        detections: list[DetectedBox] = []

        if self.mode in (1, 2, 3):
            if self.mode == 2:
                self._impl.set_frame_transform(motor_tf, nominal_depth_m=nominal_depth_m)
            raw_tracks = self._impl.update(boxes_np, img=frame_bgr)
            for r in raw_tracks:
                cid = int(r[6])
                detections.append(
                    DetectedBox(
                        track_id=int(r[4]),
                        class_id=cid,
                        class_name=names[cid],
                        confidence=float(r[5]),
                        xyxy=(float(r[0]), float(r[1]), float(r[2]), float(r[3])),
                    )
                )
        else:
            # Mode 4: Norfair + 平面馬達補償 (綁定 z=0.046m 水平桌面)
            nf_dets: list[norfair.Detection] = []
            if len(boxes_np) > 0:
                for conf, cid, (x1, y1, x2, y2) in zip(boxes_np.conf, boxes_np.cls, boxes_np.xyxy):
                    if float(conf) >= 0.25:
                        pts = np.array([[float(x1), float(y1)], [float(x2), float(y2)]], dtype=np.float64)
                        scores = np.array([float(conf), float(conf)], dtype=np.float64)
                        nf_dets.append(
                            norfair.Detection(points=pts, scores=scores, label=int(cid), data=(float(conf), int(cid)))
                        )
            tracked_objs = self._impl.update(detections=nf_dets, coord_transformations=motor_tf)
            for obj in tracked_objs:
                if obj.id is None or not any(obj.live_points):
                    continue
                est = obj.estimate
                xs = [float(est[0, 0]), float(est[1, 0])]
                ys = [float(est[0, 1]), float(est[1, 1])]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                if x2 > x1 and y2 > y1:
                    conf_val, cid_val = obj.last_detection.data if obj.last_detection.data else (0.8, 32)
                    detections.append(
                        DetectedBox(
                            track_id=int(obj.id),
                            class_id=cid_val,
                            class_name=names[cid_val],
                            confidence=conf_val,
                            xyxy=(x1, y1, x2, y2),
                        )
                    )

        tracker_ms = (perf_counter() - t0) * 1000.0
        return detections, tracker_ms


class PanTiltReach3DController:
    """3 自由度視覺伺服 PD 控制器：左右 (Pan) + 上下 (Tilt) + 前後遠近伸縮 (Reach)。"""

    def __init__(
        self,
        target_box_px: float = 88.0,
        pan_sign: float = -1.0,
        tilt_sign: float = -1.0,
        kp_pan: float = 0.11,
        kd_pan: float = 0.025,
        kp_tilt: float = 0.09,
        kd_tilt: float = 0.02,
        kp_reach: float = 0.065,
        kd_reach: float = 0.015,
        deadzone_xy: float = 0.04,
        deadzone_z: float = 0.06,
        max_step_pan: float = 0.09,
        max_step_tilt: float = 0.075,
        max_step_reach: float = 0.055,
    ) -> None:
        self.max_step_pan = max_step_pan
        self.max_step_tilt = max_step_tilt
        self.max_step_reach = max_step_reach
        self.target_box_px = target_box_px
        self.pan_sign = pan_sign
        self.tilt_sign = tilt_sign
        self.kp_pan = kp_pan
        self.kd_pan = kd_pan
        self.kp_tilt = kp_tilt
        self.kd_tilt = kd_tilt
        self.kp_reach = kp_reach
        self.kd_reach = kd_reach
        self.deadzone_xy = deadzone_xy
        self.deadzone_z = deadzone_z

        self.prev_ex = 0.0
        self.prev_ey = 0.0
        self.prev_ez = 0.0

    def reset(self) -> None:
        self.prev_ex = 0.0
        self.prev_ey = 0.0
        self.prev_ez = 0.0

    def compute(
        self,
        box: DetectedBox,
        frame_width: int,
        frame_height: int,
    ) -> tuple[float, float, float, float, float, float, float]:
        cx, cy = box.center
        half_w = max(1.0, frame_width * 0.5)
        half_h = max(1.0, frame_height * 0.5)

        err_x = (cx - half_w) / half_w
        err_y = (cy - half_h) / half_h

        box_size_px = math.sqrt(max(1.0, box.area))
        err_z = float(np.clip((self.target_box_px - box_size_px) / max(10.0, self.target_box_px), -1.0, 1.0))

        eff_x = 0.0 if abs(err_x) < self.deadzone_xy else err_x
        eff_y = 0.0 if abs(err_y) < self.deadzone_xy else err_y
        eff_z = 0.0 if abs(err_z) < self.deadzone_z else err_z

        dx, dy, dz = eff_x - self.prev_ex, eff_y - self.prev_ey, eff_z - self.prev_ez
        self.prev_ex, self.prev_ey, self.prev_ez = eff_x, eff_y, eff_z

        mp, mt, mr = self.max_step_pan, self.max_step_tilt, self.max_step_reach
        d_pan = float(np.clip(self.pan_sign * (self.kp_pan * eff_x + self.kd_pan * dx), -mp, mp))
        d_tilt = float(np.clip(self.tilt_sign * (self.kp_tilt * eff_y + self.kd_tilt * dy), -mt, mt))
        d_reach = float(np.clip(self.kp_reach * eff_z + self.kd_reach * dz, -mr, mr))

        return err_x, err_y, err_z, box_size_px, d_pan, d_tilt, d_reach


def draw_3d_servo_hud(
    frame: np.ndarray,
    detections: list[DetectedBox],
    state: str,
    lock_mgr: SmartTargetLockManager,
    locked_box: DetectedBox | None,
    ctrl: PanTiltReach3DController,
    tracker_label: str,
    model_label: str,
    tracker_ms: float,
    bouncing: bool,
    clutter: bool,
    err_x: float,
    err_y: float,
    err_z: float,
    box_px: float,
    reach_val: float,
    joint_state: ArmJointState,
    fps: float,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    cx0, cy0 = int(w * 0.5), int(h * 0.5)
    locked_id = lock_mgr.locked_id

    dz_w, dz_h = int(w * 0.5 * ctrl.deadzone_xy), int(h * 0.5 * ctrl.deadzone_xy)
    cv2.rectangle(canvas, (cx0 - dz_w, cy0 - dz_h), (cx0 + dz_w, cy0 + dz_h), (170, 170, 170), 1)
    cv2.circle(canvas, (cx0, cy0), int(ctrl.target_box_px * 0.5), (140, 210, 140), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx0 - 18, cy0), (cx0 + 18, cy0), (200, 200, 200), 1)
    cv2.line(canvas, (cx0, cy0 - 18), (cx0, cy0 + 18), (200, 200, 200), 1)

    for det in detections:
        x1, y1, x2, y2 = map(int, det.xyxy)
        is_target = locked_id is not None and det.track_id == locked_id
        color = (0, 0, 255) if is_target else (0, 205, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3 if is_target else 1)
        tag = f"{'[LOCKED] ' if is_target else ''}ID:{det.track_id} {det.class_name} {det.confidence:.2f}"
        cv2.putText(canvas, tag, (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2 if is_target else 1, cv2.LINE_AA)

    if locked_box is not None:
        if lock_mgr.is_visual_fallback:
            fx1, fy1, fx2, fy2 = map(int, locked_box.xyxy)
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (0, 165, 255), 3)
            cv2.putText(
                canvas,
                f"[FALLBACK] ID:{locked_box.track_id} NCC:{locked_box.confidence:.2f}",
                (fx1, max(20, fy1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 165, 255),
                2,
                cv2.LINE_AA,
            )
        tx, ty = map(int, locked_box.center)
        cv2.circle(canvas, (tx, ty), 5, (0, 0, 255), -1)
        cv2.arrowedLine(canvas, (cx0, cy0), (tx, ty), (0, 170, 255), 2, tipLength=0.15)

    # 右側垂直「手臂前後伸展量表 (Reach Bar)」
    bar_x1, bar_y1, bar_x2, bar_y2 = w - 28, 160, w - 12, 390
    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (50, 50, 50), -1)
    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (180, 180, 180), 1)
    norm_r = (reach_val + 0.50) / 1.00
    fill_y = int(bar_y2 - norm_r * (bar_y2 - bar_y1))
    mid_y = (bar_y1 + bar_y2) // 2
    cv2.line(canvas, (bar_x1 - 4, mid_y), (bar_x2 + 4, mid_y), (220, 220, 220), 1)
    bar_col = (0, 180, 255) if reach_val >= 0 else (255, 180, 60)
    cv2.rectangle(canvas, (bar_x1 + 2, min(mid_y, fill_y)), (bar_x2 - 2, max(mid_y, fill_y)), bar_col, -1)
    cv2.putText(canvas, "REACH", (w - 58, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

    canvas[4:146, 6 : w - 6] = (canvas[4:146, 6 : w - 6].astype(np.float32) * 0.28).astype(np.uint8)
    color_map = {
        "LOCKED": (90, 135, 255),
        "COASTING": (0, 215, 255),
        "PATROL": (255, 190, 70),
        "IDLE": (210, 210, 210),
    }
    state_color = color_map.get(state, (210, 210, 210))
    reach_pct = (reach_val / 0.50) * 100.0
    degs = joint_state.to_degrees_dict()

    lines = [
        f"Tracker [1-4]: {tracker_label} (CPU:{tracker_ms:.2f}ms) | Detector [m]: {model_label}",
        f"State: {state} | ID: {locked_id} (ReID:{lock_mgr.reid_relock_count}) | FPS: {fps:.1f} | Bounce[b]:{'ON' if bouncing else 'OFF'} Clutter[t]:{'ON' if clutter else 'OFF'}",
        f"3D Err -> X:{err_x:+.2f} Y:{err_y:+.2f} Z:{err_z:+.2f} ({box_px:.0f}/{ctrl.target_box_px:.0f}px) | Reach:{reach_pct:+.0f}% (J1:{degs['J1']:+.0f} J2:{degs['J2']:+.0f} J3:{degs['J3']:+.0f})",
        "[Click/n] Lock | [1-4] Switch Tracker | [b] 3D Bounce | [t] Clutter | [g] Shake | [w/s] Dist | [q] Quit",
    ]
    for i, text in enumerate(lines):
        col = (80, 235, 255) if i == 0 else (state_color if i == 1 else (95, 255, 95))
        cv2.putText(canvas, text, (12, 26 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="全即時互動展示：自由熱切換 4 種 Tracker、YOLO/ONNX、3D 彈跳與雜物桌面")
    parser.add_argument("--backend", type=str, default="mujoco", choices=["mujoco", "coppelia", "serial", "webcam"])
    parser.add_argument("--tracker-mode", type=int, default=2, choices=[1, 2, 3, 4], help="初始 Tracker (預設 2: ByteTrack+馬達補償)")
    parser.add_argument("--bounce", action="store_true", help="啟動時直接開啟 3D 上下彈跳球")
    parser.add_argument("--clutter", action="store_true", help="啟動時直接開啟髒亂雜物桌面")
    parser.add_argument("--urdf", type=str, default=None, help="載入 Partner 從 FreeCAD 匯出的 .urdf 檔")
    parser.add_argument("--calibration", type=str, default=str(DEFAULT_CALIB_PATH))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--serial-port", type=str, default=None)
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--classes", type=int, nargs="*", default=[32], help="預設追蹤 sports ball (32)；若用 Webcam 可傳 --classes 不加參數追全部")
    parser.add_argument("--all-classes", action="store_true", help="不限制類別 (Webcam 拿手機/水瓶測試時使用)")
    parser.add_argument("--target-px", type=float, default=88.0)
    parser.add_argument("--single-target", action="store_true")
    parser.add_argument("--manual-only", action="store_true")
    args = parser.parse_args()

    pan_sign, tilt_sign, fovy_deg = -1.0, -1.0, 62.0
    calib_file = Path(args.calibration)
    if calib_file.exists():
        calib = json.loads(calib_file.read_text(encoding="utf-8"))
        pan_sign = float(calib.get("pan_sign", -1.0))
        tilt_sign = float(calib.get("tilt_sign", -1.0))
        fovy_deg = float(calib.get("estimated_fovy_deg", 62.0))

    urdf_chain = URDFKinematicsChain(args.urdf) if args.urdf else None

    arm = create_arm_hal(
        backend=args.backend,
        camera_index=args.camera,
        serial_port=args.serial_port,
        baudrate=args.baudrate,
        single_target=args.single_target,
    )
    bouncing_on = args.bounce
    clutter_on = args.clutter
    arm.set_scene_modes(bouncing=bouncing_on, clutter=clutter_on)

    # 支援按 [m] 在 PyTorch (.pt GPU) 與 ONNX (.onnx CPU 樹莓派模式) 間即時切換
    current_model_path = args.model
    detector = YOLO(current_model_path)
    use_cpu_device = current_model_path.endswith(".onnx")

    tracker = LiveSwitchableTracker(initial_mode=args.tracker_mode)
    lock_mgr = SmartTargetLockManager(auto_lock=not args.manual_only)
    ctrl_3d = PanTiltReach3DController(target_box_px=args.target_px, pan_sign=pan_sign, tilt_sign=tilt_sign)

    target_classes = None if (args.all_classes or args.backend in ("serial", "webcam")) else args.classes

    pan_rad = 0.0
    tilt_rad = 0.0
    reach_val = 0.0
    prev_motor_tf: MotorFKTransformation | None = None
    pending_click: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            pending_click.append((x, y))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    print("=== 即時互動控制台已啟動 ===")
    print("  [1] ByteTrack 無補償  | [2] ByteTrack + 馬達補償 | [3] BoT-SORT 光流 | [4] Norfair + 平面補償")
    print("  [b] 開關 3D 球上下彈跳 | [t] 開關髒亂雜物桌面     | [g] 手臂急甩防震測試 | [m] 切換 .pt/.onnx 模型")
    print("  [滑鼠左鍵/n] 鎖定目標  | [w/s] 前後跟隨距離       | [c] 解除鎖定        | [q] 離開")

    try:
        while True:
            t0 = perf_counter()
            ret, frame = arm.read_camera_frame()
            if not ret or frame is None:
                break
            joint_state = arm.get_joint_state()
            h, w = frame.shape[:2]

            if urdf_chain is not None:
                cam_pos, cam_rot = urdf_chain.forward_kinematics([
                    joint_state.rotation,
                    joint_state.pitch,
                    joint_state.elbow,
                    joint_state.wrist_pitch,
                    joint_state.wrist_roll,
                ])
            else:
                cam_pos, cam_rot = so_arm100_camera_fk(
                    joint_state.rotation,
                    joint_state.pitch,
                    joint_state.elbow,
                    joint_state.wrist_pitch,
                    joint_state.wrist_roll,
                )
            motor_tf = MotorFKTransformation(cam_pos, cam_rot, width=w, height=h, fovy_deg=fovy_deg)

            # 依上一幀鎖定框像素大小動態估算等效工作深度 (改善近距退縮平移視差)
            est_depth_m = 0.65
            predicted_xyxy: tuple[float, float, float, float] | None = None
            if lock_mgr.last_known_box is not None:
                last_px = math.sqrt(max(1.0, lock_mgr.last_known_box.area))
                est_depth_m = float(np.clip(motor_tf.focal_px * 0.10 / max(24.0, last_px), 0.20, 1.20))
                if prev_motor_tf is not None:
                    predicted_xyxy = warp_xyxy_by_motor_fk(
                        lock_mgr.last_known_box.xyxy,
                        prev_motor_tf,
                        motor_tf,
                        nominal_depth_m=est_depth_m,
                    )
            prev_motor_tf = motor_tf

            pred_kwargs: dict[str, Any] = {
                "conf": args.conf,
                "imgsz": 640,
                "classes": target_classes,
                "verbose": False,
            }
            if use_cpu_device:
                pred_kwargs["device"] = "cpu"
            yolo_res = detector.predict(frame, **pred_kwargs)[0]

            detections, tracker_ms = tracker.update(yolo_res, frame, motor_tf, nominal_depth_m=est_depth_m)

            while pending_click:
                px, py = pending_click.pop(0)
                if px < w and lock_mgr.lock_by_click(px, py, detections, frame):
                    ctrl_3d.reset()
                    print(f"[手動鎖定] Track ID = {lock_mgr.locked_id}")

            state, locked_box = lock_mgr.update(detections, frame, predicted_xyxy=predicted_xyxy)

            if state == "LOCKED" and locked_box is not None:
                ex, ey, ez, box_px, d_pan, d_tilt, d_reach = ctrl_3d.compute(locked_box, w, h)
                pan_rad = float(np.clip(pan_rad + d_pan, -1.85, 1.85))
                tilt_rad = float(np.clip(tilt_rad + d_tilt, -0.85, 0.85))
                reach_val = float(np.clip(reach_val + d_reach, -0.50, 0.50))
                joint_state = ArmJointState.from_pan_tilt_reach(pan_rad, tilt_rad, reach_val)
                arm.set_joint_state(joint_state)
            elif state in ("COASTING", "PATROL"):
                ex, ey, ez, box_px = 0.0, 0.0, 0.0, 0.0
                ctrl_3d.reset()
                d_pan, d_tilt = lock_mgr.compute_recovery_deltas(
                    state, pan_rad, tilt_rad, pan_sign=pan_sign, tilt_sign=tilt_sign
                )
                pan_rad = float(np.clip(pan_rad + d_pan, -1.85, 1.85))
                tilt_rad = float(np.clip(tilt_rad + d_tilt, -0.85, 0.85))
                if state == "PATROL":
                    reach_val *= 0.96
                joint_state = ArmJointState.from_pan_tilt_reach(pan_rad, tilt_rad, reach_val)
                arm.set_joint_state(joint_state)
            else:
                ex, ey, ez, box_px = 0.0, 0.0, 0.0, 0.0
                ctrl_3d.reset()

            fps = 1.0 / max(1e-6, perf_counter() - t0)
            model_tag = f"{Path(current_model_path).name}({'CPU' if use_cpu_device else 'GPU'})"
            hud = draw_3d_servo_hud(
                frame, detections, state, lock_mgr, locked_box, ctrl_3d,
                tracker.label, model_tag, tracker_ms, bouncing_on, clutter_on,
                ex, ey, ez, box_px, reach_val, joint_state, fps,
            )

            obs = arm.render_observer_frame()
            cv2.imshow(WINDOW_NAME, np.hstack([hud, obs]) if obs is not None else hud)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                tracker.set_mode(int(chr(key)))
                lock_mgr.clear_lock()
                ctrl_3d.reset()
            elif key == ord("b"):
                bouncing_on = not bouncing_on
                arm.set_scene_modes(bouncing=bouncing_on, clutter=clutter_on)
                print(f"[場景切換] 3D 球上下彈跳: {'ON' if bouncing_on else 'OFF'}")
            elif key == ord("t"):
                clutter_on = not clutter_on
                arm.set_scene_modes(bouncing=bouncing_on, clutter=clutter_on)
                print(f"[場景切換] 髒亂雜物桌面: {'ON' if clutter_on else 'OFF'}")
            elif key == ord("g"):
                # 故意給手臂一個瞬間 ±14° 的橫向急甩干擾，當場展示馬達補償防掉 ID！
                jolt = 0.24 if pan_rad <= 0 else -0.24
                pan_rad = float(np.clip(pan_rad + jolt, -1.85, 1.85))
                joint_state = ArmJointState.from_pan_tilt_reach(pan_rad, tilt_rad, reach_val)
                arm.set_joint_state(joint_state)
                print("[防震測試] 已施加瞬間手臂急甩干擾！")
            elif key == ord("m"):
                alt = "yolo26n.onnx" if current_model_path.endswith(".pt") else args.model
                if Path(alt).exists():
                    current_model_path = alt
                    use_cpu_device = current_model_path.endswith(".onnx")
                    detector = YOLO(current_model_path)
                    print(f"[切換偵測器] 已切換為 {current_model_path} ({'CPU Edge' if use_cpu_device else 'GPU'})")
                else:
                    print(f"[提示] 找不到 {alt}")
            elif key == ord("c"):
                lock_mgr.clear_lock()
                lock_mgr.auto_lock = False
                ctrl_3d.reset()
            elif key == ord("a"):
                lock_mgr.auto_lock = not lock_mgr.auto_lock
            elif key == ord("n"):
                lock_mgr.cycle_target(detections, frame)
                ctrl_3d.reset()
            elif key in (ord("w"), ord("+"), ord("=")):
                ctrl_3d.target_box_px = min(180.0, ctrl_3d.target_box_px + 8.0)
            elif key in (ord("s"), ord("-")):
                ctrl_3d.target_box_px = max(40.0, ctrl_3d.target_box_px - 8.0)

    finally:
        arm.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
