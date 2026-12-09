"""
Lesson 11: 專案軟體集大成版 — 馬達運動學補償 ByteTrack + 3D 遠近伸縮視覺伺服 + 統一硬體抽象層 (RobotArmHAL)
            + 通用 FreeCAD URDF 載入 + 出鏡慣性追回/巡邏掃描/外觀指紋重鎖定 + 自動校準參數載入！

一次整合全套核心模組：
1. 【通用 URDF / 內建正向運動學補償 (`--urdf`)】：
   預設使用 SO-ARM100 運動學；一旦 Partner 的 FreeCAD `.urdf` 到位，加上 `--urdf partner.urdf` 即自動解析連桿算相機位姿！
2. 【4 態智慧鎖定與外觀重識別 (`SmartTargetLockManager`)】：
   - `LOCKED`   : 穩定鎖定並進行 3D (左右 + 上下 + 前後伸縮) 追擊，持續學習目標 HSV 外觀指紋。
   - `COASTING` : 目標剛滾出畫面邊緣或被擋住前 1 秒，順著離開速度慣性轉頭追回！
   - `PATROL`   : 失聯超過 1 秒自動啟動平滑左右巡邏掃描；若目標以新 Track ID 重新出現，透過外觀指紋自動認親接回鎖定！
3. 【自動校準整合 (`--calibration`)】：
   若執行過 `auto_calibrate_servos.py`，自動讀取 `configs/servo_calibration.json` 的 `pan_sign`、`tilt_sign` 與 `fovy`！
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
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import YAML, IterableSimpleNamespace

from arm_control.auto_calibrate_servos import DEFAULT_CALIB_PATH
from arm_control.motor_motion_compensation import (
    MotorCompensatedByteTracker,
    MotorFKTransformation,
    so_arm100_camera_fk,
)
from arm_control.robot_arm_hal import ArmJointState, create_arm_hal
from arm_control.target_recovery_reid import SmartTargetLockManager
from arm_control.urdf_kinematics import URDFKinematicsChain
from lessons.lesson_08_target_lock_servo import DetectedBox


WINDOW_NAME = "Lesson 11 - Autonomous 3D Visual Servoing (URDF + Recovery + HAL)"


class PanTiltReach3DController:
    """3 自由度視覺伺服 PD 控制器：左右 (Pan) + 上下 (Tilt) + 前後遠近伸縮 (Reach)。"""

    def __init__(
        self,
        target_box_px: float = 88.0,
        pan_sign: float = -1.0,
        tilt_sign: float = -1.0,
        kp_pan: float = 0.09,
        kd_pan: float = 0.025,
        kp_tilt: float = 0.07,
        kd_tilt: float = 0.02,
        kp_reach: float = 0.045,
        kd_reach: float = 0.015,
        deadzone_xy: float = 0.04,
        deadzone_z: float = 0.06,
    ) -> None:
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

        d_pan = float(np.clip(self.pan_sign * (self.kp_pan * eff_x + self.kd_pan * dx), -0.06, 0.06))
        d_tilt = float(np.clip(self.tilt_sign * (self.kp_tilt * eff_y + self.kd_tilt * dy), -0.05, 0.05))
        d_reach = float(np.clip(self.kp_reach * eff_z + self.kd_reach * dz, -0.035, 0.035))

        return err_x, err_y, err_z, box_size_px, d_pan, d_tilt, d_reach


def draw_3d_servo_hud(
    frame: np.ndarray,
    detections: list[DetectedBox],
    state: str,
    lock_mgr: SmartTargetLockManager,
    locked_box: DetectedBox | None,
    ctrl: PanTiltReach3DController,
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
        tx, ty = map(int, locked_box.center)
        cv2.circle(canvas, (tx, ty), 5, (0, 0, 255), -1)
        cv2.arrowedLine(canvas, (cx0, cy0), (tx, ty), (0, 170, 255), 2, tipLength=0.15)

    # 右側垂直「手臂前後伸展量表 (Reach Bar)」
    bar_x1, bar_y1, bar_x2, bar_y2 = w - 28, 140, w - 12, 370
    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (50, 50, 50), -1)
    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (180, 180, 180), 1)
    norm_r = (reach_val + 0.50) / 1.00
    fill_y = int(bar_y2 - norm_r * (bar_y2 - bar_y1))
    mid_y = (bar_y1 + bar_y2) // 2
    cv2.line(canvas, (bar_x1 - 4, mid_y), (bar_x2 + 4, mid_y), (220, 220, 220), 1)
    bar_col = (0, 180, 255) if reach_val >= 0 else (255, 180, 60)
    cv2.rectangle(canvas, (bar_x1 + 2, min(mid_y, fill_y)), (bar_x2 - 2, max(mid_y, fill_y)), bar_col, -1)
    cv2.putText(canvas, "REACH", (w - 58, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

    canvas[6:138, 8 : w - 8] = (canvas[6:138, 8 : w - 8].astype(np.float32) * 0.28).astype(np.uint8)
    color_map = {
        "LOCKED": (90, 135, 255),
        "COASTING": (0, 215, 255),
        "PATROL": (255, 190, 70),
        "IDLE": (210, 210, 210),
    }
    state_color = color_map.get(state, (210, 210, 210))
    reach_pct = (reach_val / 0.50) * 100.0
    degs = joint_state.to_degrees_dict()
    serial_str = f"J1:{degs['J1']:+5.1f} J2:{degs['J2']:+5.1f} J3:{degs['J3']:+5.1f} J4:{degs['J4']:+5.1f}"

    lines = [
        f"State: {state} | ID: {locked_id} (ReID:{lock_mgr.reid_relock_count}) | Motor-FK | FPS: {fps:.1f}",
        f"3D Error -> X:{err_x:+.2f} Y:{err_y:+.2f} Depth(Z):{err_z:+.2f} (Box:{box_px:.0f}/{ctrl.target_box_px:.0f}px)",
        f"Arm Reach: {reach_pct:+.0f}% | HAL Servo Deg -> {serial_str}",
        "Keys: [Click] Lock | [n] Next | [w/s] Closer/Farther | [c] Clear | [a] Auto | [q] Quit",
    ]
    for i, text in enumerate(lines):
        col = state_color if i == 0 else ((0, 230, 255) if i == 2 else (90, 255, 90))
        cv2.putText(canvas, text, (14, 27 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="全自動 3D 視覺伺服 (URDF + 馬達補償 + 慣性巡邏 Re-ID + HAL)")
    parser.add_argument("--backend", type=str, default="mujoco", choices=["mujoco", "coppelia", "serial", "webcam"])
    parser.add_argument("--urdf", type=str, default=None, help="選填：載入 Partner 從 FreeCAD 匯出的 .urdf 檔自動計算運動學！")
    parser.add_argument("--calibration", type=str, default=str(DEFAULT_CALIB_PATH), help="自動校準參數 JSON 路徑")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--serial-port", type=str, default=None)
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--model", type=str, default="yolo26n.pt")
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--classes", type=int, nargs="*", default=None)
    parser.add_argument("--target-px", type=float, default=88.0)
    parser.add_argument("--single-target", action="store_true")
    parser.add_argument("--manual-only", action="store_true")
    args = parser.parse_args()

    # 1. 若有自動校準設定檔則自動套用 pan_sign, tilt_sign 與鏡頭視角 fovy_deg
    pan_sign, tilt_sign, fovy_deg = -1.0, -1.0, 52.0
    calib_file = Path(args.calibration)
    if calib_file.exists():
        calib = json.loads(calib_file.read_text(encoding="utf-8"))
        pan_sign = float(calib.get("pan_sign", -1.0))
        tilt_sign = float(calib.get("tilt_sign", -1.0))
        fovy_deg = float(calib.get("estimated_fovy_deg", 52.0))
        print(f"[已載入自動校準檔] pan_sign={pan_sign:+.1f}, tilt_sign={tilt_sign:+.1f}, fovy={fovy_deg:.1f}°")

    # 2. 若指定了 Partner 的 FreeCAD .urdf 檔，啟動通用 URDF 運動學解析器！
    urdf_chain: URDFKinematicsChain | None = None
    if args.urdf:
        urdf_chain = URDFKinematicsChain(args.urdf)
        print(f"[已載入通用 URDF 運動學] {urdf_chain.summary()}")

    arm = create_arm_hal(
        backend=args.backend,
        camera_index=args.camera,
        serial_port=args.serial_port,
        baudrate=args.baudrate,
        single_target=args.single_target,
    )

    detector = YOLO(args.model)
    bt_cfg = YAML.load("configs/bytetrack_buffer30.yaml")
    tracker = MotorCompensatedByteTracker(IterableSimpleNamespace(**bt_cfg))

    lock_mgr = SmartTargetLockManager(auto_lock=not args.manual_only)
    ctrl_3d = PanTiltReach3DController(target_box_px=args.target_px, pan_sign=pan_sign, tilt_sign=tilt_sign)

    pan_rad = 0.0
    tilt_rad = 0.0
    reach_val = 0.0
    pending_click: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            pending_click.append((x, y))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    try:
        while True:
            t0 = perf_counter()
            ret, frame = arm.read_camera_frame()
            if not ret or frame is None:
                break
            joint_state = arm.get_joint_state()
            h, w = frame.shape[:2]

            # Step A: 計算相機正向運動學 (支援任意外部 URDF 或內建 SO-ARM100)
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
            tracker.set_frame_transform(MotorFKTransformation(cam_pos, cam_rot, width=w, height=h, fovy_deg=fovy_deg))

            # Step B: YOLO + 馬達運動學補償追蹤
            yolo_res = detector.predict(frame, conf=args.conf, imgsz=640, classes=args.classes, verbose=False)[0]
            raw_tracks = tracker.update(yolo_res.boxes.cpu().numpy(), img=frame)

            detections = [
                DetectedBox(
                    track_id=int(r[4]),
                    class_id=int(r[6]),
                    class_name=yolo_res.names[int(r[6])],
                    confidence=float(r[5]),
                    xyxy=(float(r[0]), float(r[1]), float(r[2]), float(r[3])),
                )
                for r in raw_tracks
            ]

            while pending_click:
                px, py = pending_click.pop(0)
                if px < w and lock_mgr.lock_by_click(px, py, detections, frame):
                    ctrl_3d.reset()
                    print(f"[手動鎖定] Track ID = {lock_mgr.locked_id}")

            state, locked_box = lock_mgr.update(detections, frame)

            # Step C: 依 4 態狀態機執行「3D 追擊」或「慣性追頭 (COASTING) / 巡邏掃描 (PATROL)」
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
                # 巡邏時將伸展量緩慢收歸中性位置以獲得最廣搜尋視野
                reach_val *= 0.96
                joint_state = ArmJointState.from_pan_tilt_reach(pan_rad, tilt_rad, reach_val)
                arm.set_joint_state(joint_state)
            else:
                ex, ey, ez, box_px = 0.0, 0.0, 0.0, 0.0
                ctrl_3d.reset()

            fps = 1.0 / max(1e-6, perf_counter() - t0)
            hud = draw_3d_servo_hud(
                frame, detections, state, lock_mgr, locked_box, ctrl_3d,
                ex, ey, ez, box_px, reach_val, joint_state, fps,
            )

            obs = arm.render_observer_frame()
            cv2.imshow(WINDOW_NAME, np.hstack([hud, obs]) if obs is not None else hud)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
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
