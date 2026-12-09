"""
Lesson 08: 單一目標鎖定追蹤 + 機械手臂視覺伺服控制器 (Target Lock & Visual Servoing)

功能特色：
1. 支援四種影像來源 (--source)：
   - 'mujoco'  ：免註冊秒開！內建 MuJoCo 3D 雙軸機械手臂 + 兩個走動人物目標，左右並排顯示「手臂鏡頭 YOLO 鎖定畫面」與「3D 上帝視角手臂轉頭畫面」！
   - '0' (預設)：Windows Webcam，拿自己、手機或水瓶測試鎖定追蹤！
   - 'inputs/input.mp4'：任意影片檔案。
   - 'coppelia'：直接透過 ZeroMQ 讀取 CoppeliaSim 的 '/Vision_sensor' 並即時驅動機械手臂馬達轉動！
2. 確實鎖定單一目標 (Target Locking)：
   - 【滑鼠左鍵點擊】畫面上的任一偵測框，即可強制鎖定該 Track ID（旁邊有其他物體經過也不會追錯）。
   - 按 'a' 切換「自動鎖定最靠近中心目標」；按 'n' 切換下一個目標；按 'c' 解除鎖定；按 'q' 或 Esc 離開。
   - 目標短暫遮擋時進入 SEARCHING 狀態，馬達自動停住等待原 ID 回歸，不會亂跳去追別人。
3. 機械手臂 PD 視覺伺服控制 (Pan-Tilt PD Controller + Deadzone)：
   - 計算目標中心與畫面十字準星的誤差，輸出平滑的 Pan (左右底座) / Tilt (上下俯仰) 馬達角度控制量。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from ultralytics import YOLO


WINDOW_NAME = "Lesson 08 - Target Lock & Visual Servoing"


@dataclass
class DetectedBox:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def contains(self, px: int, py: int) -> bool:
        x1, y1, x2, y2 = self.xyxy
        return x1 <= px <= x2 and y1 <= py <= y2


class TargetLockManager:
    """管理『鎖定單一 Track ID』的狀態機，確保不會追錯旁邊的其他物體。"""

    def __init__(self, auto_lock: bool = True, max_lost_frames: int = 90) -> None:
        self.locked_id: int | None = None
        self.auto_lock: bool = auto_lock
        self.max_lost_frames: int = max_lost_frames
        self.lost_frames: int = 0
        self.last_known_box: DetectedBox | None = None

    def clear_lock(self) -> None:
        self.locked_id = None
        self.lost_frames = 0
        self.last_known_box = None

    def lock_by_click(self, px: int, py: int, detections: list[DetectedBox]) -> bool:
        """用滑鼠點擊座標選取並鎖定目標（若重疊則優先選面積較小/較精確的框）。"""
        candidates = [d for d in detections if d.contains(px, py)]
        if not candidates:
            return False
        chosen = min(candidates, key=lambda d: d.area)
        self.locked_id = chosen.track_id
        self.lost_frames = 0
        self.last_known_box = chosen
        return True

    def cycle_target(self, detections: list[DetectedBox]) -> None:
        """按 'n' 切換畫面中下一個可見目標。"""
        if not detections:
            return
        sorted_dets = sorted(detections, key=lambda d: d.track_id)
        ids = [d.track_id for d in sorted_dets]
        if self.locked_id not in ids:
            chosen = sorted_dets[0]
        else:
            idx = (ids.index(self.locked_id) + 1) % len(sorted_dets)
            chosen = sorted_dets[idx]
        self.locked_id = chosen.track_id
        self.lost_frames = 0
        self.last_known_box = chosen

    def update(
        self,
        detections: list[DetectedBox],
        frame_width: int,
        frame_height: int,
    ) -> tuple[str, DetectedBox | None]:
        """
        回傳 (狀態字串, 當前鎖定框):
        - 'LOCKED'   : 鎖定目標在畫面中，正常輸出馬達追蹤指令
        - 'SEARCHING': 鎖定目標暫時消失/被遮擋，維持鎖定 ID 等待回歸（不亂跳目標）
        - 'IDLE'     : 尚未鎖定任何目標
        """
        if self.locked_id is not None:
            for det in detections:
                if det.track_id == self.locked_id:
                    self.lost_frames = 0
                    self.last_known_box = det
                    return "LOCKED", det

            # 目標本幀未出現：進入短暫等待狀態
            self.lost_frames += 1
            if self.lost_frames <= self.max_lost_frames:
                return "SEARCHING", None

            # 超過最大等待幀數仍未回來
            if self.auto_lock:
                self.clear_lock()
            else:
                return "SEARCHING", None

        # 若尚未鎖定且開啟 auto_lock，自動挑選最靠近畫面中央的目標
        if self.locked_id is None and self.auto_lock and detections:
            cx0, cy0 = frame_width * 0.5, frame_height * 0.5
            nearest = min(
                detections,
                key=lambda d: (d.center[0] - cx0) ** 2 + (d.center[1] - cy0) ** 2,
            )
            self.locked_id = nearest.track_id
            self.lost_frames = 0
            self.last_known_box = nearest
            return "LOCKED", nearest

        return "IDLE", None


class PanTiltPDController:
    """
    將影像畫面中心誤差 (err_x, err_y) 轉換為機械手臂關節角度增量 (delta_pan, delta_tilt)。
    - err_x > 0 代表目標在畫面右邊
    - err_y > 0 代表目標在畫面下方
    """

    def __init__(
        self,
        kp_pan: float = 0.09,
        kd_pan: float = 0.025,
        kp_tilt: float = 0.07,
        kd_tilt: float = 0.02,
        deadzone: float = 0.04,
        max_step_rad: float = 0.06,
        pan_sign: float = -1.0,
        tilt_sign: float = -1.0,
    ) -> None:
        self.kp_pan = kp_pan
        self.kd_pan = kd_pan
        self.kp_tilt = kp_tilt
        self.kd_tilt = kd_tilt
        self.deadzone = deadzone
        self.max_step_rad = max_step_rad
        self.pan_sign = pan_sign
        self.tilt_sign = tilt_sign
        self.prev_err_x = 0.0
        self.prev_err_y = 0.0

    def reset(self) -> None:
        self.prev_err_x = 0.0
        self.prev_err_y = 0.0

    def compute(
        self,
        target_cx: float,
        target_cy: float,
        frame_width: int,
        frame_height: int,
    ) -> tuple[float, float, float, float]:
        """回傳 (err_x, err_y, delta_pan_rad, delta_tilt_rad)"""
        half_w = max(1.0, frame_width * 0.5)
        half_h = max(1.0, frame_height * 0.5)

        err_x = (target_cx - half_w) / half_w  # 範圍 [-1.0, +1.0]
        err_y = (target_cy - half_h) / half_h  # 範圍 [-1.0, +1.0]

        # 死區過濾：目標已在準星中央附近時不發送微幅抖動指令
        eff_x = 0.0 if abs(err_x) < self.deadzone else err_x
        eff_y = 0.0 if abs(err_y) < self.deadzone else err_y

        d_err_x = eff_x - self.prev_err_x
        d_err_y = eff_y - self.prev_err_y
        self.prev_err_x = eff_x
        self.prev_err_y = eff_y

        raw_pan = self.pan_sign * (self.kp_pan * eff_x + self.kd_pan * d_err_x)
        raw_tilt = self.tilt_sign * (self.kp_tilt * eff_y + self.kd_tilt * d_err_y)

        delta_pan = float(np.clip(raw_pan, -self.max_step_rad, self.max_step_rad))
        delta_tilt = float(np.clip(raw_tilt, -self.max_step_rad, self.max_step_rad))
        return err_x, err_y, delta_pan, delta_tilt


class CoppeliaSimBridge:
    """負責與 CoppeliaSim EDU 透過 ZeroMQ 交換相機畫面與機械手臂馬達指令。"""

    def __init__(
        self,
        sensor_path: str = "/Vision_sensor",
        pan_joint_path: str = "/pan_joint",
        tilt_joint_path: str = "/tilt_joint",
    ) -> None:
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        print("正在連線至 CoppeliaSim EDU (port 23000)...")
        self.client = RemoteAPIClient()
        self.sim = self.client.require("sim")

        self.sensor_handle = self.sim.getObject(sensor_path)
        self.pan_handle = self._try_get_object(pan_joint_path)
        self.tilt_handle = self._try_get_object(tilt_joint_path)

        # 使用 Stepping 模式可確保每處理完一幀影像才推進模擬器，不會掉幀
        self.sim.setStepping(True)
        if self.sim.getSimulationState() == self.sim.simulation_stopped:
            self.sim.startSimulation()
        self.sim.step()

        self.pan_angle = (
            float(self.sim.getJointPosition(self.pan_handle))
            if self.pan_handle is not None
            else 0.0
        )
        self.tilt_angle = (
            float(self.sim.getJointPosition(self.tilt_handle))
            if self.tilt_handle is not None
            else 0.0
        )

    def _try_get_object(self, object_path: str) -> int | None:
        try:
            handle = self.sim.getObject(object_path)
            print(f"已綁定機械手臂關節: {object_path} (handle={handle})")
            return handle
        except Exception:
            print(f"[提示] 場景中找不到關節 {object_path}，將僅讀取相機畫面不轉動該軸")
            return None

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        self.sim.step()
        img_bytes, resolution = self.sim.getVisionSensorImg(self.sensor_handle)
        res_x, res_y = int(resolution[0]), int(resolution[1])
        if res_x <= 0 or res_y <= 0:
            return False, None
        if isinstance(img_bytes, str):
            img_bytes = img_bytes.encode("latin1")
        frame = np.frombuffer(img_bytes, dtype=np.uint8).reshape((res_y, res_x, 3))
        # CoppeliaSim 影像原點在左下角且為 RGB，需上下翻轉並轉成 OpenCV 的 BGR
        frame = cv2.cvtColor(cv2.flip(frame, 0), cv2.COLOR_RGB2BGR)
        return True, frame

    def apply_joint_deltas(self, delta_pan: float, delta_tilt: float) -> None:
        if self.pan_handle is not None and delta_pan != 0.0:
            self.pan_angle += delta_pan
            self.sim.setJointTargetPosition(self.pan_handle, self.pan_angle)
        if self.tilt_handle is not None and delta_tilt != 0.0:
            self.tilt_angle = float(np.clip(self.tilt_angle + delta_tilt, -1.2, 1.2))
            self.sim.setJointTargetPosition(self.tilt_handle, self.tilt_angle)

    def close(self) -> None:
        try:
            self.sim.stopSimulation()
        except Exception:
            pass


def parse_detections(result: Any) -> list[DetectedBox]:
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []

    track_ids = boxes.id.int().cpu().tolist()
    class_ids = boxes.cls.int().cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    coords = boxes.xyxy.cpu().tolist()

    parsed: list[DetectedBox] = []
    for tid, cid, conf, xyxy in zip(track_ids, class_ids, confidences, coords):
        parsed.append(
            DetectedBox(
                track_id=tid,
                class_id=cid,
                class_name=result.names[cid],
                confidence=conf,
                xyxy=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
            )
        )
    return parsed


def draw_hud(
    frame: np.ndarray,
    detections: list[DetectedBox],
    state: str,
    locked_id: int | None,
    locked_box: DetectedBox | None,
    auto_lock: bool,
    deadzone: float,
    err_x: float,
    err_y: float,
    sim_pan_deg: float,
    sim_tilt_deg: float,
    fps: float,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    cx0, cy0 = int(w * 0.5), int(h * 0.5)

    # 1. 繪製畫面中央十字準星與死區 (Deadzone) 方框
    dz_w, dz_h = int(w * 0.5 * deadzone), int(h * 0.5 * deadzone)
    cv2.rectangle(
        canvas,
        (cx0 - dz_w, cy0 - dz_h),
        (cx0 + dz_w, cy0 + dz_h),
        (180, 180, 180),
        1,
    )
    cv2.line(canvas, (cx0 - 20, cy0), (cx0 + 20, cy0), (200, 200, 200), 1)
    cv2.line(canvas, (cx0, cy0 - 20), (cx0, cy0 + 20), (200, 200, 200), 1)

    # 2. 繪製所有偵測框（非鎖定目標為綠色細框，鎖定目標為紅色粗框）
    for det in detections:
        x1, y1, x2, y2 = map(int, det.xyxy)
        is_target = locked_id is not None and det.track_id == locked_id
        color = (0, 0, 255) if is_target else (0, 200, 0)
        thickness = 3 if is_target else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        tag = f"{'[LOCKED] ' if is_target else ''}ID:{det.track_id} {det.class_name} {det.confidence:.2f}"
        cv2.putText(
            canvas,
            tag,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2 if is_target else 1,
            cv2.LINE_AA,
        )

    # 3. 若目標鎖定中，畫出準星到目標中心的控制導引箭頭
    if locked_box is not None:
        tx, ty = map(int, locked_box.center)
        cv2.circle(canvas, (tx, ty), 6, (0, 0, 255), -1)
        cv2.arrowedLine(
            canvas,
            (cx0, cy0),
            (tx, ty),
            (0, 165, 255),
            2,
            tipLength=0.15,
        )

    # 4. 左上角狀態儀表板
    state_color = (
        (90, 130, 255)
        if state == "LOCKED"
        else ((0, 215, 255) if state == "SEARCHING" else (210, 210, 210))
    )
    info_lines = [
        f"State: {state} | Target ID: {locked_id if locked_id is not None else 'None'} | AutoLock(a): {'ON' if auto_lock else 'OFF'}",
        f"Error (X, Y): ({err_x:+.2f}, {err_y:+.2f}) | FPS: {fps:.1f}",
        f"Virtual Arm Angle -> Pan: {sim_pan_deg:+.1f} deg | Tilt: {sim_tilt_deg:+.1f} deg",
        "Controls: [Left-Click] Lock Target | [n] Next | [c] Clear | [a] Auto | [q] Quit",
    ]
    # 4. 左上角半透明深色背景 + 清晰狀態儀表板 (避免 OpenCV 5 不同粗細字距偏移)
    canvas[6:116, 8 : min(w - 8, 632)] = (
        canvas[6:116, 8 : min(w - 8, 632)].astype(np.float32) * 0.32
    ).astype(np.uint8)
    for i, text in enumerate(info_lines):
        color = state_color if i == 0 else (80, 255, 80)
        cv2.putText(
            canvas,
            text,
            (15, 28 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="單一目標鎖定追蹤 + 機械手臂視覺伺服控制")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="影像來源：'mujoco' 為 MuJoCo 3D 模擬，'0' 為 Webcam，'coppelia' 為 CoppeliaSim，或填入 MP4 路徑",
    )
    parser.add_argument(
        "--single-target",
        action="store_true",
        help="在 MuJoCo 模式下只放 1 個走動人物（預設放 2 個交錯走動人物以測試抗干擾鎖定）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="YOLO 模型權重 (預設 yolo26n.pt)",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="botsort.yaml",
        help="Tracker 設定檔 (預設 botsort.yaml 含相機移動補償，亦可用 bytetrack.yaml)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="YOLO 偵測信心門檻",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="*",
        default=None,
        help="限制追蹤類別 ID (例如 --classes 0 只追人；預設不限制，方便拿手機/水瓶測試)",
    )
    parser.add_argument(
        "--auto-lock",
        action="store_true",
        default=True,
        help="尚未鎖定時自動鎖定最靠近畫面中央的目標 (預設開啟)",
    )
    parser.add_argument(
        "--manual-only",
        action="store_true",
        help="關閉自動鎖定，僅在滑鼠左鍵點擊目標時才鎖定",
    )
    parser.add_argument("--sensor", type=str, default="/Vision_sensor", help="CoppeliaSim 相機路徑")
    parser.add_argument("--pan-joint", type=str, default="/pan_joint", help="CoppeliaSim 左右底座關節路徑")
    parser.add_argument("--tilt-joint", type=str, default="/tilt_joint", help="CoppeliaSim 上下俯仰關節路徑")
    parser.add_argument("--pan-sign", type=float, default=-1.0, help="Pan 軸轉向正負號 (+1 或 -1)")
    parser.add_argument("--tilt-sign", type=float, default=-1.0, help="Tilt 軸轉向正負號 (+1 或 -1)")
    args = parser.parse_args()

    auto_lock = False if args.manual_only else args.auto_lock
    model = YOLO(args.model)
    lock_mgr = TargetLockManager(auto_lock=auto_lock, max_lost_frames=90)
    servo_ctrl = PanTiltPDController(pan_sign=args.pan_sign, tilt_sign=args.tilt_sign)

    coppelia_bridge: CoppeliaSimBridge | None = None
    mujoco_bridge: Any | None = None
    capture: cv2.VideoCapture | None = None

    if args.source.lower() == "mujoco":
        from arm_control.mujoco_arm_sim import MuJoCoArmBridge

        mujoco_bridge = MuJoCoArmBridge(width=640, height=480, two_targets=not args.single_target)
    elif args.source.lower() == "coppelia":
        coppelia_bridge = CoppeliaSimBridge(
            sensor_path=args.sensor,
            pan_joint_path=args.pan_joint,
            tilt_joint_path=args.tilt_joint,
        )
    else:
        src: int | str = int(args.source) if args.source.isdigit() else args.source
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        capture = cv2.VideoCapture(src, backend) if isinstance(src, int) else cv2.VideoCapture(src)
        if isinstance(src, int):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not capture.isOpened():
            raise RuntimeError(f"無法開啟影像來源: {args.source}")

    pending_click: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            pending_click.append((x, y))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    sim_pan_rad = coppelia_bridge.pan_angle if coppelia_bridge else 0.0
    sim_tilt_rad = coppelia_bridge.tilt_angle if coppelia_bridge else 0.0
    latest_detections: list[DetectedBox] = []

    print("=== 目標鎖定與視覺伺服已啟動 ===")
    print("- 滑鼠左鍵點擊畫面上的綠框：強制鎖定該目標 ID")
    print("- 按 [n] 切換目標 | 按 [c] 解除鎖定 | 按 [a] 切換自動鎖定 | 按 [q] 結束")

    try:
        while True:
            t0 = perf_counter()
            if mujoco_bridge is not None:
                ret, frame = mujoco_bridge.read_frame()
            elif coppelia_bridge is not None:
                ret, frame = coppelia_bridge.read_frame()
            else:
                assert capture is not None
                ret, frame = capture.read()

            if not ret or frame is None:
                print("影像讀取結束。")
                break

            h, w = frame.shape[:2]

            result = model.track(
                frame,
                persist=True,
                tracker=args.tracker,
                conf=args.conf,
                imgsz=640,
                classes=args.classes,
                verbose=False,
            )[0]

            latest_detections = parse_detections(result)

            # 處理滑鼠點擊鎖定（並排模式下僅左半邊相機畫面有效）
            while pending_click:
                px, py = pending_click.pop(0)
                if px < w and lock_mgr.lock_by_click(px, py, latest_detections):
                    servo_ctrl.reset()
                    print(f"[手動鎖定] 已鎖定 Track ID = {lock_mgr.locked_id}")

            state, locked_box = lock_mgr.update(latest_detections, w, h)

            if state == "LOCKED" and locked_box is not None:
                tx, ty = locked_box.center
                err_x, err_y, d_pan, d_tilt = servo_ctrl.compute(tx, ty, w, h)
                if mujoco_bridge is not None:
                    mujoco_bridge.apply_joint_deltas(d_pan, d_tilt)
                    sim_pan_rad = mujoco_bridge.pan_angle
                    sim_tilt_rad = mujoco_bridge.tilt_angle
                elif coppelia_bridge is not None:
                    coppelia_bridge.apply_joint_deltas(d_pan, d_tilt)
                    sim_pan_rad = coppelia_bridge.pan_angle
                    sim_tilt_rad = coppelia_bridge.tilt_angle
                else:
                    # Webcam/影片模式下模擬累計馬達角度，方便觀察控制訊號是否合理
                    sim_pan_rad += d_pan
                    sim_tilt_rad = float(np.clip(sim_tilt_rad + d_tilt, -1.2, 1.2))
            else:
                err_x, err_y = 0.0, 0.0
                servo_ctrl.reset()

            fps = 1.0 / max(perf_counter() - t0, 1e-6)
            hud = draw_hud(
                frame=frame,
                detections=latest_detections,
                state=state,
                locked_id=lock_mgr.locked_id,
                locked_box=locked_box,
                auto_lock=lock_mgr.auto_lock,
                deadzone=servo_ctrl.deadzone,
                err_x=err_x,
                err_y=err_y,
                sim_pan_deg=float(np.degrees(sim_pan_rad)),
                sim_tilt_deg=float(np.degrees(sim_tilt_rad)),
                fps=fps,
            )

            if mujoco_bridge is not None:
                observer_img = mujoco_bridge.render_observer_frame()
                display_img = np.hstack([hud, observer_img])
            else:
                display_img = hud

            cv2.imshow(WINDOW_NAME, display_img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                lock_mgr.clear_lock()
                lock_mgr.auto_lock = False
                servo_ctrl.reset()
                print("[解除鎖定] 已切換為手動點選模式")
            elif key == ord("a"):
                lock_mgr.auto_lock = not lock_mgr.auto_lock
                print(f"[自動鎖定] {'開啟' if lock_mgr.auto_lock else '關閉'}")
            elif key == ord("n"):
                lock_mgr.cycle_target(latest_detections)
                servo_ctrl.reset()
                print(f"[切換目標] 目前鎖定 Track ID = {lock_mgr.locked_id}")

    finally:
        if capture is not None:
            capture.release()
        if mujoco_bridge is not None:
            mujoco_bridge.close()
        if coppelia_bridge is not None:
            coppelia_bridge.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
