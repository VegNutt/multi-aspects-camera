"""
機械手臂硬體抽象層 (Robot Arm Hardware Abstraction Layer, HAL)

解決什麼問題？
- 以前 (Lesson 08)：主程式迴圈裡塞滿了 `if mujoco ... elif coppelia ... else webcam ...`，
  且只能傳遞簡單的 (d_pan, d_tilt)，讀不到各顆 Servo 的真實角度，未來換接實體手臂時得大改主程式。
- 現在 (RobotArmHAL)：規定所有模擬器與實體硬體都共用「完全相同的 4 個標準函式 (萬用插座)」：
    1. arm.read_camera_frame()   -> 取得當前相機 BGR 畫面
    2. arm.get_joint_state()     -> 讀取目前 6 顆 Servo 關節角度 (供馬達運動學補償 Tracker 使用)
    3. arm.set_joint_state(cmd)  -> 下達新的 6 顆 Servo 目標角度 (支援左右、上下、前後遠近伸縮！)
    4. arm.close()               -> 安全釋放資源

內建三種可一鍵切換的硬體後端 (--backend)：
- 'mujoco'   : 本機 3D SO-ARM100 模擬手臂 + 桌面大範圍遠近滾動 3D 球體
- 'coppelia' : 透過 ZeroMQ 連接 CoppeliaSim EDU 場景中的機械手臂與 Vision Sensor
- 'serial'   : 未來 Raspberry Pi / Windows 實機模式！讀取真實 USB Webcam，並將 6 軸 Servo 角度包成標準 JSON
               透過 UART/USB Serial (例如 COM3 或 /dev/ttyUSB0) 送給 Arduino / ESP32 / 舵機控制板
               (若尚未插上控制板，支援 Dry-Run 模式直接在終端機與畫面即時預覽送出的硬體封包！)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import math
import sys
from typing import Any

import cv2
import numpy as np


@dataclass
class ArmJointState:
    """標準化 6 軸桌面機械手臂關節狀態 (單位：弧度 rad)"""

    rotation: float = 0.0        # J1: 底座左右旋轉 (Pan)
    pitch: float = -1.45         # J2: 肩膀前後傾角 (控制前後伸展)
    elbow: float = 1.40          # J3: 手肘彎曲角   (控制前後伸展)
    wrist_pitch: float = 0.45    # J4: 手腕上下俯仰 (Tilt + 水平補償)
    wrist_roll: float = -1.5708  # J5: 手腕旋轉角
    jaw: float = 0.35            # J6: 夾爪開合角

    @classmethod
    def from_pan_tilt_reach(
        cls,
        pan_rad: float,
        tilt_rad: float,
        reach: float,
        jaw_rad: float = 0.35,
    ) -> ArmJointState:
        """
        將直觀的 3D 視覺伺服控制量轉換為 SO-ARM100 的 6 顆 Servo 角度：
        - pan_rad  : 左右旋轉角 (rad)
        - tilt_rad : 鏡頭上下俯仰微調角 (rad, 正值抬頭、負值低頭)
        - reach    : 前後遠近伸縮量 (範圍 [-0.50, +0.50]；負值縮回近處，正值向前伸長追遠處目標！)
                     係數 (+1.30 - 1.50 + 0.20 = 0) 經過運動學解耦，伸縮時會自動保持鏡頭水平俯角不亂翹！
        """
        r = float(np.clip(reach, -0.50, 0.50))
        pan = float(np.clip(pan_rad, -1.85, 1.85))
        tilt = float(np.clip(tilt_rad, -0.85, 0.85))

        pitch = float(np.clip(-1.45 + 1.30 * r, -2.50, -0.35))
        elbow = float(np.clip(1.40 - 1.50 * r, 0.35, 2.50))
        wrist_pitch = float(np.clip(0.45 + 0.20 * r - 0.85 * tilt, -1.45, 1.45))

        return cls(
            rotation=pan,
            pitch=pitch,
            elbow=elbow,
            wrist_pitch=wrist_pitch,
            wrist_roll=-1.5708,
            jaw=jaw_rad,
        )

    def to_degrees_dict(self) -> dict[str, float]:
        return {
            "J1": round(math.degrees(self.rotation), 1),
            "J2": round(math.degrees(self.pitch), 1),
            "J3": round(math.degrees(self.elbow), 1),
            "J4": round(math.degrees(self.wrist_pitch), 1),
            "J5": round(math.degrees(self.wrist_roll), 1),
            "J6": round(math.degrees(self.jaw), 1),
        }

    def to_serial_json_line(self) -> str:
        """產生送往 Arduino / ESP32 / 舵機控制板的單行 JSON 通訊指令"""
        return json.dumps(self.to_degrees_dict(), separators=(",", ":")) + "\n"


class RobotArmHAL(ABC):
    """所有機械手臂後端共用的統一硬體抽象層介面"""

    @abstractmethod
    def read_camera_frame(self) -> tuple[bool, np.ndarray | None]:
        """讀取當前手臂相機 BGR 影像"""

    @abstractmethod
    def get_joint_state(self) -> ArmJointState:
        """讀取當前機械手臂各關節角度 (弧度)"""

    @abstractmethod
    def set_joint_state(self, state: ArmJointState) -> None:
        """設定機械手臂各關節目標角度 (弧度)"""

    def render_observer_frame(self) -> np.ndarray | None:
        """(選用) 若為 3D 模擬器，回傳第三人稱上帝視角觀察畫面；實機則回傳 None"""
        return None

    def set_scene_modes(self, bouncing: bool, clutter: bool) -> None:
        """(選用) 模擬器動態切換 3D 彈跳球與桌面雜物模式"""
        return None

    @abstractmethod
    def close(self) -> None:
        """關閉相機與硬體通訊連線"""


class MuJoCoArmHAL(RobotArmHAL):
    """後端 1：MuJoCo 3D SO-ARM100 模擬手臂 (支援全 6 軸獨立控制與大範圍遠近滾動球)"""

    def __init__(self, width: int = 640, height: int = 480, two_targets: bool = True) -> None:
        import mujoco
        from arm_control.mujoco_arm_sim import MuJoCoArmBridge

        self._mujoco = mujoco
        self._sim = MuJoCoArmBridge(width=width, height=height, two_targets=two_targets)
        self._state = ArmJointState.from_pan_tilt_reach(0.0, 0.0, 0.0)
        self._apply_state_to_qpos()

    def _apply_state_to_qpos(self) -> None:
        d = self._sim.data
        d.qpos[self._sim.jnt_rot] = self._state.rotation
        d.qpos[self._sim.jnt_pitch] = self._state.pitch
        d.qpos[self._sim.jnt_elbow] = self._state.elbow
        d.qpos[self._sim.jnt_wrist_p] = self._state.wrist_pitch
        d.qpos[self._sim.jnt_wrist_r] = self._state.wrist_roll
        d.qpos[self._sim.jnt_jaw] = self._state.jaw

    def _update_wide_depth_balls(self) -> None:
        """讓桌面上的球有更明顯的『前後遠近 (-0.42m ~ -0.98m)』滾動，清楚展示手臂向前伸長與向後縮回！"""
        t = self._sim.step_count * self._sim.dt

        # 球 1 (黑白足球)：大幅度遠近 + 左右滾動 (若開啟 bouncing_mode 則加入 Z=4.8~28cm 3D 垂直彈跳！)
        x1 = 0.28 * math.sin(0.65 * t)
        y1 = -0.70 - 0.24 * math.sin(0.85 * t)
        z1 = 0.048 + (0.23 * abs(math.sin(2.3 * t)) if self._sim.bouncing_mode else 0.0)
        pos1 = np.array([x1, y1, z1])
        self._sim._quat_1 = self._sim._integrate_rolling_quat(
            self._sim._quat_1, pos1[:2] - self._sim._prev_pos_1[:2], 0.048
        )
        self._sim._prev_pos_1 = pos1
        self._sim.data.mocap_pos[self._sim.mocap_soccer] = pos1
        self._sim.data.mocap_quat[self._sim.mocap_soccer] = self._sim._quat_1

        if self._sim.two_targets:
            # 球 2 (黃藍足球)：反向遠近與左右交錯滾動 (+ 可選 3D 垂直彈跳)
            x2 = -0.30 * math.sin(0.52 * t + 1.2)
            y2 = -0.72 + 0.22 * math.cos(0.75 * t)
            z2 = 0.052 + (0.21 * abs(math.sin(1.9 * t + 1.0)) if self._sim.bouncing_mode else 0.0)
            pos2 = np.array([x2, y2, z2])
            self._sim._quat_2 = self._sim._integrate_rolling_quat(
                self._sim._quat_2, pos2[:2] - self._sim._prev_pos_2[:2], 0.052
            )
            self._sim._prev_pos_2 = pos2
            self._sim.data.mocap_pos[self._sim.mocap_basket] = pos2
            self._sim.data.mocap_quat[self._sim.mocap_basket] = self._sim._quat_2

    def read_camera_frame(self) -> tuple[bool, np.ndarray | None]:
        self._sim.step_count += 1
        self._update_wide_depth_balls()
        self._apply_state_to_qpos()
        self._mujoco.mj_forward(self._sim.model, self._sim.data)

        self._sim.renderer.update_scene(self._sim.data, camera="arm_camera")
        rgb = self._sim.renderer.render()
        return True, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def get_joint_state(self) -> ArmJointState:
        return ArmJointState(**vars(self._state))

    def set_joint_state(self, state: ArmJointState) -> None:
        self._state = ArmJointState(**vars(state))

    def render_observer_frame(self) -> np.ndarray | None:
        return self._sim.render_observer_frame()

    def set_scene_modes(self, bouncing: bool, clutter: bool) -> None:
        self._sim.set_scene_modes(bouncing=bouncing, clutter=clutter)

    def close(self) -> None:
        self._sim.close()


class CoppeliaArmHAL(RobotArmHAL):
    """後端 2：CoppeliaSim EDU ZeroMQ 機械手臂介面 (方便未來直接匯入 Partner 的 FreeCAD URDF 手臂)"""

    def __init__(
        self,
        sensor_path: str = "/Vision_sensor",
        joint_paths: tuple[str, ...] = ("/pan_joint", "/pitch_joint", "/elbow_joint", "/tilt_joint"),
    ) -> None:
        from coppeliasim_zmqremoteapi_client import RemoteAPIClient

        self._client = RemoteAPIClient()
        self._sim = self._client.require("sim")
        self._sensor = self._sim.getObject(sensor_path)
        self._handles: list[int | None] = []
        for jp in joint_paths:
            try:
                self._handles.append(self._sim.getObject(jp))
            except Exception:
                self._handles.append(None)

        self._sim.setStepping(True)
        if self._sim.getSimulationState() == self._sim.simulation_stopped:
            self._sim.startSimulation()
        self._state = ArmJointState.from_pan_tilt_reach(0.0, 0.0, 0.0)

    def read_camera_frame(self) -> tuple[bool, np.ndarray | None]:
        self._sim.step()
        img_bytes, res = self._sim.getVisionSensorImg(self._sensor)
        rx, ry = int(res[0]), int(res[1])
        if rx <= 0 or ry <= 0:
            return False, None
        if isinstance(img_bytes, str):
            img_bytes = img_bytes.encode("latin1")
        frm = np.frombuffer(img_bytes, dtype=np.uint8).reshape((ry, rx, 3))
        return True, cv2.cvtColor(cv2.flip(frm, 0), cv2.COLOR_RGB2BGR)

    def get_joint_state(self) -> ArmJointState:
        return ArmJointState(**vars(self._state))

    def set_joint_state(self, state: ArmJointState) -> None:
        self._state = ArmJointState(**vars(state))
        targets = (state.rotation, state.pitch, state.elbow, state.wrist_pitch)
        for handle, angle in zip(self._handles, targets):
            if handle is not None:
                self._sim.setJointTargetPosition(handle, angle)

    def close(self) -> None:
        try:
            self._sim.stopSimulation()
        except Exception:
            pass


class SerialRealArmHAL(RobotArmHAL):
    """
    後端 3：實體 Webcam + USB Serial 伺服馬達控制板介面 (為未來部署至 Raspberry Pi 預備！)
    - 若指定了 serial_port (如 'COM3' 或 '/dev/ttyUSB0')，會透過 pyserial 即時送出 JSON 馬達角度封包。
    - 若尚未連接實體控制板 (serial_port=None)，會以 Dry-Run 模式開啟真實 Webcam 並模擬記錄馬達角度，
      讓你現在就能拿水瓶或球在筆電鏡頭前測試「遠近伸縮控制訊號」！
    """

    def __init__(
        self,
        camera_index: int = 0,
        serial_port: str | None = None,
        baudrate: int = 115200,
    ) -> None:
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(camera_index, backend)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self._cap.isOpened():
            raise RuntimeError(f"無法開啟實體 Webcam (index={camera_index})")

        self._serial: Any | None = None
        if serial_port:
            import serial  # type: ignore[import-not-found]

            self._serial = serial.Serial(serial_port, baudrate=baudrate, timeout=0.02)
            print(f"已開啟實體馬達 Serial 通訊埠: {serial_port} @ {baudrate} bps")
        else:
            print("已啟動實體 Webcam + Serial Dry-Run 模式 (未指定 COM 埠，將於畫面顯示即時馬達封包)")

        self._state = ArmJointState.from_pan_tilt_reach(0.0, 0.0, 0.0)

    def read_camera_frame(self) -> tuple[bool, np.ndarray | None]:
        ret, frm = self._cap.read()
        return ret, frm if ret else None

    def get_joint_state(self) -> ArmJointState:
        return ArmJointState(**vars(self._state))

    def set_joint_state(self, state: ArmJointState) -> None:
        self._state = ArmJointState(**vars(state))
        if self._serial is not None:
            packet = self._state.to_serial_json_line().encode("utf-8")
            self._serial.write(packet)

    def close(self) -> None:
        self._cap.release()
        if self._serial is not None:
            self._serial.close()


def create_arm_hal(
    backend: str = "mujoco",
    camera_index: int = 0,
    serial_port: str | None = None,
    baudrate: int = 115200,
    single_target: bool = False,
) -> RobotArmHAL:
    b = backend.lower()
    if b == "mujoco":
        return MuJoCoArmHAL(width=640, height=480, two_targets=not single_target)
    if b == "coppelia":
        return CoppeliaArmHAL()
    if b in ("serial", "webcam"):
        return SerialRealArmHAL(camera_index=camera_index, serial_port=serial_port, baudrate=baudrate)
    raise ValueError(f"不支援的硬體後端 '{backend}'，請選擇 mujoco / coppelia / serial")
