"""
機械手臂馬達角度正向運動學補償器 (Motor Forward-Kinematics Camera Motion Compensation)

設計原則（確保 100% 可直接移植至未來 Raspberry Pi + 實體機械手臂）：
1. 不偷看模擬器的上帝相機座標！僅輸入機械手臂的 Servo 關節角度 (rotation, pitch, elbow, wrist_pitch)，
   透過純 NumPy 正向運動學 (Forward Kinematics) 即時算出手腕相機的 3D 位置 p_cam 與旋轉矩陣 R_cam。
2. 同時支援兩種主流追蹤架構：
   - 【Norfair 整合】：實作 `MotorFKTransformation(CoordinatesTransformation)` + 旋轉不變向量化 IoU 距離，
     讓 Norfair 的 Kalman Filter 直接在固定桌面世界座標系追蹤目標。
   - 【ByteTrack 整合】：實作 `compute_motor_fk_affine_warp` 與 `MotorCompensatedByteTracker`，
     僅由相鄰兩幀 Servo 角度算出 `2x3` 畫面仿射補償矩陣並呼叫 `multi_gmc`，零影像光流運算即可幫 ByteTrack 消除甩頭偏移！
3. 支援 `angle_lag_frames` 參數，可模擬或補償實體平價 Servo 命令與實際畫面之間的時間延遲。
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from norfair.camera_motion import CoordinatesTransformation
import norfair.distances as _nd
import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import STrack, multi_gmc


def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _quat_to_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _make_T(pos: tuple[float, float, float], rot: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return T


def so_arm100_camera_fk(
    rotation_rad: float,
    pitch_rad: float,
    elbow_rad: float,
    wrist_pitch_rad: float,
    wrist_roll_rad: float = -1.5708,
) -> tuple[np.ndarray, np.ndarray]:
    """
    純運動學推導：僅由 SO-ARM100 的 Servo 關節角度，計算末端相機在世界座標系的：
    - cam_pos : shape (3,) 相機光心 3D 座標 (公尺)
    - cam_rot : shape (3, 3) 相機旋轉矩陣 (欄向量分別為相機 +X 右、+Y 上、+Z 鏡頭後方)
    """
    T = np.eye(4, dtype=np.float64)

    # 1. Base -> Rotation_Pitch + Joint 'Rotation' (local +Y)
    T = T @ _make_T((0.0, -0.0452, 0.0165), _quat_to_mat(0.707105, 0.707108, 0.0, 0.0))
    T = T @ _make_T((0.0, 0.0, 0.0), _rot_y(rotation_rad))

    # 2. Rotation_Pitch -> Upper_Arm + Joint 'Pitch' (local +X)
    T = T @ _make_T((0.0, 0.1025, 0.0306), _rot_x(1.57079))
    T = T @ _make_T((0.0, 0.0, 0.0), _rot_x(pitch_rad))

    # 3. Upper_Arm -> Lower_Arm + Joint 'Elbow' (local +X)
    T = T @ _make_T((0.0, 0.11257, 0.028), _rot_x(-1.57079))
    T = T @ _make_T((0.0, 0.0, 0.0), _rot_x(elbow_rad))

    # 4. Lower_Arm -> Wrist_Pitch_Roll + Joint 'Wrist_Pitch' (local +X)
    T = T @ _make_T((0.0, 0.0052, 0.1349), _rot_x(-1.57079))
    T = T @ _make_T((0.0, 0.0, 0.0), _rot_x(wrist_pitch_rad))

    # 5. Wrist_Pitch_Roll -> Fixed_Jaw + Joint 'Wrist_Roll' (local +Y)
    T = T @ _make_T((0.0, -0.0601, 0.0), _rot_y(1.57079))
    T = T @ _make_T((0.0, 0.0, 0.0), _rot_y(wrist_roll_rad))

    # 6. Fixed_Jaw -> arm_camera
    R_cam_mount = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T_cam = T @ _make_T((0.0, -0.050, 0.048), R_cam_mount)
    return T_cam[:3, 3].copy(), T_cam[:3, :3].copy()


class MotorFKTransformation(CoordinatesTransformation):
    """
    Norfair 座標轉換器：利用當幀馬達正向運動學算出的相機位姿 (cam_pos, cam_rot)，
    在「當幀相機像素座標 (Relative)」與「固定桌面世界平面座標 (Absolute, 單位 mm)」之間雙向精確轉換。
    """

    def __init__(
        self,
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        width: int = 640,
        height: int = 480,
        fovy_deg: float = 52.0,
        ref_plane_z: float = 0.046,
        world_scale: float = 1000.0,
    ) -> None:
        self.cam_pos = np.asarray(cam_pos, dtype=np.float64)
        self.cam_rot = np.asarray(cam_rot, dtype=np.float64)
        self.width = width
        self.height = height
        self.cx = width * 0.5
        self.cy = height * 0.5
        self.focal_px = (height * 0.5) / math.tan(math.radians(fovy_deg) * 0.5)
        self.ref_plane_z = ref_plane_z
        self.world_scale = world_scale

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """像素座標 Nx2 (u, v) -> 固定桌面座標 (-X_mm, Y_mm)，使鏡頭朝向 -Y 時右方與 +U 對齊"""
        pts = np.asarray(points, dtype=np.float64)
        was_1d = pts.ndim == 1
        if was_1d:
            pts = pts.reshape(1, 2)

        x_norm = (pts[:, 0] - self.cx) / self.focal_px
        y_norm = -(pts[:, 1] - self.cy) / self.focal_px
        z_norm = -np.ones_like(x_norm)
        rays_cam = np.stack([x_norm, y_norm, z_norm], axis=1)
        rays_world = rays_cam @ self.cam_rot.T

        dz = rays_world[:, 2]
        dz_safe = np.where(dz < -1e-3, dz, -1e-3)
        lam = np.clip((self.ref_plane_z - self.cam_pos[2]) / dz_safe, 0.05, 5.0)

        world_xy = self.cam_pos[:2] + lam[:, None] * rays_world[:, :2]
        abs_pts = np.column_stack([-world_xy[:, 0] * self.world_scale, world_xy[:, 1] * self.world_scale])
        return abs_pts[0] if was_1d else abs_pts

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """固定桌面座標 Nx2 (-X_mm, Y_mm) -> 當幀像素座標 (u, v)"""
        pts = np.asarray(points, dtype=np.float64)
        was_1d = pts.ndim == 1
        if was_1d:
            pts = pts.reshape(1, 2)

        world_x = -pts[:, 0] / self.world_scale
        world_y = pts[:, 1] / self.world_scale
        world_xyz = np.column_stack([world_x, world_y, np.full(len(pts), self.ref_plane_z, dtype=np.float64)])

        rel_xyz = (world_xyz - self.cam_pos) @ self.cam_rot
        depth = np.maximum(1e-3, -rel_xyz[:, 2])

        u = self.cx + self.focal_px * (rel_xyz[:, 0] / depth)
        v = self.cy - self.focal_px * (rel_xyz[:, 1] / depth)
        rel_pts = np.column_stack([u, v])
        return rel_pts[0] if was_1d else rel_pts


def _rotation_safe_iou_matrix(candidates: np.ndarray, objects: np.ndarray) -> np.ndarray:
    """
    支援任意角度旋轉的向量化 IoU 距離矩陣 (1 - IoU)。
    自動對兩對角點取 min/max，避免手臂大幅旋轉後對角點順序翻轉導致內建 _validate_bboxes 報錯。
    """
    c_x1 = np.minimum(candidates[:, 0], candidates[:, 2])
    c_y1 = np.minimum(candidates[:, 1], candidates[:, 3])
    c_x2 = np.maximum(candidates[:, 0], candidates[:, 2])
    c_y2 = np.maximum(candidates[:, 1], candidates[:, 3])

    o_x1 = np.minimum(objects[:, 0], objects[:, 2])
    o_y1 = np.minimum(objects[:, 1], objects[:, 3])
    o_x2 = np.maximum(objects[:, 0], objects[:, 2])
    o_y2 = np.maximum(objects[:, 1], objects[:, 3])

    area_c = np.maximum(0.0, c_x2 - c_x1) * np.maximum(0.0, c_y2 - c_y1)
    area_o = np.maximum(0.0, o_x2 - o_x1) * np.maximum(0.0, o_y2 - o_y1)

    ix1 = np.maximum(c_x1[:, None], o_x1[None, :])
    iy1 = np.maximum(c_y1[:, None], o_y1[None, :])
    ix2 = np.minimum(c_x2[:, None], o_x2[None, :])
    iy2 = np.minimum(c_y2[:, None], o_y2[None, :])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    union = np.maximum(1e-9, area_c[:, None] + area_o[None, :] - inter)
    return 1.0 - (inter / union)


WORLD_BOX_IOU_DISTANCE = "iou"


def compute_motor_fk_affine_warp(
    tf_prev: MotorFKTransformation,
    tf_curr: MotorFKTransformation,
    nominal_depth_m: float = 0.65,
) -> np.ndarray:
    """
    完全不碰影像像素、且完全不依賴水平桌面假設！
    僅透過上一幀與本幀的馬達正向運動學 (R_prev, p_prev) -> (R_curr, p_curr)，
    將畫面 9 個採樣點沿上一幀 3D 視線投射至前方工作距離 (nominal_depth_m，即使鏡頭朝天或目標在半空彈跳也無地平線奇異點)，
    再重投影回本幀相機，於 <0.03 ms 求出 2x3 仿射變換矩陣 W 餵給 ByteTrack `multi_gmc`！
    """
    cx, cy = tf_prev.cx, tf_prev.cy
    dx, dy = cx * 0.45, cy * 0.45
    src_pts = np.array(
        [
            [cx, cy],
            [cx - dx, cy - dy],
            [cx + dx, cy - dy],
            [cx - dx, cy + dy],
            [cx + dx, cy + dy],
            [cx, cy - dy],
            [cx, cy + dy],
            [cx - dx, cy],
            [cx + dx, cy],
        ],
        dtype=np.float64,
    )
    # 1. 上一幀像素 -> 相機前方 3D 球面/工作距離點 (完全無須假設 z=0.046m 水平地面！)
    x_norm = (src_pts[:, 0] - tf_prev.cx) / tf_prev.focal_px
    y_norm = -(src_pts[:, 1] - tf_prev.cy) / tf_prev.focal_px
    z_norm = -np.ones_like(x_norm)
    rays_cam = np.stack([x_norm, y_norm, z_norm], axis=1)
    rays_world = rays_cam @ tf_prev.cam_rot.T
    rays_world /= np.linalg.norm(rays_world, axis=1, keepdims=True)
    pts_3d_world = tf_prev.cam_pos + nominal_depth_m * rays_world

    # 2. 重投影至本幀相機像素
    rel_xyz = (pts_3d_world - tf_curr.cam_pos) @ tf_curr.cam_rot
    depth = np.maximum(1e-3, -rel_xyz[:, 2])
    dst_u = tf_curr.cx + tf_curr.focal_px * (rel_xyz[:, 0] / depth)
    dst_v = tf_curr.cy - tf_curr.focal_px * (rel_xyz[:, 1] / depth)
    dst_pts = np.column_stack([dst_u, dst_v])

    # 3. 解最小平方仿射矩陣: [u_curr, v_curr] = [u_prev, v_prev, 1] @ A^T  (A shape = 2x3)
    ones = np.ones((len(src_pts), 1), dtype=np.float64)
    design = np.hstack([src_pts, ones])  # (9, 3)
    affine_T, _, _, _ = np.linalg.lstsq(design, dst_pts, rcond=None)  # (3, 2)
    return affine_T.T.copy()  # (2, 3)


def warp_xyxy_by_motor_fk(
    xyxy: tuple[float, float, float, float],
    tf_prev: MotorFKTransformation,
    tf_curr: MotorFKTransformation,
    nominal_depth_m: float = 0.65,
) -> tuple[float, float, float, float]:
    """利用相鄰兩幀馬達正向運動學，在 <0.03 ms 內預測上一幀目標框在本幀的新像素位置。"""
    warp = compute_motor_fk_affine_warp(tf_prev, tf_curr, nominal_depth_m=nominal_depth_m)
    x1, y1, x2, y2 = xyxy
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x1, y2, 1.0], [x2, y2, 1.0]],
        dtype=np.float64,
    )
    warped = corners @ warp.T  # (4, 2)
    wx1, wy1 = float(np.min(warped[:, 0])), float(np.min(warped[:, 1]))
    wx2, wy2 = float(np.max(warped[:, 0])), float(np.max(warped[:, 1]))
    return (wx1, wy1, wx2, wy2)


class MotorCompensatedByteTracker(BOTSORT):
    """
    結合馬達正向運動學補償的零光流高速追蹤器 (XYWH Kalman + 2階段 ByteTrack 配對 + Motor FK Warp)：
    完全關閉耗時的影像光流 (gmc_method='none') 與 Re-ID，改用 Servo 角度在 0.03ms 內算出的 `2x3` Warp 矩陣修正所有 Track！
    支援依鎖定框尺度動態調整等效工作深度 (nominal_depth_m)，改善近距離退縮時的平移視差補償。
    """

    def __init__(self, args: Any) -> None:
        args_dict = dict(vars(args))
        args_dict["gmc_method"] = "none"
        args_dict["with_reid"] = False
        args_dict.setdefault("proximity_thresh", 0.5)
        args_dict.setdefault("appearance_thresh", 0.8)
        from ultralytics.utils import IterableSimpleNamespace

        super().__init__(IterableSimpleNamespace(**args_dict))
        self._prev_tf: MotorFKTransformation | None = None
        self._curr_tf: MotorFKTransformation | None = None
        self._nominal_depth_m: float = 0.65

    def set_frame_transform(
        self,
        tf_curr: MotorFKTransformation,
        nominal_depth_m: float | None = None,
    ) -> None:
        self._prev_tf = self._curr_tf
        self._curr_tf = tf_curr
        if nominal_depth_m is not None:
            self._nominal_depth_m = float(np.clip(nominal_depth_m, 0.18, 1.50))

    def _pre_first_associate(
        self,
        strack_pool: list[STrack],
        unconfirmed: list[STrack],
        img: np.ndarray | None,
        results_high: Any,
    ) -> None:
        if self._prev_tf is not None and self._curr_tf is not None:
            warp = compute_motor_fk_affine_warp(
                self._prev_tf,
                self._curr_tf,
                nominal_depth_m=self._nominal_depth_m,
            )
            multi_gmc(strack_pool, warp)
            multi_gmc(unconfirmed, warp)


def load_servo_transformations_from_csv(
    joints_csv_path: Path,
    width: int = 640,
    height: int = 480,
    fovy_deg: float = 52.0,
    angle_lag_frames: int = 0,
) -> dict[int, MotorFKTransformation]:
    raw_angles: list[tuple[int, float, float, float, float]] = []
    with joints_csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_angles.append(
                (
                    int(row["frame"]),
                    float(row["rotation_rad"]),
                    float(row["pitch_rad"]),
                    float(row["elbow_rad"]),
                    float(row["wrist_pitch_rad"]),
                )
            )

    transforms: dict[int, MotorFKTransformation] = {}
    for idx, (frame_num, _, _, _, _) in enumerate(raw_angles):
        src_idx = max(0, min(len(raw_angles) - 1, idx - angle_lag_frames))
        _, rot, pitch, elbow, wp = raw_angles[src_idx]
        cam_pos, cam_rot = so_arm100_camera_fk(rot, pitch, elbow, wp)
        transforms[frame_num] = MotorFKTransformation(
            cam_pos=cam_pos,
            cam_rot=cam_rot,
            width=width,
            height=height,
            fovy_deg=fovy_deg,
        )
    return transforms
