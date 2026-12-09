"""
通用 URDF 正向運動學自動解析器 (Generic URDF Forward Kinematics Loader)

用途：
- 當機構組 Partner 從 FreeCAD (如 FreeCAD Robot Workbench / Cross / Overcross URDF Exporter) 匯出 `.urdf` 檔案後，
  無須手動推導或改寫任何 4x4 旋轉平移矩陣！
- 直接載入任意 `.urdf` 檔案，自動解析 `<link>` 與 `<joint>` 樹狀拓樸、`<origin xyz="..." rpy="..."/>` 以及任意方向 `<axis xyz="..."/>`，
  即可由關節角度陣列自動算出末端相機的 3D 位置 `cam_pos` 與旋轉矩陣 `cam_rot`，直接供給馬達運動學補償器使用！
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """標準 URDF RPY 轉換矩陣：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)"""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def axis_angle_to_matrix(axis: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues 旋轉公式：支援任意 3D 單位旋轉軸向 (例如 [1,0,0], [0,-1,0] 或斜向軸)"""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9 or abs(theta) < 1e-12:
        return np.eye(3, dtype=np.float64)
    ax, ay, az = axis / norm
    c, s = math.cos(theta), math.sin(theta)
    v = 1.0 - c
    return np.array(
        [
            [ax * ax * v + c, ax * ay * v - az * s, ax * az * v + ay * s],
            [ay * ax * v + az * s, ay * ay * v + c, ay * az * v - ax * s],
            [az * ax * v - ay * s, az * ay * v + ax * s, az * az * v + c],
        ],
        dtype=np.float64,
    )


def make_transform(xyz: tuple[float, float, float] | np.ndarray, rot: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = xyz
    return T


@dataclass(frozen=True)
class URDFJointSpec:
    name: str
    joint_type: str  # 'revolute', 'continuous', 'prismatic', 'fixed'
    parent_link: str
    child_link: str
    origin_T: np.ndarray  # 4x4 static origin transform
    axis: np.ndarray      # (3,) joint axis
    lower: float | None = None
    upper: float | None = None


class URDFKinematicsChain:
    """
    純 Python + NumPy 的通用 URDF 運動學鏈解析器 (零 ROS 依賴，Windows 與 Raspberry Pi 皆可直接執行)。
    """

    def __init__(
        self,
        urdf_path: str | Path,
        base_link: str | None = None,
        tip_link: str | None = None,
        camera_mount_T: np.ndarray | None = None,
    ) -> None:
        self.urdf_path = Path(urdf_path)
        if not self.urdf_path.exists():
            raise FileNotFoundError(f"找不到 URDF 檔案: {self.urdf_path}")

        tree = ET.parse(self.urdf_path)
        root = tree.getroot()
        self.robot_name = root.attrib.get("name", "unnamed_robot")

        all_links = {elem.attrib["name"] for elem in root.findall("link") if "name" in elem.attrib}
        child_to_joint: dict[str, URDFJointSpec] = {}
        child_links: set[str] = set()

        for j_elem in root.findall("joint"):
            j_name = j_elem.attrib["name"]
            j_type = j_elem.attrib.get("type", "fixed").lower()
            parent_el = j_elem.find("parent")
            child_el = j_elem.find("child")
            if parent_el is None or child_el is None:
                continue
            p_link = parent_el.attrib["link"]
            c_link = child_el.attrib["link"]

            orig_el = j_elem.find("origin")
            xyz = (0.0, 0.0, 0.0)
            rpy = (0.0, 0.0, 0.0)
            if orig_el is not None:
                if "xyz" in orig_el.attrib:
                    vals = [float(v) for v in orig_el.attrib["xyz"].split()]
                    xyz = (vals[0], vals[1], vals[2])
                if "rpy" in orig_el.attrib:
                    vals = [float(v) for v in orig_el.attrib["rpy"].split()]
                    rpy = (vals[0], vals[1], vals[2])

            axis_el = j_elem.find("axis")
            axis_arr = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if axis_el is not None and "xyz" in axis_el.attrib:
                axis_arr = np.array([float(v) for v in axis_el.attrib["xyz"].split()], dtype=np.float64)

            lim_el = j_elem.find("limit")
            lower = float(lim_el.attrib["lower"]) if (lim_el is not None and "lower" in lim_el.attrib) else None
            upper = float(lim_el.attrib["upper"]) if (lim_el is not None and "upper" in lim_el.attrib) else None

            spec = URDFJointSpec(
                name=j_name,
                joint_type=j_type,
                parent_link=p_link,
                child_link=c_link,
                origin_T=make_transform(xyz, rpy_to_matrix(*rpy)),
                axis=axis_arr,
                lower=lower,
                upper=upper,
            )
            child_to_joint[c_link] = spec
            child_links.add(c_link)

        # 自動偵測根連桿 (Root Base Link) 與末端連桿 (Tip Link)
        root_candidates = sorted(all_links - child_links)
        if base_link is None:
            if not root_candidates:
                raise ValueError("URDF 中找不到根連桿 (Root Link)")
            base_link = root_candidates[0]

        if tip_link is None:
            # 預設若有連桿名稱含 camera 則優先選取，否則選最深的末端連桿
            cam_links = [lk for lk in all_links if "cam" in lk.lower()]
            if cam_links:
                tip_link = sorted(cam_links)[0]
            else:
                parent_links = {j.parent_link for j in child_to_joint.values()}
                leaf_links = sorted(all_links - parent_links)
                tip_link = leaf_links[0] if leaf_links else base_link

        self.base_link = base_link
        self.tip_link = tip_link

        # 回溯建立從 base_link 到 tip_link 的有序運動學鏈
        chain_rev: list[URDFJointSpec] = []
        curr = tip_link
        while curr != base_link:
            if curr not in child_to_joint:
                raise ValueError(f"無法在 URDF 中找到從 '{base_link}' 通往 '{tip_link}' 的關節路徑 (斷於 '{curr}')")
            j_spec = child_to_joint[curr]
            chain_rev.append(j_spec)
            curr = j_spec.parent_link

        self.chain: list[URDFJointSpec] = list(reversed(chain_rev))
        self.active_joint_names: list[str] = [
            j.name for j in self.chain if j.joint_type in ("revolute", "continuous", "prismatic")
        ]
        self.camera_mount_T = (
            np.asarray(camera_mount_T, dtype=np.float64)
            if camera_mount_T is not None
            else np.eye(4, dtype=np.float64)
        )

    def forward_kinematics(
        self,
        joint_values: dict[str, float] | list[float] | tuple[float, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        輸入關節角 (可為依序排列的 list/tuple 或 {joint_name: angle_rad} 字典)，
        回傳 (cam_pos, cam_rot) 供 MotorFKTransformation 直接使用！
        """
        if isinstance(joint_values, dict):
            val_map = joint_values
        else:
            val_map = {
                name: float(joint_values[idx]) if idx < len(joint_values) else 0.0
                for idx, name in enumerate(self.active_joint_names)
            }

        T = np.eye(4, dtype=np.float64)
        for j in self.chain:
            T = T @ j.origin_T
            q = float(val_map.get(j.name, 0.0))
            if j.joint_type in ("revolute", "continuous"):
                T = T @ make_transform((0.0, 0.0, 0.0), axis_angle_to_matrix(j.axis, q))
            elif j.joint_type == "prismatic":
                norm = max(1e-9, float(np.linalg.norm(j.axis)))
                shift = (j.axis / norm) * q
                T = T @ make_transform(shift, np.eye(3, dtype=np.float64))

        T_cam = T @ self.camera_mount_T
        return T_cam[:3, 3].copy(), T_cam[:3, :3].copy()

    def summary(self) -> str:
        return (
            f"URDF Robot '{self.robot_name}': {self.base_link} -> {self.tip_link} | "
            f"Active Joints ({len(self.active_joint_names)}): {self.active_joint_names}"
        )
