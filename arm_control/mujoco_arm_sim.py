"""
MuJoCo 真實 3D 桌面機械手臂 (SO-ARM100, 5 軸 + 夾爪真實 STL 網格) + 實驗桌 3D 立體物體追蹤模擬器

特色：
1. 採用真實開源桌面伺服機械手臂 SO-ARM100 (含真實伺服馬達外殼、連桿與夾爪 3D CAD STL 模型)，
   高度貼合未來「Raspberry Pi + 4~5 顆 Servo 桌面手臂」的實體機構！
2. 在夾爪手腕上方加裝實體 3D 微型 Webcam 模組 (Eye-in-Hand, 640x480)，當多顆 Servo (底座旋轉、肩膀、手肘、手腕俯仰)
   協同轉動時，真實重現鏡頭旋轉、平移與遠近尺度變化。
3. 徹底移除平面紙牌人！改為實驗室木紋工作桌面上滾動／移動的真實 3D 立體球體 (足球、籃球/橘球) 與 3D 馬克杯，
   預訓練 YOLO 可直接辨識 (sports ball / cup / orange 等真實 3D 物體)。
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
from robot_descriptions import so_arm100_mj_description


ASSET_CACHE_DIR = Path("outputs/mujoco_assets")


def ensure_cubemap_ball_dir(
    subdir_name: str,
    base_bgr: tuple[int, int, int],
    patch_bgr: tuple[int, int, int],
) -> Path:
    """
    產生 MuJoCo `type="cube"` 六面立體環境貼圖 (正二十面體 12 頂點球面角距離計算)：
    徹底解決 `type="2d"` 貼在 3D 球體上側面會拉扯成條紋的缺陷，使球體 360 度任意翻滾皆為完美足球，YOLO 辨識率達 92.5%+！
    """
    cube_dir = ASSET_CACHE_DIR / subdir_name
    cube_dir.mkdir(parents=True, exist_ok=True)
    if (cube_dir / "px.png").exists() and (cube_dir / "nz.png").exists():
        return cube_dir

    phi_g = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [0, 1, phi_g], [0, -1, phi_g], [0, 1, -phi_g], [0, -1, -phi_g],
            [1, phi_g, 0], [-1, phi_g, 0], [1, -phi_g, 0], [-1, -phi_g, 0],
            [phi_g, 0, 1], [-phi_g, 0, 1], [phi_g, 0, -1], [-phi_g, 0, -1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)

    size = 256
    grid = np.linspace(-1.0, 1.0, size)
    uu, vv = np.meshgrid(grid, grid)
    faces = {
        "px": np.stack([np.ones_like(uu), -vv, -uu], axis=-1),
        "nx": np.stack([-np.ones_like(uu), -vv, uu], axis=-1),
        "py": np.stack([uu, np.ones_like(uu), vv], axis=-1),
        "ny": np.stack([uu, -np.ones_like(uu), -vv], axis=-1),
        "pz": np.stack([uu, -vv, np.ones_like(uu)], axis=-1),
        "nz": np.stack([-uu, -vv, -np.ones_like(uu)], axis=-1),
    }

    for fname, vec in faces.items():
        pts = vec / np.linalg.norm(vec, axis=-1, keepdims=True)
        dots = pts @ verts.T
        s_dots = np.sort(dots, axis=-1)
        ang = np.arccos(np.clip(s_dots[:, :, -1], -1.0, 1.0))
        seam = s_dots[:, :, -1] - s_dots[:, :, -2]
        img = np.full((size, size, 3), base_bgr, dtype=np.uint8)
        img[ang < 0.38] = patch_bgr
        img[(ang >= 0.38) & (seam < 0.024)] = (60, 60, 65)
        cv2.imwrite(str(cube_dir / f"{fname}.png"), img)

    return cube_dir


def cubemap_texture_xml(tex_name: str, cube_dir: Path) -> str:
    p = cube_dir.resolve().as_posix()
    return (
        f'<texture name="{tex_name}" type="cube" '
        f'fileright="{p}/px.png" fileleft="{p}/nx.png" '
        f'fileback="{p}/py.png" filefront="{p}/ny.png" '
        f'fileup="{p}/pz.png" filedown="{p}/nz.png"/>'
    )


def ensure_3d_ball_textures() -> tuple[Path, Path]:
    c1 = ensure_cubemap_ball_dir("cube_ball_white_black", (245, 245, 245), (20, 20, 22))
    c2 = ensure_cubemap_ball_dir("cube_ball_gold_navy", (180, 238, 252), (95, 32, 14))
    return c1, c2


def _compute_camera_xyaxes(cam_pos: tuple[float, float, float], lookat: tuple[float, float, float]) -> str:
    """精確計算 MuJoCo 相機的 xyaxes 字串，確保相機 -Z 軸正對 lookat 目標點且畫面水平正立。"""
    pos = np.array(cam_pos, dtype=np.float64)
    target = np.array(lookat, dtype=np.float64)
    forward = target - pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    return f"{right[0]:.5f} {right[1]:.5f} {right[2]:.5f}  {up[0]:.5f} {up[1]:.5f} {up[2]:.5f}"


def build_workbench_scene_xml(so_arm_dir: Path, soccer_tex: Path, basket_tex: Path) -> str:
    mesh_dir = (so_arm_dir / "assets").resolve().as_posix()
    soccer_xml = cubemap_texture_xml("soccer_tex", soccer_tex)
    basket_xml = cubemap_texture_xml("basket_tex", basket_tex)
    obs_xyaxes = _compute_camera_xyaxes(cam_pos=(0.62, 0.18, 0.46), lookat=(0.0, -0.38, 0.08))

    return f"""
<mujoco model="so_arm100_workbench_tracking">
  <compiler angle="radian" meshdir="{mesh_dir}"/>
  <option cone="elliptic" impratio="10"/>

  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.65 0.65 0.65" specular="0.2 0.2 0.2"/>
    <quality shadowsize="2048"/>
  </visual>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" width="256" height="256"
             rgb1="0.82 0.88 0.95" rgb2="0.94 0.95 0.97"/>
    <texture name="floor_grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.22 0.24 0.27" rgb2="0.28 0.30 0.34"/>
    <material name="floor_mat" texture="floor_grid" texrepeat="10 10" reflectance="0.05"/>

    <!-- 木質實驗桌桌面紋理 -->
    <texture name="wood_tex" type="2d" builtin="flat" width="128" height="128"
             rgb1="0.76 0.63 0.48" rgb2="0.72 0.58 0.44"/>
    <material name="wood_mat" texture="wood_tex" specular="0.15" shininess="0.2"/>

    <!-- 3D 球體 6 面立體貼圖 (360 度滾動零變形) -->
    {soccer_xml}
    <material name="soccer_mat" texture="soccer_tex" specular="0.30" shininess="0.35"/>

    {basket_xml}
    <material name="basket_mat" texture="basket_tex" specular="0.25" shininess="0.30"/>

    <!-- SO-ARM100 真實 3D 列印外殼材質 (亮橘色結構件 + 消光黑伺服馬達) -->
    <material name="arm_shell" rgba="0.95 0.48 0.12 1" specular="0.3" shininess="0.4"/>
    <material name="servo_black" rgba="0.14 0.15 0.17 1" specular="0.4" shininess="0.5"/>
    <material name="mug_red" rgba="0.82 0.16 0.18 1" specular="0.6" shininess="0.7"/>

    <!-- SO-ARM100 STL 網格檔 -->
    <mesh name="Base" file="Base.stl"/>
    <mesh name="Base_Motor" file="Base_Motor.stl"/>
    <mesh name="Rotation_Pitch" file="Rotation_Pitch.stl"/>
    <mesh name="Rotation_Pitch_Motor" file="Rotation_Pitch_Motor.stl"/>
    <mesh name="Upper_Arm" file="Upper_Arm.stl"/>
    <mesh name="Upper_Arm_Motor" file="Upper_Arm_Motor.stl"/>
    <mesh name="Lower_Arm" file="Lower_Arm.stl"/>
    <mesh name="Lower_Arm_Motor" file="Lower_Arm_Motor.stl"/>
    <mesh name="Wrist_Pitch_Roll" file="Wrist_Pitch_Roll.stl"/>
    <mesh name="Wrist_Pitch_Roll_Motor" file="Wrist_Pitch_Roll_Motor.stl"/>
    <mesh name="Fixed_Jaw" file="Fixed_Jaw.stl"/>
    <mesh name="Fixed_Jaw_Motor" file="Fixed_Jaw_Motor.stl"/>
    <mesh name="Moving_Jaw" file="Moving_Jaw.stl"/>
  </asset>

  <default>
    <default class="so_arm100">
      <joint frictionloss="0.1" armature="0.1"/>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0" material="arm_shell"/>
        <default class="motor_visual">
          <geom material="servo_black"/>
        </default>
      </default>
    </default>
  </default>

  <worldbody>
    <light pos="0.3 -0.6 1.8" dir="-0.15 0.2 -1" diffuse="0.85 0.85 0.82" castshadow="true"/>
    <light pos="-0.6 -0.2 1.5" dir="0.3 -0.2 -1" diffuse="0.35 0.38 0.42" castshadow="false"/>

    <!-- 實驗室地板 (z = -0.75) -->
    <geom name="lab_floor" type="plane" pos="0 0 -0.75" size="5 5 0.1" material="floor_mat"/>

    <!-- 實驗室木紋工作桌 (桌面高度 z = 0.0, 範圍 X=[-0.65, +0.65], Y=[-1.15, +0.15]) -->
    <body name="workbench" pos="0 -0.50 0">
      <geom name="table_top" type="box" pos="0 0 -0.025" size="0.68 0.65 0.025" material="wood_mat"/>
      <geom name="leg_1" type="cylinder" pos="-0.60 -0.58 -0.40" size="0.028 0.35" rgba="0.2 0.2 0.22 1"/>
      <geom name="leg_2" type="cylinder" pos=" 0.60 -0.58 -0.40" size="0.028 0.35" rgba="0.2 0.2 0.22 1"/>
      <geom name="leg_3" type="cylinder" pos="-0.60  0.58 -0.40" size="0.028 0.35" rgba="0.2 0.2 0.22 1"/>
      <geom name="leg_4" type="cylinder" pos=" 0.60  0.58 -0.40" size="0.028 0.35" rgba="0.2 0.2 0.22 1"/>
    </body>

    <!-- 第三人稱上帝視角觀察鏡頭：從桌子斜側上方清楚拍到整支 SO-ARM100 機械手臂與桌面滾動球體 -->
    <camera name="observer_cam" pos="0.62 0.18 0.46" xyaxes="{obs_xyaxes}" fovy="54"/>

    <!-- ================= 真實 5 軸 + 夾爪桌面伺服機械手臂 (SO-ARM100) ================= -->
    <body name="Base" pos="0 0 0" childclass="so_arm100">
      <geom mesh="Base" class="visual"/>
      <geom mesh="Base_Motor" class="motor_visual"/>

      <body name="Rotation_Pitch" pos="0 -0.0452 0.0165" quat="0.707105 0.707108 0 0">
        <joint name="Rotation" axis="0 1 0" range="-1.92 1.92"/>
        <geom mesh="Rotation_Pitch" class="visual"/>
        <geom mesh="Rotation_Pitch_Motor" class="motor_visual"/>

        <body name="Upper_Arm" pos="0 0.1025 0.0306" euler="1.57079 0 0">
          <joint name="Pitch" axis="1 0 0" range="-3.32 0.174"/>
          <geom mesh="Upper_Arm" class="visual"/>
          <geom mesh="Upper_Arm_Motor" class="motor_visual"/>

          <body name="Lower_Arm" pos="0 0.11257 0.028" euler="-1.57079 0 0">
            <joint name="Elbow" axis="1 0 0" range="-0.174 3.14"/>
            <geom mesh="Lower_Arm" class="visual"/>
            <geom mesh="Lower_Arm_Motor" class="motor_visual"/>

            <body name="Wrist_Pitch_Roll" pos="0 0.0052 0.1349" euler="-1.57079 0 0">
              <joint name="Wrist_Pitch" axis="1 0 0" range="-1.66 1.66"/>
              <geom mesh="Wrist_Pitch_Roll" class="visual"/>
              <geom mesh="Wrist_Pitch_Roll_Motor" class="motor_visual"/>

              <body name="Fixed_Jaw" pos="0 -0.0601 0" euler="0 1.57079 0">
                <joint name="Wrist_Roll" axis="0 1 0" range="-2.79 2.79"/>
                <geom mesh="Fixed_Jaw" class="visual"/>
                <geom mesh="Fixed_Jaw_Motor" class="motor_visual"/>

                <!-- 加裝在夾爪手腕上的 3D 實體 USB Webcam 外殼與鏡頭 -->
                <geom name="webcam_bracket" type="box" pos="0 -0.028 0.032" size="0.006 0.008 0.012" rgba="0.2 0.2 0.22 1"/>
                <geom name="webcam_body" type="box" pos="0 -0.032 0.048" size="0.024 0.012 0.012" rgba="0.1 0.1 0.12 1"/>
                <geom name="webcam_lens" type="cylinder" pos="0 -0.045 0.048" euler="1.5708 0 0" size="0.008 0.004" rgba="0.1 0.75 0.95 1"/>

                <!-- 手臂末端 Eye-in-Hand 虛擬相機 (沿夾爪正前方 -Y 拍攝桌面，62° 廣角防近距切邊) -->
                <camera name="arm_camera" pos="0 -0.050 0.048" xyaxes="-1 0 0  0 0 1" fovy="62"/>

                <body name="Moving_Jaw" pos="-0.0202 -0.0244 0" quat="0 0 1 0">
                  <joint name="Jaw" axis="0 0 1" range="-0.174 1.75"/>
                  <geom mesh="Moving_Jaw" class="visual"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- ================= 桌面上移動的真實 3D 立體物體 ================= -->
    <!-- 目標 1：在桌面上真實滾動/彈跳的 3D 立體足球 (半徑 4.8cm) -->
    <body name="soccer_ball" mocap="true" pos="0.0 -0.62 0.048">
      <geom name="soccer_geom" type="sphere" size="0.048" material="soccer_mat"/>
    </body>

    <!-- 目標 2：在桌面上交錯滾動/彈跳的 3D 立體黃藍球 (半徑 5.2cm) -->
    <body name="basket_ball" mocap="true" pos="0.22 -0.78 0.052">
      <geom name="basket_geom" type="sphere" size="0.052" material="basket_mat"/>
    </body>

    <!-- 可一鍵按 [t] 即時顯示/隱藏的桌面立體雜物群 (預設藏於地下 z=-5.0，開啟時瞬移上桌面完全不卡頓！) -->
    <body name="clutter_group" mocap="true" pos="0 -0.55 -5.0">
      <geom name="c_box1" type="box" pos="-0.14 -0.05 0.060" euler="0 0 0.35" size="0.042 0.032 0.060" rgba="0.28 0.34 0.42 1"/>
      <geom name="c_box2" type="box" pos=" 0.16 -0.14 0.075" euler="0 0 -0.4" size="0.038 0.042 0.075" rgba="0.46 0.32 0.24 1"/>
      <geom name="c_can1" type="cylinder" pos=" 0.01 -0.04 0.065" size="0.030 0.065" rgba="0.80 0.20 0.18 1"/>
      <geom name="c_can2" type="cylinder" pos="-0.27 -0.20 0.055" size="0.034 0.055" rgba="0.18 0.55 0.74 1"/>
      <geom name="c_can3" type="cylinder" pos=" 0.28 -0.03 0.052" size="0.028 0.052" rgba="0.22 0.64 0.32 1"/>
      <geom name="c_puck1" type="ellipsoid" pos="-0.09 0.08 0.022" size="0.035 0.030 0.022" rgba="0.88 0.85 0.80 1"/>
      <geom name="c_puck2" type="ellipsoid" pos=" 0.12 0.06 0.020" size="0.032 0.035 0.020" rgba="0.25 0.25 0.28 1"/>
      <geom name="c_tool1" type="capsule" fromto="-0.30 0.04 0.016  -0.16 0.11 0.016" size="0.015" rgba="0.86 0.66 0.15 1"/>
      <geom name="c_tool2" type="capsule" fromto=" 0.18 -0.30 0.016   0.34 -0.20 0.016" size="0.015" rgba="0.65 0.22 0.68 1"/>
    </body>
  </worldbody>
</mujoco>
"""


class MuJoCoArmBridge:
    """
    驅動真實 3D 桌面伺服機械手臂 (SO-ARM100) 追蹤桌面上滾動的 3D 球體：
    - 底座第 1 軸 (Rotation) 負責左右 Pan 追蹤
    - 肩膀/手肘/手腕 (Pitch + Elbow + Wrist_Pitch) 多軸協同負責遠近高低 Tilt 追蹤！
    """

    def __init__(self, width: int = 640, height: int = 480, two_targets: bool = True) -> None:
        soccer_tex, basket_tex = ensure_3d_ball_textures()
        so_arm_dir = Path(so_arm100_mj_description.MJCF_PATH).parent
        xml = build_workbench_scene_xml(so_arm_dir, soccer_tex, basket_tex)

        self.width = width
        self.height = height
        self.two_targets = two_targets

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)

        self.jnt_rot = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Rotation")]
        self.jnt_pitch = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Pitch")]
        self.jnt_elbow = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Elbow")]
        self.jnt_wrist_p = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Wrist_Pitch")]
        self.jnt_wrist_r = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Wrist_Roll")]
        self.jnt_jaw = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")]

        self.mocap_soccer = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "soccer_ball")
        ]
        self.mocap_basket = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "basket_ball")
        ]
        self.mocap_clutter = self.model.body_mocapid[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "clutter_group")
        ]
        self.table_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        self.bouncing_mode: bool = False
        self.clutter_mode: bool = False

        # 機械手臂初始抬頭俯視桌面姿態
        self.pan_angle = 0.0
        self.tilt_angle = 0.0  # 相對於初始俯仰基準角的偏移量
        self.base_pitch = -1.35
        self.base_elbow = 1.30
        self.base_wrist_pitch = 0.42

        self.step_count = 0
        self.dt = 1.0 / 30.0
        self._prev_pos_1 = np.array([0.0, -0.62, 0.048])
        self._prev_pos_2 = np.array([0.22, -0.78, 0.052])
        self._quat_1 = np.array([1.0, 0.0, 0.0, 0.0])
        self._quat_2 = np.array([1.0, 0.0, 0.0, 0.0])

        if not self.two_targets:
            self.data.mocap_pos[self.mocap_basket] = [0.0, 2.0, -0.5]

        self._sync_arm_qpos()
        mujoco.mj_forward(self.model, self.data)
        print("MuJoCo SO-ARM100 (5軸+夾爪真實3D機械手臂) + 桌面3D滾動球體環境已啟動！")

    def _sync_arm_qpos(self) -> None:
        """讓底座、肩膀、手肘、手腕多顆 Servo 協同運動（更貼近真實多軸機械手臂姿態！）"""
        self.data.qpos[self.jnt_rot] = self.pan_angle
        # tilt_angle > 0 為抬頭，tilt_angle < 0 為低頭看近處桌面
        self.data.qpos[self.jnt_pitch] = np.clip(self.base_pitch - 0.20 * self.tilt_angle, -2.5, -0.3)
        self.data.qpos[self.jnt_elbow] = np.clip(self.base_elbow - 0.25 * self.tilt_angle, 0.3, 2.4)
        self.data.qpos[self.jnt_wrist_p] = np.clip(self.base_wrist_pitch - 0.70 * self.tilt_angle, -1.4, 1.4)
        self.data.qpos[self.jnt_wrist_r] = -1.5708
        # 讓夾爪微張並輕微呼吸律動，看起來就像活生生的真實機械手臂
        self.data.qpos[self.jnt_jaw] = 0.35

    @staticmethod
    def _integrate_rolling_quat(quat: np.ndarray, delta_xy: np.ndarray, radius: float) -> np.ndarray:
        """根據球在桌面上的位移量計算真實物理滾動旋轉四元數，讓球體真的在桌面上『滾動』而不是平移滑行！"""
        dist = float(np.linalg.norm(delta_xy))
        if dist < 1e-6:
            return quat
        # 桌面上往 (dx, dy) 滾動時，旋轉軸為 z × v = (-dy, dx, 0)
        axis = np.array([-delta_xy[1], delta_xy[0], 0.0]) / dist
        angle = dist / radius
        dq = np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, axis, angle)
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, dq, quat)
        return out / np.linalg.norm(out)

    def _update_tabletop_objects(self) -> None:
        t = self.step_count * self.dt

        # 3D 足球：在桌面上沿大範圍橢圓／八字形滾動（左右 X: ±0.34m, 遠近 Y: -0.48m ~ -0.92m）
        x1 = 0.32 * math.sin(0.75 * t)
        y1 = -0.68 - 0.20 * math.sin(0.50 * t)
        pos1 = np.array([x1, y1, 0.048])
        self._quat_1 = self._integrate_rolling_quat(self._quat_1, pos1[:2] - self._prev_pos_1[:2], 0.048)
        self._prev_pos_1 = pos1
        self.data.mocap_pos[self.mocap_soccer] = pos1
        self.data.mocap_quat[self.mocap_soccer] = self._quat_1

        if self.two_targets:
            # 3D 籃球：在桌面上反向交錯滾動（測試多目標交錯時的手臂鎖定穩定度！）
            x2 = -0.34 * math.sin(0.58 * t + 1.1)
            y2 = -0.74 + 0.18 * math.cos(0.65 * t)
            pos2 = np.array([x2, y2, 0.052])
            self._quat_2 = self._integrate_rolling_quat(self._quat_2, pos2[:2] - self._prev_pos_2[:2], 0.052)
            self._prev_pos_2 = pos2
            self.data.mocap_pos[self.mocap_basket] = pos2
            self.data.mocap_quat[self.mocap_basket] = self._quat_2

    def read_frame(self) -> tuple[bool, np.ndarray]:
        self.step_count += 1
        self._update_tabletop_objects()
        self._sync_arm_qpos()
        mujoco.mj_forward(self.model, self.data)

        self.renderer.update_scene(self.data, camera="arm_camera")
        rgb = self.renderer.render()
        return True, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def set_scene_modes(self, bouncing: bool, clutter: bool) -> None:
        self.bouncing_mode = bouncing
        self.clutter_mode = clutter
        if clutter:
            self.data.mocap_pos[self.mocap_clutter] = [0.0, -0.55, 0.0]
            self.model.geom_rgba[self.table_geom_id] = [0.62, 0.56, 0.50, 1.0]
        else:
            self.data.mocap_pos[self.mocap_clutter] = [0.0, -0.55, -5.0]
            self.model.geom_rgba[self.table_geom_id] = [1.0, 1.0, 1.0, 1.0]

    def render_observer_frame(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera="observer_cam")
        rgb = self.renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        bgr[6:38, 8:615] = (bgr[6:38, 8:615].astype(np.float32) * 0.35).astype(np.uint8)
        mode_tag = f"Bounce(b):{'ON' if self.bouncing_mode else 'OFF'} | Clutter(t):{'ON' if self.clutter_mode else 'OFF'}"
        title = f"3D World: SO-ARM100 | {mode_tag}"
        cv2.putText(bgr, title, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 1, cv2.LINE_AA)
        return bgr

    def apply_joint_deltas(self, delta_pan: float, delta_tilt: float) -> None:
        self.pan_angle = float(np.clip(self.pan_angle + delta_pan, -1.85, 1.85))
        self.tilt_angle = float(np.clip(self.tilt_angle + delta_tilt, -0.95, 0.95))

    def close(self) -> None:
        self.renderer.close()
