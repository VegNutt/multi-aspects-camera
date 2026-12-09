"""
Lesson 09: 自動產生機械手臂移動鏡頭 + 遮擋測試影片與 100% 精準 Ground Truth (免人工標註！)

產出檔案 (位於 outputs/arm_benchmark/)：
1. arm_benchmark_raw.mp4        : 640x480 @ 30FPS 乾淨相機畫面 (供各組 Tracker 公平測試)
2. arm_benchmark_gt_preview.mp4 : 左側顯示 100% 精準 GT 標註框與遮擋狀態，右側顯示 SO-ARM100 3D 上帝視角
3. gt.txt                       : MOTChallenge 標準格式 (frame, id, x, y, w, h, 1, 1, visibility)
4. joint_states.csv             : 每幀同步記錄 5 顆 Servo 角度與相機 3D 位姿 (供 TODO 馬達補償使用)

測試劇本設計 (共 360 幀 / 12 秒)：
- Phase 1 (Frame 1~120)   : 機械手臂平滑掃描 (Smooth Pan/Tilt) + 3 顆 3D 球體交錯滾動
- Phase 2 (Frame 121~240) : 完整遮擋測試 (球滾過桌面中央灰色儀器盒後方，消失約 15~25 幀後重現)
- Phase 3 (Frame 241~360) : 機械手臂劇烈甩頭與晃動 (Fast Saccade & Shake，測試無 GMC 時的掉 ID 現象)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import shutil
import subprocess

import cv2
import mujoco
import numpy as np
from robot_descriptions import so_arm100_mj_description


BENCHMARK_DIR = Path("outputs/arm_benchmark")
ASSET_DIR = Path("outputs/mujoco_assets")
WIDTH = 640
HEIGHT = 480
FPS = 30
TOTAL_FRAMES = 360


def _draw_pentagon_ball_texture(path: Path, base_bgr: tuple[int, int, int], patch_bgr: tuple[int, int, int]) -> Path:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    tex = np.full((512, 1024, 3), base_bgr, dtype=np.uint8)
    rows = [85, 195, 315, 425]
    for r_idx, y in enumerate(rows):
        offset = 75 if r_idx % 2 == 1 else 0
        for x in range(60 + offset, 1000, 150):
            pts = np.array(
                [[x + 40 * math.cos(a), y + 40 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 6)[:-1]],
                dtype=np.int32,
            )
            cv2.fillPoly(tex, [pts], patch_bgr, cv2.LINE_AA)
            for p in pts:
                cv2.line(tex, (p[0], p[1]), (x, y), (50, 50, 50), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), tex)
    return path


def _draw_workbench_mat_texture(path: Path) -> Path:
    """建立帶有細微刻度線與木紋質感的實驗桌墊貼圖，讓光流法 (GMC) 有真實桌面背景特徵點可追蹤。"""
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    tex = np.full((512, 512, 3), (122, 160, 194), dtype=np.uint8)  # 溫潤木桌面色 (BGR)
    grain = rng.integers(-8, 9, size=(512, 512, 1), dtype=np.int16)
    tex = np.clip(tex.astype(np.int16) + grain, 0, 255).astype(np.uint8)

    # 加上實驗桌淺色格線與定位十字標記 (提供光流特徵角點，且不干擾 YOLO 球體辨識)
    for k in range(0, 512, 64):
        cv2.line(tex, (k, 0), (k, 512), (108, 144, 176), 1)
        cv2.line(tex, (0, k), (512, k), (108, 144, 176), 1)
    for y in range(32, 512, 64):
        for x in range(32, 512, 64):
            cv2.line(tex, (x - 4, y), (x + 4, y), (92, 126, 158), 1)
            cv2.line(tex, (x, y - 4), (x, y + 4), (92, 126, 158), 1)

    cv2.imwrite(str(path), tex)
    return path


def _compute_camera_xyaxes(cam_pos: tuple[float, float, float], lookat: tuple[float, float, float]) -> str:
    pos = np.array(cam_pos, dtype=np.float64)
    target = np.array(lookat, dtype=np.float64)
    forward = target - pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    return f"{right[0]:.5f} {right[1]:.5f} {right[2]:.5f}  {up[0]:.5f} {up[1]:.5f} {up[2]:.5f}"


def build_benchmark_xml(
    so_arm_dir: Path,
    wood_tex: Path,
    ball1_tex: Path,
    ball2_tex: Path,
    ball3_tex: Path,
) -> str:
    mesh_dir = (so_arm_dir / "assets").resolve().as_posix()
    obs_xyaxes = _compute_camera_xyaxes(cam_pos=(0.68, 0.20, 0.50), lookat=(0.0, -0.42, 0.08))

    return f"""
<mujoco model="so_arm100_benchmark">
  <compiler angle="radian" meshdir="{mesh_dir}"/>
  <option cone="elliptic" impratio="10"/>

  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
    <headlight ambient="0.46 0.46 0.46" diffuse="0.65 0.65 0.65" specular="0.2 0.2 0.2"/>
    <quality shadowsize="2048"/>
  </visual>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" width="256" height="256"
             rgb1="0.82 0.88 0.95" rgb2="0.94 0.95 0.97"/>
    <texture name="floor_grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.22 0.24 0.27" rgb2="0.28 0.30 0.34"/>
    <material name="floor_mat" texture="floor_grid" texrepeat="10 10" reflectance="0.05"/>

    <texture name="wood_tex" type="2d" file="{wood_tex.resolve().as_posix()}"/>
    <material name="wood_mat" texture="wood_tex" texrepeat="3 3" specular="0.12" shininess="0.2"/>

    <texture name="ball1_tex" type="2d" file="{ball1_tex.resolve().as_posix()}"/>
    <material name="ball1_mat" texture="ball1_tex" specular="0.3" shininess="0.4"/>

    <texture name="ball2_tex" type="2d" file="{ball2_tex.resolve().as_posix()}"/>
    <material name="ball2_mat" texture="ball2_tex" specular="0.3" shininess="0.4"/>

    <texture name="ball3_tex" type="2d" file="{ball3_tex.resolve().as_posix()}"/>
    <material name="ball3_mat" texture="ball3_tex" specular="0.3" shininess="0.4"/>

    <material name="arm_shell" rgba="0.95 0.48 0.12 1" specular="0.3" shininess="0.4"/>
    <material name="servo_black" rgba="0.14 0.15 0.17 1" specular="0.4" shininess="0.5"/>
    <material name="pillar_mat" rgba="0.26 0.30 0.36 1" specular="0.2" shininess="0.3"/>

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

    <geom name="lab_floor" type="plane" pos="0 0 -0.75" size="5 5 0.1" material="floor_mat"/>

    <!-- 工作桌與中央遮擋障礙物 (模擬桌上的電源供應器/治具盒，用來測試球滾過後方的遮擋找回 ID 能力！) -->
    <body name="workbench" pos="0 -0.55 0">
      <geom name="table_top" type="box" pos="0 0 -0.025" size="0.75 0.70 0.025" material="wood_mat"/>
      <geom name="obstacle_box" type="box" pos="0.0 -0.05 0.075" size="0.062 0.025 0.075" material="pillar_mat"/>
    </body>

    <camera name="observer_cam" pos="0.68 0.20 0.50" xyaxes="{obs_xyaxes}" fovy="54"/>

    <!-- SO-ARM100 5 軸 + 夾爪機械手臂 -->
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

                <geom name="webcam_bracket" type="box" pos="0 -0.028 0.032" size="0.006 0.008 0.012" rgba="0.2 0.2 0.22 1"/>
                <geom name="webcam_body" type="box" pos="0 -0.032 0.048" size="0.024 0.012 0.012" rgba="0.1 0.1 0.12 1"/>
                <geom name="webcam_lens" type="cylinder" pos="0 -0.045 0.048" euler="1.5708 0 0" size="0.008 0.004" rgba="0.1 0.75 0.95 1"/>

                <camera name="arm_camera" pos="0 -0.050 0.048" xyaxes="-1 0 0  0 0 1" fovy="52"/>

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

    <!-- 3 顆 3D 滾動目標球 (GT ID = 1, 2, 3) -->
    <body name="ball_1" mocap="true" pos="-0.22 -0.72 0.046">
      <geom name="ball_1_geom" type="sphere" size="0.046" material="ball1_mat"/>
    </body>
    <body name="ball_2" mocap="true" pos="0.22 -0.82 0.048">
      <geom name="ball_2_geom" type="sphere" size="0.048" material="ball2_mat"/>
    </body>
    <body name="ball_3" mocap="true" pos="0.05 -0.52 0.044">
      <geom name="ball_3_geom" type="sphere" size="0.044" material="ball3_mat"/>
    </body>
  </worldbody>
</mujoco>
"""


def _integrate_rolling_quat(quat: np.ndarray, delta_xy: np.ndarray, radius: float) -> np.ndarray:
    dist = float(np.linalg.norm(delta_xy))
    if dist < 1e-6:
        return quat
    axis = np.array([-delta_xy[1], delta_xy[0], 0.0]) / dist
    dq = np.zeros(4)
    mujoco.mju_axisAngle2Quat(dq, axis, dist / radius)
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, dq, quat)
    return out / np.linalg.norm(out)


def compute_arm_motion(frame_idx: int, t: float) -> tuple[float, float, str]:
    """
    產生三階段機械手臂運動軌跡 (回傳 pan_rad, tilt_offset_rad, phase_label)：
    - Phase 1 (1..120)  : 平滑巡航掃描
    - Phase 2 (121..240): 對準中央遮擋區並緩慢擺動，觀察球滾過障礙物後方再穿出
    - Phase 3 (241..360): 劇烈快速甩頭與微震動 (模擬機械手臂突然快速轉向造成的全局畫面位移！)
    """
    if frame_idx <= 120:
        pan = 0.22 * math.sin(1.3 * t)
        tilt = 0.08 * math.sin(1.8 * t)
        phase = "Phase 1: Smooth Arm Scan + Multi-Ball Crossing"
    elif frame_idx <= 240:
        pan = 0.14 * math.sin(1.0 * t)
        tilt = -0.04 + 0.06 * math.cos(1.4 * t)
        phase = "Phase 2: Full Occlusion Behind Obstacle Box"
    else:
        # 快速方波式平滑急甩 (Saccade) + 伺服馬達高頻微抖動
        local_t = t - 8.0
        saccade = 0.28 * math.tanh(4.5 * math.sin(3.4 * local_t))
        jitter = 0.035 * math.sin(22.0 * local_t)
        pan = saccade + jitter
        tilt = 0.12 * math.tanh(4.0 * math.cos(2.8 * local_t)) + 0.02 * math.cos(19.0 * local_t)
        phase = "Phase 3: Fast Arm Whip-Pan & Servo Shake"
    return pan, tilt, phase


def compute_ball_positions(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 障礙物位於 (0.0, -0.60)，因此 Y < -0.66 且 X 經過 0 附近時會被障礙物完整遮擋！
    # Ball 1 (黑白足球, 半徑 0.046): 左右大幅橫越障礙物後方 (-0.75m ~ -0.84m)
    p1 = np.array([
        0.30 * math.sin(0.95 * t - 0.6),
        -0.78 + 0.07 * math.cos(0.7 * t),
        0.046,
    ])
    # Ball 2 (黃藍足球, 半徑 0.048): 反向斜向穿梭障礙物後方與側邊 (-0.68m ~ -0.92m)
    p2 = np.array([
        -0.32 * math.sin(0.82 * t + 0.5),
        -0.82 + 0.10 * math.sin(0.6 * t),
        0.048,
    ])
    # Ball 3 (紅白足球, 半徑 0.044): 在障礙物前方近處桌面滾動 (-0.45m ~ -0.53m)，偶爾還會在前景遮擋後方球！
    p3 = np.array([
        0.22 * math.cos(1.15 * t),
        -0.49 + 0.035 * math.sin(1.5 * t),
        0.044,
    ])
    return p1, p2, p3


def main() -> None:
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    wood_tex = _draw_workbench_mat_texture(ASSET_DIR / "workbench_mat.png")
    b1_tex = _draw_pentagon_ball_texture(ASSET_DIR / "bench_ball1.png", (244, 244, 244), (20, 20, 22))
    b2_tex = _draw_pentagon_ball_texture(ASSET_DIR / "bench_ball2.png", (215, 242, 250), (65, 30, 15))
    b3_tex = _draw_pentagon_ball_texture(ASSET_DIR / "bench_ball3.png", (232, 238, 250), (20, 25, 95))

    so_arm_dir = Path(so_arm100_mj_description.MJCF_PATH).parent
    xml = build_benchmark_xml(so_arm_dir, wood_tex, b1_tex, b2_tex, b3_tex)

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    rgb_renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    seg_renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    seg_renderer.enable_segmentation_rendering()

    jnt_rot = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Rotation")]
    jnt_pitch = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Pitch")]
    jnt_elbow = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Elbow")]
    jnt_wrist_p = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Wrist_Pitch")]
    jnt_wrist_r = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Wrist_Roll")]
    jnt_jaw = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")]

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "arm_camera")
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    focal_px = (HEIGHT * 0.5) / math.tan(fovy_rad * 0.5)

    targets = [
        (1, "ball_1", "ball_1_geom", 0.046),
        (2, "ball_2", "ball_2_geom", 0.048),
        (3, "ball_3", "ball_3_geom", 0.044),
    ]
    mocap_ids = {
        gt_id: model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b_name)]
        for gt_id, b_name, _, _ in targets
    }
    geom_ids = {
        gt_id: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g_name)
        for gt_id, _, g_name, _ in targets
    }
    radii = {gt_id: r for gt_id, _, _, r in targets}

    prev_pos = {1: None, 2: None, 3: None}
    quats = {
        1: np.array([1.0, 0.0, 0.0, 0.0]),
        2: np.array([1.0, 0.0, 0.0, 0.0]),
        3: np.array([1.0, 0.0, 0.0, 0.0]),
    }

    raw_video_path = BENCHMARK_DIR / "arm_benchmark_raw.mp4"
    preview_video_path = BENCHMARK_DIR / "arm_benchmark_gt_preview.mp4"
    gt_path = BENCHMARK_DIR / "gt.txt"
    joints_path = BENCHMARK_DIR / "joint_states.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw_writer = cv2.VideoWriter(str(raw_video_path), fourcc, FPS, (WIDTH, HEIGHT))
    preview_writer = cv2.VideoWriter(str(preview_video_path), fourcc, FPS, (WIDTH * 2, HEIGHT))

    total_gt_boxes = 0
    occluded_events = 0

    try:
        with (
            gt_path.open("w", newline="", encoding="utf-8") as gt_file,
            joints_path.open("w", newline="", encoding="utf-8") as joints_file,
        ):
            gt_csv = csv.writer(gt_file)
            joints_csv = csv.writer(joints_file)
            joints_csv.writerow([
                "frame",
                "time_sec",
                "rotation_rad",
                "pitch_rad",
                "elbow_rad",
                "wrist_pitch_rad",
                "cam_x",
                "cam_y",
                "cam_z",
                "cam_r00", "cam_r01", "cam_r02",
                "cam_r10", "cam_r11", "cam_r12",
                "cam_r20", "cam_r21", "cam_r22",
            ])

            for frame_idx in range(1, TOTAL_FRAMES + 1):
                t = (frame_idx - 1) / float(FPS)
                pan_rad, tilt_rad, phase_label = compute_arm_motion(frame_idx, t)

                data.qpos[jnt_rot] = pan_rad
                data.qpos[jnt_pitch] = -1.35 - 0.20 * tilt_rad
                data.qpos[jnt_elbow] = 1.30 - 0.25 * tilt_rad
                data.qpos[jnt_wrist_p] = 0.44 - 0.70 * tilt_rad
                data.qpos[jnt_wrist_r] = -1.5708
                data.qpos[jnt_jaw] = 0.35

                p1, p2, p3 = compute_ball_positions(t)
                for gt_id, pos in ((1, p1), (2, p2), (3, p3)):
                    if prev_pos[gt_id] is not None:
                        quats[gt_id] = _integrate_rolling_quat(
                            quats[gt_id], pos[:2] - prev_pos[gt_id][:2], radii[gt_id]
                        )
                    prev_pos[gt_id] = pos
                    data.mocap_pos[mocap_ids[gt_id]] = pos
                    data.mocap_quat[mocap_ids[gt_id]] = quats[gt_id]

                mujoco.mj_forward(model, data)

                # 記錄精確馬達角度與相機 3D 外參 (供未來 TODO 1 馬達補償使用)
                cam_pos = data.cam_xpos[cam_id]
                cam_mat = data.cam_xmat[cam_id]
                joints_csv.writerow([
                    frame_idx,
                    f"{t:.4f}",
                    f"{data.qpos[jnt_rot]:.6f}",
                    f"{data.qpos[jnt_pitch]:.6f}",
                    f"{data.qpos[jnt_elbow]:.6f}",
                    f"{data.qpos[jnt_wrist_p]:.6f}",
                    *(f"{v:.6f}" for v in cam_pos),
                    *(f"{v:.6f}" for v in cam_mat),
                ])

                # 1. 渲染乾淨手臂相機畫面
                rgb_renderer.update_scene(data, camera="arm_camera")
                arm_bgr = cv2.cvtColor(rgb_renderer.render(), cv2.COLOR_RGB2BGR)
                raw_writer.write(arm_bgr)

                # 2. 渲染像素級精準 Segmentation Mask，自動計算 100% 精準 2D GT 與遮擋比例
                seg_renderer.update_scene(data, camera="arm_camera")
                seg = seg_renderer.render()
                geom_type_code = int(mujoco.mjtObj.mjOBJ_GEOM)
                if np.any(seg[:, :, 1] == geom_type_code):
                    seg_obj_id, seg_obj_type = seg[:, :, 0], seg[:, :, 1]
                else:
                    seg_obj_id, seg_obj_type = seg[:, :, 1], seg[:, :, 0]

                preview_left = arm_bgr.copy()
                gt_colors = {1: (60, 255, 60), 2: (0, 215, 255), 3: (120, 130, 255)}

                for gt_id in (1, 2, 3):
                    g_id = geom_ids[gt_id]
                    mask = (seg_obj_type == geom_type_code) & (seg_obj_id == g_id)
                    vis_pixels = int(np.count_nonzero(mask))

                    # 計算若無遮擋時該球在相機距離下的理論像素面積，求得精確 visibility 比例
                    ball_world = data.mocap_pos[mocap_ids[gt_id]]
                    dist = float(np.linalg.norm(ball_world - cam_pos))
                    expected_area = math.pi * ((focal_px * radii[gt_id] / max(0.1, dist)) ** 2)
                    visibility = min(1.0, vis_pixels / max(1.0, expected_area))

                    if vis_pixels >= 45 and visibility >= 0.15:
                        ys, xs = np.where(mask)
                        x1, y1 = int(xs.min()), int(ys.min())
                        x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
                        bw, bh = x2 - x1, y2 - y1

                        gt_csv.writerow([
                            frame_idx,
                            gt_id,
                            f"{x1:.2f}",
                            f"{y1:.2f}",
                            f"{bw:.2f}",
                            f"{bh:.2f}",
                            1,
                            1,
                            f"{visibility:.3f}",
                        ])
                        total_gt_boxes += 1

                        col = gt_colors[gt_id]
                        cv2.rectangle(preview_left, (x1, y1), (x2, y2), col, 2)
                        cv2.putText(
                            preview_left,
                            f"GT#{gt_id} vis:{visibility:.0%}",
                            (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            col,
                            1,
                            cv2.LINE_AA,
                        )
                    else:
                        occluded_events += 1

                # 左上角標示當前測試階段
                preview_left[6:64, 8:632] = (preview_left[6:64, 8:632].astype(np.float32) * 0.32).astype(np.uint8)
                cv2.putText(
                    preview_left,
                    f"Frame {frame_idx:03d}/{TOTAL_FRAMES} | Auto Ground Truth (Pixel-Exact)",
                    (15, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (100, 255, 100),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    preview_left,
                    phase_label,
                    (15, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (80, 220, 255),
                    1,
                    cv2.LINE_AA,
                )

                # 右側渲染上帝視角
                rgb_renderer.update_scene(data, camera="observer_cam")
                obs_bgr = cv2.cvtColor(rgb_renderer.render(), cv2.COLOR_RGB2BGR)
                obs_bgr[6:38, 8:540] = (obs_bgr[6:38, 8:540].astype(np.float32) * 0.35).astype(np.uint8)
                cv2.putText(
                    obs_bgr,
                    "3D Observer View (SO-ARM100 + Obstacle + 3 Balls)",
                    (15, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 230, 255),
                    1,
                    cv2.LINE_AA,
                )
                preview_writer.write(np.hstack([preview_left, obs_bgr]))

                if frame_idx == 1 or frame_idx % 90 == 0:
                    print(f"已產生 {frame_idx}/{TOTAL_FRAMES} 幀 ({phase_label})", flush=True)

    finally:
        raw_writer.release()
        preview_writer.release()
        rgb_renderer.close()
        seg_renderer.close()

    # 自動用 ffmpeg 轉為 H.264 (yuv420p)，讓 VS Code 內建播放器免裝插件即可直接播放！
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        for vp in (raw_video_path, preview_video_path):
            tmp = vp.with_name(f"_h264_{vp.name}")
            res = subprocess.run(
                [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(vp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                check=False,
            )
            if res.returncode == 0 and tmp.exists():
                tmp.replace(vp)

    print("\n=== 測試資料集與 100% 精準 Ground Truth 產生完成！ ===")
    print(f"- 原始測試影片   : {raw_video_path}")
    print(f"- GT 對照預覽影片: {preview_video_path}")
    print(f"- Ground Truth   : {gt_path} (共 {total_gt_boxes} 筆標註框，含 {occluded_events} 幀次遮擋/出鏡)")
    print(f"- 同步馬達角度   : {joints_path}")


if __name__ == "__main__":
    main()
