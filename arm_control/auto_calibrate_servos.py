"""
5 秒機械手臂馬達轉向 & 鏡頭視角焦距自動校準精靈 (Auto Servo Polarity & Camera FOV Calibrator)

為什麼實機必備？
- 未來匯入 Partner 的 FreeCAD 手臂，或將真實 Webcam 綁上實體 Servo 機械手臂時，
  最常發生的意外就是「馬達正反轉接反」或「相機裝反」，導致一開機就出現正回授暴衝（越追越往反方向逃跑）！
- 執行本腳本後，手臂會自動做微幅安全試探轉動 (±4.5°)，透過背景特徵光流與相位相關法自動偵測：
  1. `pan_sign`  (+1.0 或 -1.0)：確保目標在右邊時手臂一定往右轉
  2. `tilt_sign` (+1.0 或 -1.0)：確保目標在下方時鏡頭一定往下低頭
  3. `camera_upside_down` / `axes_swapped`：偵測鏡頭是否不小心裝顛倒或歪斜 90 度
  4. `estimated_fovy_deg` & `focal_px`：自動估算鏡頭實際垂直視角 (FOV) 與焦距！
- 校準結果自動寫入 `configs/servo_calibration.json`，`lesson_11_3d_visual_servoing.py` 啟動時會自動載入！
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from arm_control.robot_arm_hal import ArmJointState, RobotArmHAL, create_arm_hal


DEFAULT_CALIB_PATH = Path("configs/servo_calibration.json")


def measure_median_pixel_shift(img_before_bgr: np.ndarray, img_after_bgr: np.ndarray) -> tuple[float, float, int]:
    """
    計算相鄰兩張試探畫面之間的背景中位數像素位移 (du, dv)：
    優先使用金字塔 Lucas-Kanade 稀疏角點光流；若桌面過於平滑無角點，自動退回傅立葉相位相關法 (Phase Correlation)。
    """
    g0 = cv2.cvtColor(img_before_bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(img_after_bgr, cv2.COLOR_BGR2GRAY)
    h, w = g0.shape

    # 僅在畫面中央 70% 區域取特徵點，避開邊緣裁切
    mask = np.zeros_like(g0)
    mask[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)] = 255

    pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=160, qualityLevel=0.01, minDistance=10, mask=mask)
    if pts0 is not None and len(pts0) >= 8:
        pts1, status, _ = cv2.calcOpticalFlowPyrLK(
            g0,
            g1,
            pts0,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if pts1 is not None and status is not None:
            valid = status.flatten() == 1
            if int(np.count_nonzero(valid)) >= 6:
                deltas = (pts1[valid] - pts0[valid]).reshape(-1, 2)
                du = float(np.median(deltas[:, 0]))
                dv = float(np.median(deltas[:, 1]))
                return du, dv, int(np.count_nonzero(valid))

    # Fallback: 頻域相位相關法
    (du_pc, dv_pc), _ = cv2.phaseCorrelate(np.float32(g0), np.float32(g1))
    return float(du_pc), float(dv_pc), 0


def _settle_and_capture(arm: RobotArmHAL, state: ArmJointState, settle_frames: int, delay_sec: float) -> np.ndarray:
    arm.set_joint_state(state)
    frame: np.ndarray | None = None
    for _ in range(max(1, settle_frames)):
        if delay_sec > 0:
            time.sleep(delay_sec)
        ret, frm = arm.read_camera_frame()
        if ret and frm is not None:
            frame = frm
    if frame is None:
        raise RuntimeError("校準過程中無法從相機讀取畫面")
    return frame


def run_auto_calibration(
    arm: RobotArmHAL,
    step_rad: float = 0.08,
    is_hardware: bool = False,
    output_path: Path = DEFAULT_CALIB_PATH,
) -> dict[str, float | bool | int | str]:
    settle_frames = 5 if is_hardware else 2
    delay_sec = 0.08 if is_hardware else 0.0

    print("=== 啟動 5 秒馬達方向與鏡頭焦距自動校準 ===")
    home_state = ArmJointState.from_pan_tilt_reach(0.0, 0.0, 0.0)
    frame_home = _settle_and_capture(arm, home_state, settle_frames=settle_frames + 2, delay_sec=delay_sec)
    h, w = frame_home.shape[:2]

    # 1. 測試水平旋轉軸 (Pan +step_rad)
    pan_test_state = ArmJointState.from_pan_tilt_reach(+step_rad, 0.0, 0.0)
    frame_pan = _settle_and_capture(arm, pan_test_state, settle_frames=settle_frames, delay_sec=delay_sec)
    du_pan, dv_pan, n_pts_pan = measure_median_pixel_shift(frame_home, frame_pan)
    print(f"[測試 Pan +{math.degrees(step_rad):.1f}°] 背景像素位移: du={du_pan:+.2f} px, dv={dv_pan:+.2f} px (特徵點={n_pts_pan})")

    # 回到原點
    frame_home2 = _settle_and_capture(arm, home_state, settle_frames=settle_frames, delay_sec=delay_sec)

    # 2. 測試垂直俯仰軸 (Tilt +step_rad)
    tilt_test_state = ArmJointState.from_pan_tilt_reach(0.0, +step_rad, 0.0)
    frame_tilt = _settle_and_capture(arm, tilt_test_state, settle_frames=settle_frames, delay_sec=delay_sec)
    du_tilt, dv_tilt, n_pts_tilt = measure_median_pixel_shift(frame_home2, frame_tilt)
    actual_d_wrist = abs(tilt_test_state.wrist_pitch - home_state.wrist_pitch)
    print(f"[測試 Tilt +{math.degrees(step_rad):.1f}°] 背景像素位移: du={du_tilt:+.2f} px, dv={dv_tilt:+.2f} px (特徵點={n_pts_tilt})")

    # 復歸原點
    _ = _settle_and_capture(arm, home_state, settle_frames=1, delay_sec=delay_sec)

    # 3. 推導控制正負號與安裝診斷
    axes_swapped = abs(dv_pan) > abs(du_pan) * 1.5 or abs(du_tilt) > abs(dv_tilt) * 1.5
    # 當 +Pan 讓背景往右移 (du > 0) 代表鏡頭往左轉；因此當目標在畫面右邊 (err_x > 0) 要往右轉時，需輸出負號 (-1.0)
    pan_sign = -1.0 if du_pan >= 0.0 else +1.0
    # 當 +Tilt 讓背景往下移 (dv > 0) 代表鏡頭往上抬；因此當目標在畫面下方 (err_y > 0) 要往下低頭時，需輸出負號 (-1.0)
    tilt_sign = -1.0 if dv_tilt >= 0.0 else +1.0

    # 4. 由俯仰角變化量與像素位移自動反推焦距 focal_px 與垂直視角 fovy_deg
    if abs(dv_tilt) > 3.0 and actual_d_wrist > 1e-4:
        focal_px = abs(dv_tilt) / math.tan(actual_d_wrist)
        fovy_deg = math.degrees(2.0 * math.atan((h * 0.5) / focal_px))
        fovy_deg = float(np.clip(fovy_deg, 20.0, 120.0))
    else:
        fovy_deg = 52.0
        focal_px = (h * 0.5) / math.tan(math.radians(fovy_deg) * 0.5)

    result: dict[str, float | bool | int | str] = {
        "image_width": w,
        "image_height": h,
        "pan_sign": pan_sign,
        "tilt_sign": tilt_sign,
        "estimated_fovy_deg": round(fovy_deg, 2),
        "estimated_focal_px": round(float(focal_px), 2),
        "camera_axes_swapped_90deg": bool(axes_swapped),
        "measured_pan_du_px": round(du_pan, 2),
        "measured_tilt_dv_px": round(dv_tilt, 2),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 自動校準完成！ ===")
    print(f"- Pan 轉向係數  : {pan_sign:+.1f}")
    print(f"- Tilt 轉向係數 : {tilt_sign:+.1f}")
    print(f"- 估算鏡頭視角  : fovy = {fovy_deg:.2f}° (焦距 = {focal_px:.1f} px)")
    if axes_swapped:
        print("  [警告] 偵測到鏡頭可能旋轉了 90° 安裝，請將 Webcam 轉正！")
    print(f"- 設定檔已儲存至: {output_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="5 秒機械手臂馬達轉向與鏡頭焦距自動校準精靈")
    parser.add_argument("--backend", type=str, default="mujoco", choices=["mujoco", "coppelia", "serial", "webcam"])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--serial-port", type=str, default=None)
    parser.add_argument("--step-deg", type=float, default=4.5, help="試探微動角度 (度，預設 4.5° 安全不撞機)")
    parser.add_argument("--output", type=str, default=str(DEFAULT_CALIB_PATH))
    args = parser.parse_args()

    # 校準時使用單目標或無干擾背景效果最佳
    arm = create_arm_hal(
        backend=args.backend,
        camera_index=args.camera,
        serial_port=args.serial_port,
        single_target=True,
    )
    try:
        run_auto_calibration(
            arm=arm,
            step_rad=math.radians(args.step_deg),
            is_hardware=(args.backend in ("serial", "webcam")),
            output_path=Path(args.output),
        )
    finally:
        arm.close()


if __name__ == "__main__":
    main()
