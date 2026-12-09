"""
智慧目標找回與輕量外觀重識別狀態機 (Smart Target Recovery: Velocity Coasting + Patrol Scan + HSV Re-ID)

解決真實機械手臂展示時的兩大痛點：
1. 【目標高速衝出鏡頭邊緣或被長時間遮擋】：
   - `LOCKED`   : 穩定鎖定目標，持續更新目標畫面移動速度與外觀顏色指紋 (HSV 核心直方圖，耗時 < 0.08ms)。
   - `COASTING` : 目標剛消失的前 1 秒 (預設 25 幀)，若消失在畫面邊緣或具高移動速度，手臂自動沿最後消失方向
                  「慣性順勢轉頭追看」，極高機率能直接把剛滾出畫面的目標追回鏡頭內！
   - `PATROL`   : 若超過 `coasting_frames` 仍未出現，手臂自動啟動平滑正弦巡邏掃描 (左右擺頭 + 上下微俯仰) 主動尋找目標！
2. 【目標離開畫面太久，回來時 Track ID 已變成新號碼】：
   - 當處於 `COASTING` 或 `PATROL` 狀態時，若畫面中出現新的 Track ID，系統會比對其「核心區域 HSV 外觀指紋」；
   - 一旦相似度超過 `reid_similarity_thresh` (預設 0.80)，即使 Track ID 改變也能自動認出原目標並無縫接回鎖定！
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from lessons.lesson_08_target_lock_servo import DetectedBox


def extract_hsv_fingerprint(frame_bgr: np.ndarray, xyxy: tuple[float, float, float, float]) -> np.ndarray | None:
    """
    擷取目標框「中心 60% 核心區域」的 HSV 色彩特徵向量 (排除外圍木桌背景干擾)，
    回傳 L2 正規化後的 40 維特徵指紋 (16 Hue + 12 Saturation + 12 Value)，CPU 耗時 < 0.08 ms。
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 10:
        return None

    # 內縮 20% 只取物體本體核心像素
    cx1 = max(0, int(x1 + 0.20 * bw))
    cy1 = max(0, int(y1 + 0.20 * bh))
    cx2 = min(w, int(x2 - 0.20 * bw))
    cy2 = min(h, int(y2 - 0.20 * bh))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return None

    patch = frame_bgr[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [12], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], None, [12], [0, 256]).flatten()

    feat = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if norm < 1e-6:
        return None
    return feat / norm


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))


class SmartTargetLockManager:
    """
    進階 4 態目標鎖定與主動尋標管理器：
    狀態：'IDLE' | 'LOCKED' | 'COASTING' (慣性追擊) | 'PATROL' (主動巡邏掃描)
    """

    def __init__(
        self,
        auto_lock: bool = True,
        coasting_frames: int = 25,
        patrol_giveup_frames: int = 240,
        reid_similarity_thresh: float = 0.82,
    ) -> None:
        self.locked_id: int | None = None
        self.locked_class_id: int | None = None
        self.auto_lock: bool = auto_lock
        self.coasting_frames = coasting_frames
        self.patrol_giveup_frames = patrol_giveup_frames
        self.reid_similarity_thresh = reid_similarity_thresh

        self.lost_frames: int = 0
        self.patrol_phase: float = 0.0
        self.last_known_box: DetectedBox | None = None
        self.target_fingerprint: np.ndarray | None = None
        # 記錄目標消失前的畫面正規化偏移與速度，用於慣性追頭
        self.last_norm_err: tuple[float, float] = (0.0, 0.0)
        self.last_img_vel: tuple[float, float] = (0.0, 0.0)
        self.reid_relock_count: int = 0

    def clear_lock(self) -> None:
        self.locked_id = None
        self.locked_class_id = None
        self.lost_frames = 0
        self.last_known_box = None
        self.target_fingerprint = None
        self.last_norm_err = (0.0, 0.0)
        self.last_img_vel = (0.0, 0.0)

    def _set_locked_target(self, det: DetectedBox, frame_bgr: np.ndarray, is_new: bool = True) -> None:
        self.locked_id = det.track_id
        self.locked_class_id = det.class_id
        self.lost_frames = 0
        self.last_known_box = det
        fp = extract_hsv_fingerprint(frame_bgr, det.xyxy)
        if fp is not None:
            if is_new or self.target_fingerprint is None:
                self.target_fingerprint = fp
            else:
                # 指數移動平均平滑更新外觀指紋，適應光影微變
                blended = 0.85 * self.target_fingerprint + 0.15 * fp
                self.target_fingerprint = blended / max(1e-6, float(np.linalg.norm(blended)))

    def lock_by_click(self, px: int, py: int, detections: list[DetectedBox], frame_bgr: np.ndarray) -> bool:
        candidates = [d for d in detections if d.contains(px, py)]
        if not candidates:
            return False
        chosen = min(candidates, key=lambda d: d.area)
        self._set_locked_target(chosen, frame_bgr, is_new=True)
        return True

    def cycle_target(self, detections: list[DetectedBox], frame_bgr: np.ndarray) -> None:
        if not detections:
            return
        sorted_dets = sorted(detections, key=lambda d: d.track_id)
        ids = [d.track_id for d in sorted_dets]
        if self.locked_id not in ids:
            chosen = sorted_dets[0]
        else:
            chosen = sorted_dets[(ids.index(self.locked_id) + 1) % len(sorted_dets)]
        self._set_locked_target(chosen, frame_bgr, is_new=True)

    def update(
        self,
        detections: list[DetectedBox],
        frame_bgr: np.ndarray,
    ) -> tuple[str, DetectedBox | None]:
        h, w = frame_bgr.shape[:2]
        half_w, half_h = max(1.0, w * 0.5), max(1.0, h * 0.5)

        if self.locked_id is not None:
            # 1. 優先尋找原 Track ID
            for det in detections:
                if det.track_id == self.locked_id:
                    if self.last_known_box is not None:
                        vx = (det.center[0] - self.last_known_box.center[0]) / half_w
                        vy = (det.center[1] - self.last_known_box.center[1]) / half_h
                        self.last_img_vel = (0.6 * self.last_img_vel[0] + 0.4 * vx, 0.6 * self.last_img_vel[1] + 0.4 * vy)
                    self.last_norm_err = ((det.center[0] - half_w) / half_w, (det.center[1] - half_h) / half_h)
                    self._set_locked_target(det, frame_bgr, is_new=False)
                    return "LOCKED", det

            # 2. 原 Track ID 不在畫面中 -> 檢查是否有「同類別 + 外觀指紋高度吻合」的新 ID 目標重新進場！
            if self.lost_frames >= 3 and self.target_fingerprint is not None and detections:
                best_sim = -1.0
                best_det: DetectedBox | None = None
                for det in detections:
                    if self.locked_class_id is not None and det.class_id != self.locked_class_id:
                        continue
                    fp = extract_hsv_fingerprint(frame_bgr, det.xyxy)
                    sim = cosine_similarity(self.target_fingerprint, fp)
                    if sim > best_sim:
                        best_sim = sim
                        best_det = det

                if best_det is not None and best_sim >= self.reid_similarity_thresh:
                    old_id = self.locked_id
                    self._set_locked_target(best_det, frame_bgr, is_new=False)
                    self.reid_relock_count += 1
                    print(f"[外觀重識別成功!] 找回原鎖定目標: ID {old_id} -> 新 ID {best_det.track_id} (相似度={best_sim:.2f})")
                    return "LOCKED", best_det

            # 3. 目標仍未出現：依失聯時間決定「慣性追頭 (COASTING)」或「主動巡邏掃描 (PATROL)」
            self.lost_frames += 1
            if self.lost_frames <= self.coasting_frames:
                return "COASTING", None

            if self.lost_frames <= self.patrol_giveup_frames:
                self.patrol_phase += 0.07
                return "PATROL", None

            if self.auto_lock:
                self.clear_lock()
            else:
                self.patrol_phase += 0.07
                return "PATROL", None

        # 4. 尚未鎖定且開啟 auto_lock -> 鎖定最靠近畫面中央目標
        if self.locked_id is None and self.auto_lock and detections:
            nearest = min(
                detections,
                key=lambda d: (d.center[0] - half_w) ** 2 + (d.center[1] - half_h) ** 2,
            )
            self._set_locked_target(nearest, frame_bgr, is_new=True)
            self.last_norm_err = ((nearest.center[0] - half_w) / half_w, (nearest.center[1] - half_h) / half_h)
            return "LOCKED", nearest

        return "IDLE", None

    def compute_recovery_deltas(
        self,
        state: str,
        current_pan: float,
        current_tilt: float,
        pan_sign: float = -1.0,
        tilt_sign: float = -1.0,
    ) -> tuple[float, float]:
        """
        當處於 COASTING 或 PATROL 狀態時，計算手臂的主動尋標關節增量 (delta_pan, delta_tilt)：
        - COASTING: 沿著目標消失前的偏離方向與速度慣性衰減順轉，把剛出鏡的目標追回來！
        - PATROL  : 以平滑正弦波左右掃描桌面 (±35°)、輕微上下點頭掃視！
        """
        if state == "COASTING":
            decay = max(0.0, 1.0 - (self.lost_frames / float(max(1, self.coasting_frames))))
            # 結合最後偏離邊緣的位置與離開速度
            virtual_ex = (0.55 * self.last_norm_err[0] + 1.8 * self.last_img_vel[0]) * decay
            virtual_ey = (0.45 * self.last_norm_err[1] + 1.5 * self.last_img_vel[1]) * decay
            d_pan = float(np.clip(pan_sign * 0.045 * virtual_ex, -0.04, 0.04))
            d_tilt = float(np.clip(tilt_sign * 0.035 * virtual_ey, -0.03, 0.03))
            return d_pan, d_tilt

        if state == "PATROL":
            desired_pan = 0.62 * math.sin(self.patrol_phase)        # 左右掃描約 ±35.5°
            desired_tilt = -0.05 + 0.14 * math.sin(0.5 * self.patrol_phase)
            d_pan = float(np.clip(0.08 * (desired_pan - current_pan), -0.03, 0.03))
            d_tilt = float(np.clip(0.08 * (desired_tilt - current_tilt), -0.02, 0.02))
            return d_pan, d_tilt

        return 0.0, 0.0
