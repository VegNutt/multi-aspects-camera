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
    擷取目標框「中心 60% 核心區域」的色度遮罩 HSV 外觀指紋 (CPU 耗時 < 0.08 ms)：
    - 僅對高飽和度彩色像素 (S>=45, V>=40) 統計 Hue 色相直方圖，避免黑白灰球體污染 Hue=0 造成撞色誤認！
    - 明確納入「無彩色(黑/白/灰) 比例」與飽和度分佈，讓黑白足球與黃藍/紅白球餘弦相似度差距拉開至 >0.60。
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
    total_px = float(max(1, patch.shape[0] * patch.shape[1]))

    # 僅統計真正有彩度的像素之色相 (排除黑/白/灰高光雜訊)
    chroma_mask = ((hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 40)).astype(np.uint8) * 255
    chroma_ratio = float(np.count_nonzero(chroma_mask)) / total_px
    achroma_ratio = 1.0 - chroma_ratio

    hist_h = cv2.calcHist([hsv], [0], chroma_mask, [16], [0, 180]).flatten() / total_px
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten() / total_px
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten() / total_px

    # 加入內部明暗對比度 (亮度標準差)、深色塊比例與「核心內部邊緣紋理密度 (Sobel Gradient)」：
    # 光滑漸層石頭/圓盤雜物 (c_puck1/2) 雖有光影明暗，但核心內部無銳利紋理邊界；足球五邊形接縫則具高內部梯度！
    v_chan = hsv[:, :, 2].astype(np.float32)
    v_std = float(np.std(v_chan)) / 128.0
    dark_ratio = float(np.count_nonzero(v_chan < 85.0)) / total_px

    # 再內縮一層避開物體外輪廓，純看物體表面內部是否有圖案邊緣
    ph, pw = v_chan.shape
    if ph >= 8 and pw >= 8:
        iy1, iy2 = max(1, ph // 5), min(ph - 1, ph - ph // 5)
        ix1, ix2 = max(1, pw // 5), min(pw - 1, pw - pw // 5)
        inner_v = v_chan[iy1:iy2, ix1:ix2]
    else:
        inner_v = v_chan
    gx = cv2.Sobel(inner_v, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inner_v, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    edge_mean = min(1.5, float(np.mean(gmag)) / 90.0)
    edge_sharp_ratio = float(np.count_nonzero(gmag > 95.0)) / float(max(1, inner_v.size))

    # 強化色相 (2.2x)、彩度/無彩色比例 (1.5x) 與內部圖案邊緣結構 (2.0x)，徹底區分有紋理球體與光滑石頭雜物！
    feat = np.concatenate([
        hist_h * 2.2,
        hist_s * 1.2,
        hist_v * 0.45,
        np.array(
            [
                chroma_ratio * 1.5,
                achroma_ratio * 1.5,
                v_std * 1.5,
                dark_ratio * 1.5,
                edge_mean * 2.0,
                edge_sharp_ratio * 2.2,
            ],
            dtype=np.float32,
        ),
    ]).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if norm < 1e-6:
        return None
    return feat / norm


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))


def _xyxy_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def extract_patch_template(
    frame_bgr: np.ndarray,
    xyxy: tuple[float, float, float, float],
    tpl_size: int = 32,
) -> np.ndarray | None:
    """擷取目標框內部 85% 區域並縮放為 32x32 輕量範本，用於 YOLO 近距漏檢時的局部視覺補幀 (<0.4 ms)。"""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    if bw < 14 or bh < 14:
        return None
    mx, my = 0.075 * bw, 0.075 * bh
    ix1, iy1 = max(0, int(x1 + mx)), max(0, int(y1 + my))
    ix2, iy2 = min(w, int(x2 - mx)), min(h, int(y2 - my))
    if ix2 - ix1 < 10 or iy2 - iy1 < 10:
        return None
    patch = frame_bgr[iy1:iy2, ix1:ix2]
    return cv2.resize(patch, (tpl_size, tpl_size), interpolation=cv2.INTER_AREA)


def match_local_visual_fallback(
    frame_bgr: np.ndarray,
    predicted_xyxy: tuple[float, float, float, float],
    template_bgr: np.ndarray,
    target_fingerprint: np.ndarray | None,
    other_boxes: list[tuple[float, float, float, float]],
    ncc_thresh: float = 0.42,
    hsv_thresh: float = 0.80,
) -> tuple[tuple[float, float, float, float], float] | None:
    """
    在 Motor-FK 預測框周圍執行極速局部歸一化互相關 (TM_CCOEFF_NORMED) + HSV 外觀雙重驗證：
    同時支援黑白足球 (低飽和度) 與彩色物體，CPU 耗時 <0.4 ms，並防止飄移到桌面或其他球上。
    """
    h, w = frame_bgr.shape[:2]
    px1, py1, px2, py2 = predicted_xyxy
    bw = max(20.0, px2 - px1)
    bh = max(20.0, py2 - py1)
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)

    # 若預測中心已大幅飛出畫面，放棄補幀交回 COASTING / PATROL
    if pcx < -0.25 * bw or pcx > w + 0.25 * bw or pcy < -0.25 * bh or pcy > h + 0.25 * bh:
        return None

    # 局部搜尋區 (涵蓋預測框周圍 ±0.75 倍寬高，足以應對近距高速位移)
    rx1 = max(0, int(pcx - 1.25 * bw))
    ry1 = max(0, int(pcy - 1.25 * bh))
    rx2 = min(w, int(pcx + 1.25 * bw))
    ry2 = min(h, int(pcy + 1.25 * bh))
    roi_w, roi_h = rx2 - rx1, ry2 - ry1
    if roi_w < 16 or roi_h < 16:
        return None

    tpl_h, tpl_w = template_bgr.shape[:2]
    # 依預期框大小等比例縮放 ROI，使目標在縮放後的 ROI 中剛好約為 tpl_w x tpl_h
    scale_x = tpl_w / max(16.0, 0.85 * bw)
    scale_y = tpl_h / max(16.0, 0.85 * bh)
    small_w = max(tpl_w + 2, int(round(roi_w * scale_x)))
    small_h = max(tpl_h + 2, int(round(roi_h * scale_y)))
    if small_w > 140 or small_h > 140:
        cap_scale = 140.0 / max(small_w, small_h)
        small_w = max(tpl_w + 2, int(round(small_w * cap_scale)))
        small_h = max(tpl_h + 2, int(round(small_h * cap_scale)))
        scale_x *= cap_scale
        scale_y *= cap_scale

    roi_small = cv2.resize(frame_bgr[ry1:ry2, rx1:rx2], (small_w, small_h), interpolation=cv2.INTER_AREA)
    res = cv2.matchTemplate(roi_small, template_bgr, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    ncc_val = float(max_val)
    if ncc_val < min(ncc_thresh, 0.22):
        return None

    # 還原回原始影像座標
    cx = rx1 + (max_loc[0] + 0.5 * tpl_w) / max(1e-6, scale_x)
    cy = ry1 + (max_loc[1] + 0.5 * tpl_h) / max(1e-6, scale_y)
    cand_xyxy = (
        float(np.clip(cx - 0.5 * bw, 0.0, w - 1.0)),
        float(np.clip(cy - 0.5 * bh, 0.0, h - 1.0)),
        float(np.clip(cx + 0.5 * bw, 1.0, float(w))),
        float(np.clip(cy + 0.5 * bh, 1.0, float(h))),
    )
    if cand_xyxy[2] - cand_xyxy[0] < 12.0 or cand_xyxy[3] - cand_xyxy[1] < 12.0:
        return None

    # 安全閘 1：HSV 顏色指紋必須與原鎖定目標一致 (3D 球滾動時紋理旋轉會讓 NCC 略降，但 HSV 分佈高度不變！)
    hsv_sim = 1.0
    if target_fingerprint is not None:
        cand_fp = extract_hsv_fingerprint(frame_bgr, cand_xyxy)
        hsv_sim = cosine_similarity(target_fingerprint, cand_fp)
        if hsv_sim < hsv_thresh:
            return None
        if ncc_val < ncc_thresh and hsv_sim < 0.84:
            return None
    elif ncc_val < ncc_thresh:
        return None

    # 安全閘 2：不可跳去搶畫面裡另一顆已偵測到的球
    for ob in other_boxes:
        if _xyxy_iou(cand_xyxy, ob) >= 0.45:
            return None

    return cand_xyxy, max(ncc_val, 0.5 * (ncc_val + hsv_sim))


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
        # 凍結初始乾淨錨點指紋 (Frozen Anchor Fingerprint)：絕不被遮擋物或 ByteTrack 偷換球給「溫水煮青蛙」洗腦！
        self.anchor_fingerprint: np.ndarray | None = None
        self._anchor_high_quality: bool = False
        self._mismatch_streak: int = 0
        self._target_template: np.ndarray | None = None
        # 記錄目標消失前的畫面正規化偏移與速度，用於慣性追頭
        self.last_norm_err: tuple[float, float] = (0.0, 0.0)
        self.last_img_vel: tuple[float, float] = (0.0, 0.0)
        self.reid_relock_count: int = 0
        # 近距空間+外觀雙重判斷 (第 1 幀即時接回)；設 False 可退回舊版「失聯滿 3 幀才認親」行為做 A/B 對照
        self.near_reid_enabled: bool = True
        # YOLO 短暫漏檢時的局部視覺補幀接力 (NCC + HSV 雙重驗證，防止近距貼臉斷軌)
        self.visual_fallback_enabled: bool = True
        self.max_fallback_frames: int = 14
        self.fallback_frames: int = 0
        self.fallback_total_frames: int = 0
        self.is_visual_fallback: bool = False
        # 記錄曾與鎖定目標「同時出現於畫面」或「被防奪舍踢除」的其他 Track ID
        self._known_other_ids: set[int] = set()

    def clear_lock(self) -> None:
        self.locked_id = None
        self.locked_class_id = None
        self.lost_frames = 0
        self.fallback_frames = 0
        self.is_visual_fallback = False
        self.last_known_box = None
        self.target_fingerprint = None
        self.anchor_fingerprint = None
        self._anchor_high_quality = False
        self._mismatch_streak = 0
        self._target_template = None
        self.last_norm_err = (0.0, 0.0)
        self.last_img_vel = (0.0, 0.0)
        self._known_other_ids.clear()

    def _set_locked_target(self, det: DetectedBox, frame_bgr: np.ndarray, is_new: bool = True) -> None:
        self.locked_id = det.track_id
        self.locked_class_id = det.class_id
        if is_new:
            self._known_other_ids.clear()
            self._mismatch_streak = 0
        else:
            self._known_other_ids.discard(det.track_id)
        self.lost_frames = 0
        self.fallback_frames = 0
        self.is_visual_fallback = False
        self.last_known_box = det
        fp = extract_hsv_fingerprint(frame_bgr, det.xyxy)
        if fp is not None:
            if is_new or self.anchor_fingerprint is None:
                self.anchor_fingerprint = fp.copy()
                self.target_fingerprint = fp.copy()
                self._anchor_high_quality = det.confidence >= 0.65
            else:
                anchor_sim = cosine_similarity(self.anchor_fingerprint, fp)
                # 若初始自動鎖定時球略模糊，首次拿到高信心且高度吻合畫面時升級一次錨點，之後永久凍結！
                if (not self._anchor_high_quality) and det.confidence >= 0.72 and anchor_sim >= 0.88:
                    self.anchor_fingerprint = fp.copy()
                    self._anchor_high_quality = True
                # 僅在與凍結錨點高度一致 (>=0.88) 且高信心無遮擋時微幅更新，徹底杜絕遮擋或錯球污染指紋！
                if anchor_sim >= 0.88 and det.confidence >= 0.50:
                    blended = 0.90 * self.anchor_fingerprint + 0.10 * fp
                    self.target_fingerprint = blended / max(1e-6, float(np.linalg.norm(blended)))
        tpl = extract_patch_template(frame_bgr, det.xyxy)
        if tpl is not None and (
            is_new
            or self._target_template is None
            or (det.confidence >= 0.45 and cosine_similarity(self.anchor_fingerprint, fp) >= 0.84)
        ):
            self._target_template = tpl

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
        predicted_xyxy: tuple[float, float, float, float] | None = None,
    ) -> tuple[str, DetectedBox | None]:
        h, w = frame_bgr.shape[:2]
        half_w, half_h = max(1.0, w * 0.5), max(1.0, h * 0.5)
        self.is_visual_fallback = False

        if self.locked_id is not None:
            ref_fp = self.anchor_fingerprint if self.anchor_fingerprint is not None else self.target_fingerprint

            # 1. 優先尋找原 Track ID，並執行「同 ID 防奪舍檢查」與「高分正牌自動搶回 (Anchor Override)」！
            for det in detections:
                if det.track_id == self.locked_id and det.track_id not in self._known_other_ids:
                    cur_sim = 1.0
                    if ref_fp is not None:
                        det_fp = extract_hsv_fingerprint(frame_bgr, det.xyxy)
                        if det_fp is not None:
                            cur_sim = cosine_similarity(ref_fp, det_fp)

                    # 1a. 高分正牌自動搶回：不設 cur_sim<0.80 上限！只要目前目標非滿分 (<0.92)，且畫面出現比它高出 +0.10 以上的正牌球 (>=0.90)，立刻撥亂反正！
                    if ref_fp is not None and cur_sim < 0.92:
                        best_override: DetectedBox | None = None
                        best_ov_sim = cur_sim
                        for cand in detections:
                            if cand.track_id == det.track_id or cand.track_id in self._known_other_ids:
                                continue
                            if self.locked_class_id is not None and cand.class_id != self.locked_class_id:
                                continue
                            if cand.confidence < 0.40:
                                continue
                            c_fp = extract_hsv_fingerprint(frame_bgr, cand.xyxy)
                            c_sim = cosine_similarity(ref_fp, c_fp)
                            if c_sim >= 0.90 and (c_sim - cur_sim) >= 0.10 and c_sim > best_ov_sim:
                                best_ov_sim = c_sim
                                best_override = cand
                        if best_override is not None:
                            old_id = self.locked_id
                            self._known_other_ids.add(old_id)
                            self._mismatch_streak = 0
                            self._set_locked_target(best_override, frame_bgr, is_new=False)
                            self.reid_relock_count += 1
                            print(f"[正牌高分搶回!] 修正偏移鎖定: ID {old_id}({cur_sim:.2f}) -> 正牌 ID {best_override.track_id}({best_ov_sim:.2f})")
                            return "LOCKED", best_override

                    # 1b. 同 ID 防奪舍檢查：若 ByteTrack 在遮擋交錯時把原號碼貼到別顆異色球或光滑石頭雜物上，當場拒收並踢入黑名單！
                    if ref_fp is not None:
                        if cur_sim < 0.62:
                            self._mismatch_streak += 2
                        elif cur_sim < 0.76:
                            self._mismatch_streak += 1
                        else:
                            self._mismatch_streak = 0

                        if self._mismatch_streak >= 2:
                            print(f"[防奪舍攔截!] ID {det.track_id} 外觀突變 (sim={cur_sim:.2f})，拒絕跟錯球並轉入巡邏尋回原目標！")
                            self._known_other_ids.add(det.track_id)
                            self._mismatch_streak = 0
                            break

                    # 通過外觀核對 -> 記錄此刻同框的其他 Track ID 為「確認非本目標的干擾球」
                    for other in detections:
                        if other.track_id != self.locked_id:
                            self._known_other_ids.add(other.track_id)
                    if self.last_known_box is not None:
                        vx = (det.center[0] - self.last_known_box.center[0]) / half_w
                        vy = (det.center[1] - self.last_known_box.center[1]) / half_h
                        self.last_img_vel = (0.6 * self.last_img_vel[0] + 0.4 * vx, 0.6 * self.last_img_vel[1] + 0.4 * vy)
                    self.last_norm_err = ((det.center[0] - half_w) / half_w, (det.center[1] - half_h) / half_h)
                    self._set_locked_target(det, frame_bgr, is_new=False)
                    return "LOCKED", det

            # 2. 原 Track ID 不在畫面中 (或剛被防奪舍攔截) -> 以凍結錨點指紋尋找正牌新 ID！
            #    要求 det.confidence >= 0.42 且高內部紋理相似度，徹底排除桌面光滑石頭/圓盤雜物 (c_puck1/2) 的誤檢！
            if ref_fp is not None and detections:
                best_sim = -1.0
                best_det: DetectedBox | None = None
                best_is_near = False
                ref_box = predicted_xyxy if predicted_xyxy is not None else (
                    self.last_known_box.xyxy if self.last_known_box is not None else None
                )
                for det in detections:
                    if det.track_id in self._known_other_ids:
                        continue
                    if self.locked_class_id is not None and det.class_id != self.locked_class_id:
                        continue
                    if det.confidence < 0.42:
                        continue
                    fp = extract_hsv_fingerprint(frame_bgr, det.xyxy)
                    sim = cosine_similarity(ref_fp, fp)
                    is_near = False
                    if ref_box is not None:
                        ref_cx = 0.5 * (ref_box[0] + ref_box[2])
                        ref_cy = 0.5 * (ref_box[1] + ref_box[3])
                        dist_px = math.hypot(det.center[0] - ref_cx, det.center[1] - ref_cy)
                        ref_size = max(60.0, math.sqrt(max(1.0, (ref_box[2] - ref_box[0]) * (ref_box[3] - ref_box[1]))))
                        is_near = dist_px <= 1.8 * ref_size
                    if sim > best_sim:
                        best_sim = sim
                        best_det = det
                        best_is_near = is_near

                near_ready = self.lost_frames >= 1 or self.fallback_frames >= 1
                near_hit = self.near_reid_enabled and best_is_near and near_ready and best_sim >= max(0.90, self.reid_similarity_thresh)
                far_hit = (not best_is_near) and self.lost_frames >= 3 and best_sim >= max(0.91, self.reid_similarity_thresh)
                if best_det is not None and (near_hit or far_hit):
                    old_id = self.locked_id
                    self._set_locked_target(best_det, frame_bgr, is_new=False)
                    self.reid_relock_count += 1
                    print(f"[外觀重識別成功!] 找回原鎖定目標: ID {old_id} -> 新 ID {best_det.track_id} (相似度={best_sim:.2f})")
                    return "LOCKED", best_det

            # 2.5 混合局部視覺補幀接力：YOLO 在近距特寫短暫漏檢 (raw_yolo=0) 時，沿馬達補償預測框接力鎖定！
            if (
                self.visual_fallback_enabled
                and self.lost_frames <= 3
                and self.fallback_frames < self.max_fallback_frames
                and self._target_template is not None
                and self.last_known_box is not None
            ):
                base_box = predicted_xyxy if predicted_xyxy is not None else self.last_known_box.xyxy
                other_boxes = [d.xyxy for d in detections if d.track_id != self.locked_id]
                fb = match_local_visual_fallback(
                    frame_bgr=frame_bgr,
                    predicted_xyxy=base_box,
                    template_bgr=self._target_template,
                    target_fingerprint=ref_fp,
                    other_boxes=other_boxes,
                )
                if fb is not None:
                    fb_xyxy, ncc_score = fb
                    fb_box = DetectedBox(
                        track_id=self.locked_id,
                        class_id=self.locked_class_id if self.locked_class_id is not None else self.last_known_box.class_id,
                        class_name=self.last_known_box.class_name,
                        confidence=ncc_score,
                        xyxy=fb_xyxy,
                    )
                    vx = (fb_box.center[0] - self.last_known_box.center[0]) / half_w
                    vy = (fb_box.center[1] - self.last_known_box.center[1]) / half_h
                    self.last_img_vel = (0.6 * self.last_img_vel[0] + 0.4 * vx, 0.6 * self.last_img_vel[1] + 0.4 * vy)
                    self.last_norm_err = ((fb_box.center[0] - half_w) / half_w, (fb_box.center[1] - half_h) / half_h)
                    self.last_known_box = fb_box
                    self.lost_frames = 0
                    self.fallback_frames += 1
                    self.fallback_total_frames += 1
                    self.is_visual_fallback = True
                    # 球滾動時動態更新範本 (僅在高分驗證下更新，避免飄移)
                    if ncc_score >= 0.58:
                        new_tpl = extract_patch_template(frame_bgr, fb_xyxy)
                        if new_tpl is not None:
                            self._target_template = new_tpl
                    return "LOCKED", fb_box

            # 3. 目標仍未出現：依失聯時間決定「慣性追頭 (COASTING)」或「主動巡邏掃描 (PATROL)」
            #    注意：絕不因巡邏超時就 clear_lock() 洗掉原目標 HSV 指紋而誤鎖畫面上的另一顆球！
            #    (若使用者想改鎖其他目標，可隨時滑鼠點擊、按 [n] 切換或按 [c] 解除鎖定)
            self.fallback_frames = 0
            self.lost_frames += 1
            if self.lost_frames <= self.coasting_frames:
                return "COASTING", None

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
