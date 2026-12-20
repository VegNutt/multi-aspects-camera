# 本週研發進度報告（2026/12/10 – 2026/12/20）

* **專案名稱**：移動攝影機 YOLO 多目標追蹤與機械手臂 3D 視覺伺服系統（Eye-in-Hand）
* **本週主軸**：量化評測調優（MOTA `35% → 91.0%`）、打破平面假設之 3D 雜亂桌面消融實驗、即時互動展示主程式，以及近距防斷軌與遮擋重識別強化。

---

## 一、 本週核心成果總覽

### 1. 排查初期低分根因，正式評測 MOTA 由 `35% ~ 48%` 躍升至 `91.0% ~ 91.6%`
透過拆解誤差來源（`FP = 0`，95% 扣分來自前端合成球漏檢），完成三項根因修復：
1. **360° 六面體 Cubemap 立體足球貼圖**：解決 MuJoCo `type="2d"` 球體滾動時赤道紋理拉伸變形問題。
2. **手腕相機廣角化（`fovy=62°`）與標準工作距（`45 ~ 80 cm`）**：解決近距切邊與誤判 `stop sign` 問題。
3. **偵測器評估升級（`yolo11s.pt`）**：零樣本合成球召回率從 `55%` 提升至 `94.5%`（`64 FPS`）。

| Tracker 方案（標準移動 + 遮擋 + 劇烈甩頭，360 幀） | IDF1 (%) ↑ | MOTA (%) ↑ | MOTP (%) ↑ | ID Switch ↓ | 純 Tracker CPU ↓ |
|---|---:|---:|---:|---:|---:|
| 1. ByteTrack (無補償, `buf=30`) | 45.8 | 84.9 | 86.7 | 23 | 0.41 ms |
| **2. ByteTrack + 馬達補償 (Motor FK)** | **56.4 (最高)** | **91.0** | **92.8 (最高)** | **5 (最低, -78%)** | **0.55 ms (快光流 6.7 倍)** |
| 3. BoT-SORT + 光流 GMC (`buf=30`) | 51.4 | 90.6 | 92.1 | 6 | 3.69 ms |
| 6. Norfair + 馬達補償 (綁定水平面 `z=0.046m`) | 51.2 | **91.6** | 92.0 | 6 | 0.64 ms |

---

### 2. 打破平面假設實驗（`Lesson 12`）：3D 上下彈跳球 + 髒亂雜物桌面 + 手臂前後伸縮
驗證 `ByteTrack + 馬達補償`（相鄰幀 3D 球面微移，零平面假設）與 `Norfair`（全域綁死水平桌面）在非平面複雜場景的差距：

| Tracker 方案（3D 彈跳 `Z=4.6~30cm` + 髒亂桌面） | IDF1 (%) ↑ | MOTA (%) ↑ | MOTP (%) ↑ | ID Switch ↓ | 誤報 FP ↓ | 純 CPU 耗時 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **ByteTrack + 馬達補償 (3D 球面 Motor FK)** | **55.0** | **85.6** | **90.9** | **9** | **68** | **0.82 ms (快光流 9.1 倍)** |
| BoT-SORT + 光流 GMC | 55.1 | 85.3 | 90.9 | 9 | 72 | 7.49 ms（雜物角點多耗時翻倍） |
| ❌ Norfair + 馬達補償 (綁死平面 `z=0.046m`) | **9.8 (雪崩)** | **28.3 (雪崩)** | 77.0 | 34 | **319** | 0.89 ms |

---

### 3. 全即時互動展示版 `Lesson 11` 與「近距高速通過防斷軌」徹底解決
* 新增即時熱切換快捷鍵：`[1-4]` 切換 4 種 Tracker、`[m]` 切換 `.pt/.onnx` 模型、`[b]` 開關 3D 彈跳球、`[t]` 開關髒亂雜物桌面、`[g]` 急甩防震測試。
* 針對球貼近鏡頭（`< 0.30 m`）時 YOLO 漏檢與近距視差造成斷軌問題，實作：
  1. **動態自適應深度 Motor FK**：依目標框像素大小即時估算工作深度（`0.20 ~ 1.20 m`），修正近距後退平移視差。
  2. **混合局部視覺補幀接力（`< 0.4 ms` CPU）**：當 YOLO 近距貼臉短暫漏檢時，沿 Motor-FK 預測框以局部 `NCC + 旋轉不變 HSV 雙重驗證` 無縫接力（畫面顯示橘色 `[FALLBACK]` 框），撐過漏檢區間不斷線。

| 同場景 600 幀（20 秒）近距追擊對照 | V1：原始參數 | V2：參數調優 | **V3：動態深度 FK + 局部視覺補幀** |
|---|---:|---:|---:|
| **全程鎖定率** | 401 / 600（66.8%） | 558 / 600（93.0%） | **598 / 600（99.7%）** |
| **近距（`< 0.32 m`）鎖定率** | 116 / 157（73.9%） | 133 / 160（83.1%） | **162 / 164（98.8%）** |
| **中斷跟丟次數** | 12 次 | 9 次 | **1 次（-91.7%）** |
| **最長連續跟丟** | 174 幀（5.8 秒） | 19 幀（0.6 秒） | **2 幀（0.07 秒，-98.9%）** |
| **鎖定 ID 改變次數** | 1 次 | 0 次 | **0 次** |

---

### 4. 雜亂遮擋防誤鎖他球強化（凍結錨點指紋 + 同 ID 防奪舍攔截 + 正牌高分自動搶回）
* **排查問題**：開啟 Clutter 雜物遮擋時，除了原本 `PATROL` 超時 `clear_lock()` 與 1D HSV 低飽和度雜訊外，最隱蔽的根因是**底層 ByteTrack 僅看 IoU 不看顏色，在罐子後方兩球交錯瞬間會把原 `track_id` 貼到別顆球上**，而上層盲信同 ID 並每幀執行 EMA 更新，導致基準指紋被「溫水煮青蛙」洗成錯球的顏色。
* **工程解法**（[target_recovery_reid.py](file:///d:/myProject/arm_control/target_recovery_reid.py)）：
  1. **凍結初始錨點指紋（`anchor_fingerprint`）**：鎖定高信心乾淨畫面後永久凍結基準指紋，徹底杜絕遮擋物或錯球污染記憶。
  2. **同 ID 防奪舍攔截 + 正牌高分自動搶回（Anchor Override）**：即使 `track_id` 未變，每幀仍與凍結錨點核對外觀；一旦相似度跌破門檻（`< 0.56~0.70`）當場攔截拒收、留在原地巡邏等正牌球現身；若畫面同時出現錨點相似度高出 `+0.16` 以上的正牌球則立即撥亂反正切回。
  3. **色度遮罩 HSV + 局部明暗對比度（$\sigma_V$）+ 核心內部 Sobel 圖案邊緣紋理密度 + Re-ID 信心門檻（`conf >= 0.42`, `sim >= 0.90`）**：光滑漸層石頭／橢圓雜物（`c_puck1/2`）雖有明暗陰影但核心內部無銳利拼接邊緣，加入 Sobel 內部梯度特徵後，徹底杜絕最後誤鎖到桌面石頭雜物的問題。
* **Clutter 雜物全開 600 幀雙球實測驗證**：
  * **鎖定球 1（黑白足球）**：誤鎖另一顆球 **`0 幀`**、誤鎖桌面雜物 **`0 幀`**（5 次遮擋後皆以 `0.96 ~ 1.00` 相似度精準找回原球）。
  * **鎖定球 2（黃藍球）**：誤鎖另一顆球 **`0 幀`**（成功觸發 `[防奪舍攔截!]` 擋下 ByteTrack 遮擋換號，並以 `0.98` 相似度找回正牌球）。
  * **單元測試**：新增防奪舍與錨點指紋保護測試，共 **`7 passed`** 全數通過。

---

## 二、 產出檔案與影片清單

* **核心程式**：[motor_motion_compensation.py](file:///d:/myProject/arm_control/motor_motion_compensation.py)、[target_recovery_reid.py](file:///d:/myProject/arm_control/target_recovery_reid.py)、[lesson_11_3d_visual_servoing.py](file:///d:/myProject/lessons/lesson_11_3d_visual_servoing.py)、[lesson_12_3d_clutter_ablation.py](file:///d:/myProject/lessons/lesson_12_3d_clutter_ablation.py)
* **簡報與完整除錯文件**：[presentation.md](file:///d:/myProject/docs/presentation.md)（含 7 大工程踩坑實錄）、[progress-report.md](file:///d:/myProject/docs/progress-report.md)
* **展示影片（H.264，可直接嵌入簡報／Notion）**：
  * 標準四宮格評測：[quad_tracker_comparison.mp4](file:///d:/myProject/outputs/arm_benchmark/quad_tracker_comparison.mp4)
  * 3D 彈跳＋髒亂桌面對決：[bytetrack_vs_norfair_3d_clutter.mp4](file:///d:/myProject/outputs/clutter_3d_ablation/bytetrack_vs_norfair_3d_clutter.mp4)
  * `Lesson 11` 近距防斷軌追擊：[lesson11_close_range_tracking.mp4](file:///d:/myProject/outputs/lesson11_demo/lesson11_close_range_tracking.mp4)

---

## 三、 下週預計推進項目（Next Steps）

1. **匯入機構組 FreeCAD `.step` 模型**：將組員提供的 `.step` 拆轉為各連桿 `.stl`，補齊關節軸定義生成 `partner_arm.urdf` 並套入模擬與運動學模組。
2. **實體 USB Webcam + 樹莓派串口聯調**：確認實體舵機通訊協定與回授延遲（`<= 33 ms`），實測真實光影與目標物追蹤。
3. **整理並更新 GitHub PR**：將本週所有實作、測試與文件統一推送更新至遠端分支。
