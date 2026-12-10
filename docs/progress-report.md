# 移動攝影機 YOLO 多目標追蹤與機械手臂視覺伺服專案 — 完整時間軸進度報告

* **報告日期**：2026 年 12 月 9 日
* **專案目標**：於多軸機械手臂末端架設攝影機（Eye-in-Hand），在鏡頭隨機械手臂旋轉、俯仰與前後伸縮的動態畫面中，穩定偵測並持續鎖定指定目標 ID，即時輸出伺服馬達控制指令；最終部署至 Raspberry Pi 與實體伺服機械手臂。
* **開發測試環境**：
  * CPU：Intel Core i5-11400H @ 2.70GHz
  * GPU：NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)
  * 軟體環境：Miniconda (`Python 3.10`, `PyTorch 2.6.0+cu124`, `Ultralytics 8.4`, `Norfair 2.3`, `MuJoCo 3.17`, `CoppeliaSim EDU 4.9`, `ONNX Runtime 1.23`)

---

## 一、 專案整體進度總覽（依時間順序）

| 時間區間 | 階段名稱 | 核心產出檔案 | 完成狀態 |
|---|---|---|---|
| **2026/10/29 – 11/01** | **階段一：基礎影像流程與移動鏡頭痛點探索** | `lesson_05_bytetrack_video.py`<br>`lesson_06_compare_trackers.py` | ✅ 已完成 |
| **2026/11/11** | **階段二：追蹤理論架構整理與跨平台 Webcam 驗證** | `CONCEPTS.md`<br>`lesson_07_webcam.py` | ✅ 已完成 |
| **2026/11/15 – 11/26** | **階段三：GPU 雙房間環境建置與模擬器協作架構選型** | `docs/isaac-sim-integration-plan.md`<br>`test_coppelia_camera.py`<br>`setup_coppelia_demo_scene.py` | ✅ 已完成 |
| **2026/12/09 (上)** | **階段四：真實 3D 桌面機械手臂模擬與單一目標鎖定控制** | `mujoco_arm_sim.py`<br>`lesson_08_target_lock_servo.py` | ✅ 已完成 |
| **2026/12/09 (中)** | **階段五：零人工標註自動 GT 評測集與馬達運動學補償突破** | `lesson_09_generate_arm_benchmark.py`<br>`motor_motion_compensation.py`<br>`lesson_10_evaluate_trackers.py` | ✅ 已完成 |
| **2026/12/09 (下)** | **階段六：3D 遠近伸縮視覺伺服、硬體抽象層 (HAL) 與邊緣模型匯出** | `robot_arm_hal.py`<br>`lesson_11_3d_visual_servoing.py`<br>`yolo26n.onnx` | ✅ 已完成 |
| **2026/12/09 (晚)** | **階段七：實機防呆與 FreeCAD 無縫對接套件（通用 URDF、自動校準、慣性巡邏與外觀重識別）** | `urdf_kinematics.py`<br>`auto_calibrate_servos.py`<br>`target_recovery_reid.py` | ✅ 已完成 |

---

## 二、 各階段詳細研發歷程與技術突破

### 階段一：基礎影像流程與移動鏡頭痛點探索（2026/10/29 – 2026/11/01）
1. **完成基礎偵測與追蹤管線**：
   * 於 WSL 環境完成 OpenCV MP4 逐幀解碼、`YOLO26n` 目標偵測及第一版 `ByteTrack` 多目標追蹤影片輸出（`lesson_05_bytetrack_video.py`），建立 `first_seen`、`missing_from_output`、`returned_to_output` 等軌跡生命週期診斷紀錄。
2. **發現移動攝影機核心痛點（`lesson_06_compare_trackers.py`）**：
   * 初步比較 `ByteTrack` 與 `BoT-SORT`（含光流全局運動補償 GMC 與外觀 Re-ID）後確認兩大關鍵問題：
     1. **鏡頭晃動破壞預測**：`ByteTrack` 的 Kalman Filter 假設背景靜止，當鏡頭大幅晃動時，全畫面物體同時位移導致新偵測框與舊預測框距離過遠而斷開（ID Switch）。
     2. **缺乏代表性 Ground Truth**：人工標註上千幀影片成本過高，且在取得真實機械手臂運動與同步關節角度前，僅能觀察唯一 ID 總數等代理數據，無法計算標準 **MOTA、IDF1、MOTP** 指標。

---

### 階段二：追蹤理論架構整理與跨平台 Webcam 驗證（2026/11/11）
1. **建立系統化技術文件（`CONCEPTS.md`）**：
   * 完整梳理影像張量表示、YOLO 偵測輸出、Kalman Filter 狀態預測與更新、匈牙利演算法（Linear Assignment）以及 ByteTrack 高低分框兩階段配對機制。
2. **跨平台即時串流驗證（`lesson_07_webcam.py`）**：
   * 在保持核心追蹤程式碼不變的前提下，將影像來源切換至實體 Webcam（相容 Linux `V4L2` 與 Windows 後端），並實作即時處理 FPS 監控介面。

---

### 階段三：GPU 雙房間環境建置與模擬器協作架構選型（2026/11/15 – 2026/11/26）
1. **硬碟空間規劃與 GPU Conda 環境建置**：
   * 考量系統碟空間限制，將 Miniconda 與套件快取統一部署至 `D:\Miniconda3`，建立支援 RTX 3060 CUDA 加速的獨立環境（`bytetrack` 與 `coppelia`）。
2. **雙人機構協作與模擬平台評估（`docs/isaac-sim-integration-plan.md`）**：
   * 與負責機構設計（FreeCAD）的組員對齊以標準 **`URDF + STL 網格`** 作為跨平台交換格式。
   * 針對本機 `6 GB VRAM` 硬體限制，評估 `NVIDIA Isaac Sim`（高擬真但單開即佔滿 5.5GB+ 顯存）、`CoppeliaSim EDU`（內建 ZeroMQ Remote API，已安裝部署於 `D:\CoppeliaSimEdu` 並建立自動測試場景腳本 `setup_coppelia_demo_scene.py`）與超輕量物理引擎 `MuJoCo`，制定**「先離線固定考題評測 Tracker，再閉迴路即時通訊控制」**的推進策略。

---

### 階段四：真實 3D 桌面機械手臂模擬與單一目標鎖定控制（2026/12/09）
1. **建立擬真 5 軸桌面伺服手臂 3D 實驗桌場景（`mujoco_arm_sim.py`）**：
   * 導入與未來實體舵機架構一致的開源桌面機械手臂 **`SO-ARM100` 真實 3D STL 網格模型**（含底座旋轉、肩膀、手肘、手腕俯仰、手腕翻轉與夾爪共 6 軸）。
   * 於夾爪手腕上方架設 `640x480` 虛擬 Webcam，並在木紋實驗桌上配置具真實物理滾動旋轉的四元數 3D 球體（YOLO `sports ball` 辨識信心達 `90%+`），同步渲染「手腕第一人稱畫面」與「第三人稱 3D 上帝視角」。
2. **實作單一目標鎖定與防干擾控制（`lesson_08_target_lock_servo.py`）**：
   * **多目標追蹤、單一目標控制**：實作 `TargetLockManager` 狀態機（`IDLE` / `LOCKED` / `SEARCHING`），支援**滑鼠左鍵點選鎖定特定 Track ID** 或自動鎖定中心目標；當鎖定目標短暫被遮擋或其他球從前方交錯滾過時，維持原鎖定 ID 待命而不亂跳目標。
   * 實作含 **Deadzone（死區防微抖）** 的 `PanTiltPDController`，成功讓虛擬機械手臂平滑跟隨移動目標。

---

### 階段五：零人工標註自動 GT 評測集與「馬達運動學補償」核心演算法突破（2026/12/09）
1. **免人工標註！像素級自動 Ground Truth 測試集（`lesson_09_generate_arm_benchmark.py`）**：
   * 於實驗桌中央設置遮擋障礙物與 3 顆交錯滾動球體，設計 360 幀（12 秒）三階段壓力測試：**Phase 1 平滑掃描 → Phase 2 障礙物後方 100% 完整遮擋（15~25 幀）→ Phase 3 手臂快速急甩（Whip-Pan）與 22Hz 高頻伺服抖動**。
   * 利用 MuJoCo **Segmentation Rendering** 自動算出每一幀 100% 像素級精準的 2D Bounding Box `gt.txt`（共 995 筆可見標註，搭配 360° 六面體 Cubemap 立體球面貼圖與 `fovy=62°` 廣角手腕鏡頭）與同步馬達角度 `joint_states.csv`，徹底解決人工標註瓶頸。
2. **核心演算法突破：純馬達角度正向運動學補償（`motor_motion_compensation.py`）**：
   * **完全不讀取模擬器上帝相機座標、亦不執行耗時影像光流**；僅讀取 4 顆運動 Servo 角度（`rotation`, `pitch`, `elbow`, `wrist_pitch`），以純 NumPy 推導 `SO-ARM100` 正向運動學（與真實 3D 相機位姿誤差 `< 0.001 mm`）。
   * 同時整合進 **ByteTrack**（極速 `2x3` 仿射補償 `MotorCompensatedByteTracker`）與 **Norfair**（固定桌面世界座標轉換 `MotorFKTransformation`）。
3. **六組 Tracker 正式量化評測結果（`lesson_10_evaluate_trackers.py`，固定同一份 `YOLO11s` 偵測輸入）**：

| Tracker 方案 | IDF1 (%) ↑ | MOTA (%) ↑ | MOTP 框貼合度 (%) ↑ | ID Switch ↓ | Frag ↓ | 總 ID 數 (真實=3) | 純 Tracker CPU 耗時 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. ByteTrack (無補償, `buf=30`) | 45.8 | 84.9 | 86.7 | 23 | 23 | 22 | 0.41 ms |
| **2. ByteTrack + 馬達角度補償 (Motor FK)** | **56.4 (最高)** | **91.0** | **92.8 (最高)** | **5 (最低, -78%)** | 11 | **7 (最少)** | **0.55 ms (快光流 6.7 倍)** |
| 3. BoT-SORT + 光流 GMC (`buf=30`) | 51.4 | 90.6 | 92.1 | 6 | 9 | 8 | 3.69 ms |
| 4. BoT-SORT + 光流 GMC (`buf=90`) | 51.4 | 90.6 | 92.1 | 6 | 9 | 8 | 4.65 ms |
| 5. Norfair (無補償, `buf=30`) | 44.6 | 81.4 | 86.0 | 19 | 24 | 20 | 0.56 ms |
| **6. Norfair + 馬達角度補償 (Motor FK)** | 51.2 | **91.6 (最高)** | 92.0 | 6 | **7 (最低)** | 8 | **0.64 ms (快光流 5.8 倍)** |

   * **關鍵結論**：加入**馬達正向運動學補償**後，`ByteTrack` 的 **ID Switch 暴降 78%（`23 → 5`）**、**IDF1 躍升至全場最高 `56.4%`**、**MOTA 高達 `91.0%`**，且純 CPU 運算速度快了光流 `BoT-SORT` **6.7 倍**！此外於 `lesson_12_3d_clutter_ablation.py` 的「3D 上下彈跳球 + 髒亂雜物桌面 + 手臂前後伸縮」進階實驗中，綁死水平面的 `Norfair + Motor FK` MOTA 由 `91.6%` 雪崩至 `28.3%`，而相鄰幀 3D 球面補償的 **`ByteTrack + Motor FK` 依然穩定維持 `85.6%` MOTA（`IDF1 55.0%`、`MOTP 90.9%`，速度快光流 `9.1 倍`）**！
4. **硬體通訊時間延遲容忍度分析（Servo Lag Sensitivity Analysis）**：
   * 模擬實體平價 Servo 控制指令與畫面之間的回授延遲（`0 幀 = 0 ms`、`1 幀 = 33 ms`、`2 幀 = 66 ms`）：

| 馬達回授延遲 | ByteTrack + Motor FK (MOTA / MOTP / IDSW) | Norfair + Motor FK (MOTA / MOTP / IDSW) | 工程意涵 |
|---|---:|---:|---|
| **0 幀 (`0 ms`)** | **91.0%** / **92.8%** / **5** | **91.6%** / **92.0%** / **6** | 完美同步下的最佳表現 |
| **1 幀 (`33 ms`)** | **88.4%** / **91.6%** / **7** | **87.8%** / **87.7%** / **8** | **仍大幅優於無補償原版 (`84.9% / IDSW 23`)** |
| **2 幀 (`66 ms`)** | 84.6% / 90.6% / 25 | 75.2% / 86.9% / 27 | 高頻震動下相位落後過大，補償效益消失 |

   * **實機設計準則**：未來實體部署於 Raspberry Pi 時，馬達角度回授延遲應控制在 **`<= 33 ms`（1 幀以內）**，建議優先選用具備即時位置暫存器回讀的串列巴士舵機（如 STS3215 / Dynamixel）或對控制指令做 1 幀時間戳對齊。

---

### 階段六：3D 遠近伸縮視覺伺服、硬體抽象層 (HAL) 與邊緣部署準備（2026/12/09）
1. **升級 3 自由度空間追擊（`lesson_11_3d_visual_servoing.py`）**：
   * 除左右旋轉（Pan）與上下俯仰（Tilt）外，新增依據目標框面積大小計算的**深度距離保持控制（Reach）**，並對肩膀 `Pitch (+1.30r)`、手肘 `Elbow (-1.50r)` 與手腕 `Wrist_Pitch (+0.20r)` 進行運動學水平解耦：目標滾遠時手臂自動向前伸展約 `13 cm` 追近，滾近時自動折疊退開，並同時保持鏡頭俯角穩定。
2. **抽離統一硬體抽象層（`robot_arm_hal.py`）**：
   * 將底層硬體統一封裝為 `RobotArmHAL` 介面（`read_camera_frame`、`get_joint_state`、`set_joint_state`、`close`），支援一鍵切換：
     * `--backend mujoco`：3D 物理模擬器
     * `--backend coppelia`：CoppeliaSim EDU（待匯入組員 FreeCAD URDF）
     * `--backend serial`：實體 USB Webcam + UART/Serial 單行 JSON 舵機封包輸出（`{"J1":...,"J6":...}`）
3. **邊緣運算模型匯出與純 CPU 推論基準（`yolo26n.onnx`）**：
   * 已將 `yolo26n.pt`（2.41M 參數，5.5 GFLOPs）匯出為跨平台 `yolo26n.onnx`（9.4 MB）。
   * 在**完全不使用獨立顯卡**的純 CPU 環境（ONNX Runtime `CPUExecutionProvider`, `640x640`）實測推論耗時為 **`43.5 ms/幀`（約 `23.0 FPS`）**，加上僅 `0.24 ~ 0.55 ms` 的馬達運動學補償 Tracker，確認整體架構具備極佳的嵌入式部署可行性。

---

### 階段七：實機防呆與 FreeCAD 無縫對接工程套件（2026/12/09）
為消除等待機構組 FreeCAD 模型與實體馬達組裝期間的整合風險，預先完成三項通用化模組並整合入 `lesson_11_3d_visual_servoing.py`：

1. **通用 URDF 正向運動學自動解析器（`urdf_kinematics.py` + `configs/so_arm100_sample.urdf`）**：
   * 以純 Python XML + NumPy（零 ROS 依賴，可直接於 Raspberry Pi 執行）自動解析任意 FreeCAD 匯出之 `.urdf` 樹狀連桿、RPY 姿態與任意 3D 旋轉軸（Rodrigues 公式）。
   * 經 25 組隨機多軸姿態交叉驗證，自動解析結果與手推解析運動學之最大位置誤差僅 **`0.000002 m`（2 微米）**；未來組員交付 `.urdf` 時，僅需加上 `--urdf partner_arm.urdf` 即可零修改套用馬達運動學補償。
2. **四態主動尋標與輕量外觀指紋重識別（`target_recovery_reid.py`）**：
   * 將單純鎖定升級為 **`IDLE` / `LOCKED` / `COASTING`（出鏡慣性順勢追頭） / `PATROL`（失聯自動正弦巡邏掃描）** 四態狀態機。
   * 擷取目標框中心 60% 核心區域之 40 維正規化 HSV 色彩直方圖指紋（CPU 耗時 `< 0.08 ms`）：實測當目標長時間出鏡（Track ID 由 `1` 變更為新編號 `9`）且同時存在異色干擾球（`ID 8`）時，系統能成功排除干擾並以高餘弦相似度自動接回原目標。
3. **5 秒馬達極性與鏡頭視角自動校準精靈（`auto_calibrate_servos.py` + `configs/servo_calibration.json`）**：
   * 啟動時自動對水平（Pan）與俯仰（Tilt）馬達施加 `4.5°` 微幅安全試探轉動，藉由背景稀疏光流中位數位移自動判定馬達控制正負號（`pan_sign`, `tilt_sign`）、檢查鏡頭是否裝反 90°，並無標定板估算等效垂直視角（`fovy`），徹底杜絕實機馬達接反造成正回授暴衝撞機。

---

## 三、 研發過程關鍵問題排查與工程解法紀錄（Troubleshooting Log）

| 編號 | 遇到的實際問題 | 根因分析 | 最終工程解法與量化成效 |
|---|---|---|---|
| **1** | **初期評測 MOTA 偏低（僅 `35% ~ 48%`）** | `FP=0`，扣分 95% 來自前端漏檢：(1) MuJoCo `2d` 球貼圖滾動時赤道拉伸變形；(2) `fovy=52°` 近距切邊且紅白球誤判為 `stop sign`；(3) `yolo26n` 零樣本對合成球召回率僅 `55%`。 | 改用 **360° 六面體 `cube` 正二十面體足球貼圖** + **`fovy=62°` 標準視距** + **`yolo11s.pt`（召回率 `94.5%`、`64 FPS`）** → **MOTA 躍升至 `91.0%`、IDF1 `56.4%`、IDSW 暴降 78% (`23 → 5`)**。 |
| **2** | **原版 `BYTETracker` 套用馬達補償後框體長寬比爆掉** | `BYTETracker` 內部 Kalman 狀態為 `XYAH`（含長寬比 `a`），直接乘 `multi_gmc` 的 `2x3` 矩陣會把長寬比當像素寬度縮放。 | `MotorCompensatedByteTracker` 改繼承 `XYWH` 狀態之 `BOTSORT` 並關閉光流/Re-ID，於 `_pre_first_associate` 注入 `0.03 ms` 馬達運動學矩陣。 |
| **3** | **`Norfair + Motor FK` 在 3D 彈跳球 + 髒亂桌面雪崩崩盤** | 全域綁死 `z=0.046m` 水平桌面投影，球離地彈跳（`Z=4.6~30cm`）加上手臂伸縮 `13cm` 視差會造成嚴重平面投影失真（MOTA 從 `91.6%` 崩至 `28.3%`，`FP=319`）。 | `ByteTrack + Motor FK` 改採 **相鄰幀（`0.033s`）3D 等效工作球面（`0.65m`）微移補償**，零平面假設、不累積跨幀高度誤差，3D 雜亂場景穩守 **`85.6%` MOTA（快光流 9.1 倍）**。 |
| **4** | **多球交錯時馬達抽搐、切換目標瞬間猛甩暴衝** | 未鎖定單一 ID 時目標來回跳動；切換新目標時 PD 控制器把位置跳變誤算成極大速度（Derivative Kick）；微幅像素跳動引起準星附近微震。 | `SmartTargetLockManager` 鎖定唯一 `locked_id` + 準星 `4%` Deadzone 死區 + 切換/失聯時呼叫 `servo_ctrl.reset()` 清零微分記憶並限制單步最大轉角。 |
| **5** | **手臂向前伸展（Reach）時鏡頭低頭把球弄丟** | 串聯手臂單動肩膀或手肘會改變手腕相機世界俯仰角。 | 設計肩膀 `+1.30r`、手肘 `-1.50r`、手腕 `+0.20r` 三軸俯仰解耦（角度和 `= 0`），伸縮 `13cm` 期間鏡頭保持水平。 |
| **6** | **`C:` 槽空間不足與 `6GB VRAM` 無法同時開 Isaac Sim + YOLO** | Isaac Sim 單開即佔 `5.5GB+` 顯存；OpenGL 畫面上下顛倒且非同步掉幀。 | Conda 部署於 `D:\Miniconda3`；採用 `<300MB` 顯存之 `MuJoCo` 步進同步渲染 + `URDF` 自動解析器 + `RobotArmHAL` 無縫銜接組員 FreeCAD 與實機。 |
| **7** | **OpenCV 產出之 `.mp4` 在 VS Code 黑畫面無法播放** | OpenCV 預設 `mp4v` 編碼不被 VS Code 內建 Chromium 播放器支援。 | 評測與錄影腳本結尾自動呼叫 `ffmpeg` 轉碼為 `H.264 (libx264 + yuv420p + faststart)`。 |

---

## 四、 下一階段待辦事項（Next Steps）

1. **匯入組員 FreeCAD 模型**：取得組員匯出的機械手臂 `URDF + STL` 檔案後，直接以 `python lesson_11_3d_visual_servoing.py --urdf partner_arm.urdf` 一鍵載入測試。
2. **實體 Webcam + 舵機控制板自動校準聯調**：實體手臂組裝完成後，先執行一次 `python auto_calibrate_servos.py --backend serial --serial-port COMx` 自動產生轉向與焦距校準檔，再啟動閉迴路追蹤並確認串口回授延遲 `<= 33 ms`。
3. **Raspberry Pi 實機部署**：將 `yolo26n.onnx`、`RobotArmHAL` 與全套無 ROS 依賴 Python 模組部署至 Raspberry Pi 進行最終實機展示。
