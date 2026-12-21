# 待辦功能規劃 (TODO Roadmap)

本文件記錄在完成「模擬器自動產出 Ground Truth 並正式評測 ByteTrack / BoT-SORT / Norfair」之後，下一階段預計實作的兩項核心工程任務。

---

## ✅ TODO 1（已完成）：利用機械手臂「馬達角度（Encoder / Servo 命令）」輔助 Tracker 補償鏡頭晃動

* **實作模組**：[motor_motion_compensation.py](motor_motion_compensation.py) 與 [lesson_10_evaluate_trackers.py](lesson_10_evaluate_trackers.py)
* **實作成果摘要**：
  * 僅讀取 4 顆 Servo 關節角度（`rotation`, `pitch`, `elbow`, `wrist_pitch`），以純 NumPy 正向運動學（與真實 3D 相機位姿誤差 `< 0.001 mm`）同時實作了 **Norfair 世界桌面座標轉換 (`MotorFKTransformation`)** 與 **ByteTrack 零光流 2x3 仿射補償 (`MotorCompensatedByteTracker`)**，並預留 `angle_lag_frames` 延遲對齊參數。
  * **量化驗證結論**（詳見 [comparison_report.md](outputs/arm_benchmark/comparison_report.md)）：
    * **`ByteTrack + 馬達角度補償`**：MOTA 由 `35.0%` 提升至 **`42.0%`**，MOTP 由 `87.7%` 提升至 **`96.3%`**，ID Switch 降至全場最低 **`10` 次**（全面超越 `BoT-SORT + 光流 GMC` 的 `38.5%` MOTA 與 `13` 次 IDSW），且純 CPU 耗時僅 **`0.55 ms/幀`**（比光流 GMC 的 `3.27 ms/幀` **快 5.9 倍**）！
    * **`Norfair + 馬達角度補償`**：MOTA 由 `40.4%` 大幅提升至全場最高 **`48.0%`**，IDF1 達全場最高 **`20.7%`**，MOTP 由 `82.3%` 提升至 **`90.5%`**，且純 CPU 耗時僅 **`0.24 ms/幀`**（比光流 GMC **快 13.6 倍**，極度適合未來部署於 Raspberry Pi）！

### 1. 問題背景
* **ByteTrack** 速度快、適合 Raspberry Pi，但假設攝影機固定；當機械手臂快速轉頭（Pan / Tilt）時，畫面中所有物體會產生劇烈反向像素位移，導致 Kalman Filter 預測框與實際位置脫節（產生 ID Switch 或短暫掉框）。
* **BoT-SORT (GMC)** 透過畫面特徵點光流（`sparseOptFlow`）估計鏡頭移動，準確度高但會額外消耗 CPU 算力。
* **核心優勢**：我們的攝影機固定在機械手臂末端（Eye-in-Hand），**每一幀馬達轉了幾度（`delta_pan`, `delta_tilt` 或正向運動學算出的相機旋轉矩陣 $\Delta R$）是已知資訊**，不需靠影像光流猜測！

### 2. 預計實作步驟
1. **讀取同步關節資料**：
   * 從 `outputs/arm_benchmark/joint_states.csv`（離線評測）或即時控制器讀取相鄰兩幀的相機姿態變化 $(\Delta \theta_{\text{pan}}, \Delta \theta_{\text{tilt}})$。
2. **建立像素位移補償模型（Homography / 針孔相機旋轉投影）**：
   * 根據相機視角（`fovy = 52°`、解析度 `640x480`）計算內參矩陣 $K$。
   * 由相鄰兩幀相機旋轉矩陣 $R_{t-1}, R_t$ 計算單應性轉換 $H = K R_t^\top R_{t-1} K^{-1}$，在進入 Tracker 配對前先把舊 Track 的預測中心點映射到新鏡頭座標系（或直接實作 `Norfair` 的 `CoordinatesTransformation`）。
3. **效能與準確度驗證**：
   * 在同一份 `arm_benchmark_raw.mp4` + `gt.txt` 上，比較「`Norfair / ByteTrack + 馬達角度補償`」與「`BoT-SORT + GMC`」的 **IDF1、ID Switch 與 Raspberry Pi 預估 FPS**。

---

## ✅ TODO 2（已完成）：升級 3D 遠近跟隨（前後伸縮控制）+ 抽離實體馬達硬體抽象層 (HAL)

* **實作模組**：[robot_arm_hal.py](robot_arm_hal.py) 與 [lesson_11_3d_visual_servoing.py](lesson_11_3d_visual_servoing.py)
* **實作成果摘要**：
  * 建立統一硬體抽象層 `RobotArmHAL`（`read_camera_frame`、`get_joint_state`、`set_joint_state`、`close`），內建 `MuJoCoArmHAL`、`CoppeliaArmHAL` 與支援未來 Raspberry Pi 連接實體舵機控制板的 `SerialRealArmHAL`（輸出單行 6 軸 JSON 指令 `{"J1":...,"J6":...}`）。
  * 實作 `PanTiltReach3DController` 並進行肩膀 `Pitch`、手肘 `Elbow` 與手腕 `Wrist_Pitch` 運動學解耦，使手臂能依據目標框像素尺度自動向前伸展或向後縮回保持距離，同時整合 `MotorCompensatedByteTracker` 達成高速防甩頭追蹤。

---

## ✅ 額外完成（Pre-FreeCAD 實機防呆與無縫對接套件）

1. **通用 URDF 正向運動學自動解析器**：[urdf_kinematics.py](urdf_kinematics.py) + 範本 [configs/so_arm100_sample.urdf](configs/so_arm100_sample.urdf)（支援 `lesson_11 --urdf partner.urdf` 免改公式直接套用）。
2. **出鏡慣性追回 + 自動巡邏掃描 + HSV 外觀指紋重鎖定**：[target_recovery_reid.py](target_recovery_reid.py)（4 態狀態機 `IDLE / LOCKED / COASTING / PATROL`）。
3. **5 秒馬達方向正負號 & 鏡頭視角自動校準精靈**：[auto_calibrate_servos.py](auto_calibrate_servos.py) + [configs/servo_calibration.json](configs/servo_calibration.json)。
4. **樹莓派跨平台輕量模型匯出**：[yolo26n.onnx](yolo26n.onnx)（純 CPU 640x640 推論 `43.5 ms / 23.0 FPS`）。

### 1. 問題背景
* 目前 `lesson_08_target_lock_servo.py` 主要控制水平旋轉（Pan）與垂直俯仰（Tilt）兩自由度，讓目標維持在畫面十字準星中央。
* 真實 5 軸桌面機械手臂（如 `SO-ARM100` 或 Partner 以 FreeCAD 設計的機構）具備肩膀（`Pitch`）與手肘（`Elbow`）連桿，可進一步根據目標遠近做**前後空間追擊與距離保持**，且最終需透過 Serial / UART 控制實體 Servo 控制板。

### 2. 預計實作步驟
1. **加入第 3 自由度：目標尺度（Bounding Box 面積／寬度）距離保持控制**：
   * 設定鎖定目標的期望畫面佔比（例如目標框寬度佔畫面寬度的 `18%`，即參考距離 $w_{\text{ref}}$）。
   * 計算遠近誤差 $e_z = \frac{w_{\text{ref}} - w_{\text{current}}}{w_{\text{ref}}}$：
     * 當目標滾遠變小（$e_z > 0$）：協同驅動 `Pitch` 與 `Elbow` 讓手臂**向前伸展追近**，同時微調 `Wrist_Pitch` 維持鏡頭水平視角。
     * 當目標滾近變大（$e_z < 0$）：協同驅動連桿**向後收縮退開**，維持最佳觀測與夾取距離。
2. **抽離硬體抽象層 (`RobotArmHAL`)**：
   * 定義統一控制介面 `send_joint_targets(joint_angles_deg: list[float])` 與 `read_joint_states() -> list[float]`，支援三種後端無縫切換：
     * `MuJoCoBackend`（本機 3D 模擬測試）
     * `CoppeliaBackend`（與 Partner 的 URDF / 場景聯調）
     * `SerialServoBackend`（未來在 Raspberry Pi 上透過 `pyserial` 送出 JSON / Binary 指令給 Arduino / ESP32 / 巴士舵機控制板）
