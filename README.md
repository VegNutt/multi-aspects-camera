# 移動攝影機 YOLO 多目標追蹤專案

## 專案目標

本專案的最終目標，是在機械手臂上安裝攝影機，讓系統能從移動畫面中偵測並持續追蹤物體，再把目標的位置與 Track ID 提供給機械手臂控制程式。

第一版先使用 Raspberry Pi 執行影像辨識、目標追蹤與控制邏輯；流程驗證完成後，再將 Raspberry Pi 替換成最終的控制／運算板。目前手上還沒有 Raspberry Pi，因此先研究並驗證軟體流程：

```text
攝影機／影片
    ↓
OpenCV 逐幀讀取
    ↓
YOLO 偵測物體，輸出 box、class、confidence
    ↓
Tracker 分配並延續 Track ID
    ↓
選定追蹤目標，將位置與 ID 提供給機械手臂控制程式
```

目前先在 WSL 使用 MP4 完成 YOLO 與多目標追蹤，之後移到 Windows 測試 Webcam，最後才部署到 Raspberry Pi 與機械手臂。

開始寫程式前，先閱讀 [CONCEPTS.md](CONCEPTS.md) 建立 OpenCV、YOLO、模型訓練與 ByteTrack 的整體框架。

## 目前進度

| 階段 | 狀態 | 內容 |
|---|---|---|
| WSL 讀取 MP4 | 已完成 | OpenCV 能逐幀讀取並輸出完整影片 |
| YOLO Detection | 已完成 | 能取得 `box`、`class` 與 `confidence` |
| YOLO + ByteTrack | 已完成第一版 | 能輸出帶有 Track ID 的追蹤影片 |
| Tracker 比較 | 正式評估延後 | lesson 6 保留為歷史實驗；等機械手臂與同步運動資料就緒後比較三個候選方案 |
| Windows Webcam | 尚未開始 | 保留相同核心流程，只更換影像來源 |
| Raspberry Pi／機械手臂 | 尚未開始 | 等軟體流程與追蹤方法確認後再部署 |

詳細的四組測試、Ground Truth 製作方式與待評估指標，記錄於 [移動攝影機多目標追蹤比較進度](docs/tracker-comparison-progress.md)。

目前以 [機械手臂完成前後的 Tracker 選型與評估安排](docs/tracker-selection-plan.md) 為準：預計四、五顆 servo 可能同時造成旋轉、平移、遠近與尺度變化，先完成硬體與影像流程，再用真實手臂資料比較 BoT-SORT + GMC、ByteTrack + 外部補償及 Norfair。現在不要求標註舊影片全部 1503 幀，最終 tracker 尚未定案。

### 最新完成里程碑（3D 機械手臂視覺伺服、馬達運動學補償與 FreeCAD/HAL 整合）

- **模擬平台與雙人機構整合規劃**：[docs/isaac-sim-integration-plan.md](docs/isaac-sim-integration-plan.md)（含 FreeCAD `URDF + STL` 交接區 [`cad_source/`](cad_source/) 與 [`robot_description/`](robot_description/)）
- **六組 Tracker 正式量化評測報告（馬達正向運動學補償 vs 光流 GMC）**：[evaluation/arm_benchmark_report.md](evaluation/arm_benchmark_report.md)
- **完整時間軸進度報告**：[docs/progress-report.md](docs/progress-report.md)
- **專題簡報大綱與口試 Q&A 題庫（含顏色直方圖 vs 深度 Re-ID 解析）**：[docs/presentation.md](docs/presentation.md)
- **核心執行入口**：
  - 單一目標鎖定 + 2D 視覺伺服：`python lessons/lesson_08_target_lock_servo.py --source mujoco`
  - 自動產生 3D 遮擋／晃動測試集與像素級 GT：`python lessons/lesson_09_generate_arm_benchmark.py`
  - 六組 Tracker 正式 MOTA/IDF1/CPU 耗時評測：`python lessons/lesson_10_evaluate_trackers.py`
  - 5 秒馬達方向與鏡頭焦距自動校準：`python arm_control/auto_calibrate_servos.py --backend mujoco`
  - **全功能 3D 遠近伸縮視覺伺服（含 Motor-FK 補償 + 慣性/巡邏/外觀重識別 + RobotArmHAL + 外部 URDF 支援）**：
    ```bash
    python lessons/lesson_11_3d_visual_servoing.py --backend mujoco
    # 載入機構組 FreeCAD 匯出的 URDF：
    python lessons/lesson_11_3d_visual_servoing.py --backend mujoco --urdf robot_description/so_arm100_sample.urdf
    ```

## 目前遇到的問題

### 1. 攝影機移動會破壞位置預測

ByteTrack 使用 Kalman Filter 預測目標下一幀的位置，再根據 detection 與 track 的空間關係進行 association。當攝影機晃動時，畫面內所有物體可能同時位移，舊 track 的預測位置便可能與新 detection 相差太遠，造成配對失敗。

實際影片中已觀察到：同一人物原本使用一個 ID，經過攝影機晃動、遮擋或離開畫面後，重新出現時可能被建立成新的 ID。

### 2. `track_buffer` 只能處理短期消失

`track_buffer` 會暫時保留沒有配對成功的 track，讓短暫遮擋的物體仍有機會接回原本 ID。但它保留的主要是位置與運動狀態，不是能長期辨識身分的外觀資料。

因此，單純增加 `track_buffer` 不能保證人物長時間離開畫面後仍接回原 ID；保留過多 lost tracks 也可能增加運算量與錯誤配對機會。

### 3. Detection 不穩定會傳遞到 Tracking

Tracker 不會直接看懂原始影像中的人物，而是使用 YOLO 提供的 detection。如果 YOLO 因模糊、遮擋或角度變化而漏掉物體，或 bounding box 的位置與 confidence 波動，tracker 可用來配對的資訊也會跟著不穩定。

### 4. 目前還不能正式判定哪個 Tracker 最好

目前記錄的 unique IDs、`missing_from_output`、`returned_to_output` 與 FPS 適合用來除錯和初步比較，但它們不等於 ID switch、MOTA、IDF1 或 HOTA。

正式比較仍需要人工確認的 Ground Truth，但時機延後到手臂能提供代表性影片與同步運動資料後，再從少量短片開始。現有結果只供初步觀察，不阻擋硬體整合，也不能作為最終 tracker 優劣結論。

## Tracker 研究：ByteTrack、BoT-SORT 與 Norfair

這三者都能接收 YOLO 的 detection，但定位不同：ByteTrack 是強調簡單快速的固定追蹤方法；BoT-SORT 在追蹤流程中加入攝影機移動與外觀資訊；Norfair 則是讓開發者自行組合距離、座標轉換與 Re-ID 的追蹤框架。

| 方法 | 核心做法 | 移動攝影機 | Re-ID | 優點 | 對本專案的限制 |
|---|---|---|---|---|---|
| ByteTrack | Kalman Filter，加上高分框與低分框的兩階段 association | 沒有內建 GMC | 沒有 | 流程清楚、速度快，適合 Raspberry Pi 的第一個效能基準 | 攝影機晃動或物體長時間離場時容易建立新 ID |
| BoT-SORT | 在運動與 IoU association 外加入 GMC，並可選擇外觀特徵 | 支援 GMC | 可選 | 適合目前的移動攝影機影片，而且仍能直接使用 Ultralytics 介面 | 比 ByteTrack 慢；Re-ID 的效果取決於外觀模型、畫面與門檻設定 |
| Norfair | 由開發者定義 detection points、距離函式、座標轉換及 Re-ID | 可使用 camera motion estimation 或自訂座標轉換 | 可自行接入 | 最容易整合機械手臂編碼器、已知攝影機位姿或特殊目標表示方式 | 不是直接替換 YAML 就完成；需要自行設計、實作與調整配對規則 |

### ByteTrack：目前的基準方法

ByteTrack 的重點是不要立刻丟棄低 confidence detection。它先用高分框配對 track，再讓第一輪未配對成功的 track 與低分框進行第二次配對，以找回因遮擋而暫時低分的物體。

這個方法適合用來學習 detection、tracklet、Kalman Filter、association 與 track lifecycle，也是目前速度最快的基準。但它沒有外觀辨識，也不知道攝影機本身正在移動，因此不能單靠 ByteTrack 解決長時間離場或大幅畫面位移。

### BoT-SORT：目前優先研究的移動攝影機方案

BoT-SORT 可使用 Global Motion Compensation（GMC）估計相鄰影格之間的整體畫面移動，再修正 track 的位置，避免把攝影機移動全部誤認成物體移動。它也能選擇啟用 Re-ID，將人物外觀的 appearance embedding 加入配對。

目前已測試以下設定：

1. ByteTrack，`track_buffer: 30`。
2. BoT-SORT + GMC，Re-ID 關閉，`track_buffer: 30`。
3. BoT-SORT + GMC + Re-ID，`track_buffer: 30`。
4. BoT-SORT + GMC + Re-ID，`track_buffer: 90`。

初步紀錄中，BoT-SORT + GMC、Re-ID 關閉的設定產生較少 unique IDs 與 missing events；啟用目前的 `model: auto` Re-ID 並沒有改善這些代理數據。這不代表 Re-ID 本身無效，只表示目前的外觀特徵、門檻或影片條件尚未證明有效，仍要用 Ground Truth 與 MOTA、IDF1、IDSW、Frag、HOTA 正式評估。

### Norfair：未來整合機械手臂的客製方案

Norfair 比較像追蹤工具箱，而不是一套只能照固定流程使用的演算法。YOLO detection 可以被轉換成 Norfair 的 points，再由自訂 distance function 決定 detection 與 tracked object 是否相似。

對本專案而言，Norfair 的價值是未來可以把機械手臂的編碼器、攝影機位姿或已知轉動量轉成座標補償，而不一定只能從影像估計攝影機移動；也可以自行加入目標外觀 embedding，建立比短期 `track_buffer` 更長期的身分管理。

代價是開發者必須自行決定資料表示、距離函式、門檻、camera motion 與 Re-ID 的組合方式。目前固定鏡頭以 ByteTrack 為基準，需要移動攝影機展示時可先用 BoT-SORT + GMC、關閉 Re-ID；不要求先完成正式比較。Norfair 留待真實手臂場景評估，座標轉換介面不會自動解決深度、標定與時間同步。

## 開發階段

### 第一階段：WSL

- 使用 MP4 影片，不處理 Webcam。
- 先以 CPU 和小型預訓練 YOLO 模型完成流程。
- 逐步觀察 `box`、`class`、`confidence` 和 `track ID`。
- 對照 ByteTrack 程式碼理解兩階段 association、Kalman Filter 和 track state。

### 第二階段：Windows

- 使用同一份程式碼。
- 建立獨立的 Windows Python virtual environment；不共用 WSL `.venv`。
- 將輸入來源由 MP4 路徑改成 Webcam index `0`。
- YOLO 與 ByteTrack 核心流程保持不變。

### 第三階段：Raspberry Pi

- 移植已驗證的影像輸入、YOLO、tracker 與輸出介面。
- 評估模型大小、輸入解析度、FPS、延遲與記憶體用量。
- 將 tracker 輸出的目標位置轉成控制程式可以使用的資料。

### 第四階段：機械手臂與最終控制板

- 將攝影機固定在機械手臂上。
- 整合馬達控制、編碼器、攝影機標定與座標轉換。
- 錄製代表性影像及同步關節資料，再依選型安排建立小規模 Ground Truth、比較三個候選方案。
- 驗證攝影機移動時的目標追蹤與重新辨識。
- 流程穩定後，以最終控制／運算板替換 Raspberry Pi。

## 分階段實作

### Step 1：影片輸入

- 建立最小 Python 專案。
- 用 OpenCV 逐幀讀取 MP4。
- 顯示或輸出處理後影片。
- 確認影片結束與錯誤路徑能正確處理。

### Step 2：YOLO Detection

- 載入小型預訓練模型。
- 對每一幀執行 detection。
- 顯示每個 detection 的 `xyxy`、`class` 與 `confidence`。
- 選定一個預訓練類別作為第一個追蹤目標。

### Step 3：ByteTrack Tracking

- 啟用 ByteTrack 並保持連續影格狀態。
- 顯示每個 tracked box 的 `track ID`。
- 觀察物體短暫遮擋時 ID 是否延續。
- 記錄 ID switch 或重新建立 ID 的案例。

### Step 4：閱讀 ByteTrack 程式碼

依執行順序閱讀，而不是從第一行讀到最後一行：

1. YOLO detection 如何轉成 tracker 輸入。
2. `BYTETracker.update()` 如何分出高分框與低分框。
3. 第一輪與第二輪 association。
4. `STrack` 如何保存 ID 與狀態。
5. Kalman Filter 的 `predict` 與 `update`。
6. `tracked`、`lost`、`removed` 狀態轉換。

### Step 5：Windows Webcam

- 在 Windows 安裝相同 dependencies。
- 確認 OpenCV 能讀取 Webcam。
- 將輸入改成 `0`，其餘 tracking 程式不變。
- 比較影片與即時攝影機的 FPS。

## 第一版完成條件

- 程式能讀取一段 MP4 並輸出追蹤畫面。
- 畫面包含 box、class、confidence 與 track ID。
- 同一物體在連續影格中通常維持相同 ID。
- 能指出 detection 與 tracking 的程式邊界。
- 能解釋高分框、低分框、lost track 與 ID switch。
- 同一份核心程式可以在 Windows 將來源換成 Webcam。

## 目前不在本階段處理

- 自訂資料集與 YOLO 訓練。
- 特定目標鎖定。
- 雲台或機械手臂控制。
- Serial、GPIO 或控制板通訊。
- Raspberry Pi 效能最佳化與模型格式轉換。

以上項目不是從專案目標刪除，而是等 MP4 與 Windows Webcam 的軟體流程驗證後再開始。

## 參考文件

- [Ultralytics Track Mode](https://docs.ultralytics.com/modes/track/)
- [Ultralytics Predict Mode](https://docs.ultralytics.com/modes/predict/)
- [FoundationVision ByteTrack](https://github.com/FoundationVision/ByteTrack)
- [BoT-SORT](https://github.com/NirAharon/BoT-SORT)
- [Norfair](https://github.com/tryolabs/norfair)
- [TrackEval](https://github.com/JonathonLuiten/TrackEval)
