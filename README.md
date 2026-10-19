# YOLO + ByteTrack 目標追蹤練習

## 目標

先在 WSL 使用影片完成下列流程：

```text
MP4 影片 → YOLO 偵測 → ByteTrack 分配並延續 ID → 畫出追蹤結果
```

之後在 Windows 重新建立 Python 環境，只把影片來源換成 Webcam。現階段不包含機械手臂、馬達控制、Raspberry Pi 或自訂模型訓練。

開始寫程式前，先閱讀 [CONCEPTS.md](CONCEPTS.md) 建立 OpenCV、YOLO、模型訓練與 ByteTrack 的整體框架。

## 開發環境分工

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

## 暫不處理

- 自訂資料集與 YOLO 訓練。
- 特定目標鎖定。
- 雲台或機械手臂控制。
- Serial、GPIO 或控制板通訊。
- Raspberry Pi 效能最佳化與模型格式轉換。

## 參考文件

- [Ultralytics Track Mode](https://docs.ultralytics.com/modes/track/)
- [Ultralytics Predict Mode](https://docs.ultralytics.com/modes/predict/)
- [FoundationVision ByteTrack](https://github.com/FoundationVision/ByteTrack)
