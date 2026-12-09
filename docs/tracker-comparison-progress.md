# 移動攝影機多目標追蹤比較進度

> 2026-11-11 狀態更新：本文件保留舊四組實驗紀錄。Lesson 6 退出目前必做主線，舊影片的完整 Ground Truth 標註暫緩。機械手臂與同步影像／運動資料就緒後，再進行三個候選方案比較；理由、啟動條件與比較規則以 [Tracker 選型與評估安排](tracker-selection-plan.md) 為準。以下舊影片標註流程只供日後需要重評時參考。

## 一、原因：原本遇到的問題

本專案預計將攝影機安裝在機械手臂上，攝影機會跟著機械手臂移動，因此追蹤器除了要處理物體本身的移動，也要處理攝影機移動造成的整體畫面位移。

目前先使用 YOLO26n 偵測影片中的物體，再使用 ByteTrack 分配並延續 Track ID。測試時發現，當攝影機晃動、人物短暫離開畫面或受到遮擋後，即使是同一個人物，重新出現時也可能被分配新的 ID。例如原本是 ID 3 的人物，畫面晃動或離場後可能變成數字很大的新 ID。

原本使用的 ByteTrack 主要依靠 Kalman Filter 預測位置，再利用 bounding box 的空間關係與 IoU 進行 association。當攝影機移動造成所有物體在畫面中的位置一起改變時，舊 track 的預測位置可能與新的 detection 相差太遠，因此無法成功配對。

`track_buffer` 只能暫時保留失去 detection 的 track。以約 30 FPS 的影片為例，`track_buffer: 30` 大約只保留一秒，而且它保存的是位置與運動狀態，不是人物的外觀特徵。因此，單純增加 buffer 不一定能解決攝影機晃動或人物長時間離開畫面的問題。

舊實驗針對此問題探索以下三種方法：

- Camera Motion Compensation（GMC）：補償攝影機移動造成的整體畫面位移。
- Re-Identification（Re-ID）：利用人物的 appearance embedding 比較外觀特徵。
- 增加 `track_buffer`：讓暫時失去的 track 保留更久。

## 二、四種測試

舊實驗採用相同的輸入影片、YOLO 模型、confidence threshold 與輸入尺寸，並且只追蹤 `person` 類別。A → B 同時更換 tracker 與加入 GMC，包含 Kalman 狀態表示等差異，不能把效果全部歸因於 GMC。B → C、C → D 分別探索 Re-ID 與 buffer 設定。

共同測試條件：

| 項目 | 設定 |
|---|---|
| 輸入影片 | 同一段 1503 frames 的 MP4 影片 |
| Detector | YOLO26n |
| 追蹤類別 | `person` |
| Detection confidence | `0.10` |
| Model image size | `640` |

### 測試 A：ByteTrack 基準組

```text
Tracker：ByteTrack
GMC：無
Re-ID：無
track_buffer：30
```

用途：作為原始方法的基準，觀察只使用 Kalman Filter、IoU 與 confidence association 時的追蹤結果。

### 測試 B：BoT-SORT 加入 GMC

```text
Tracker：BoT-SORT
GMC：sparse optical flow
Re-ID：無
track_buffer：30
```

用途：觀察 BoT-SORT + GMC 整套方案的表現。若要隔離 GMC 的效果，需另以相同 BoT-SORT 設定比較 GMC 開／關，不能直接用 A → B 推論。

### 測試 C：BoT-SORT 加入 GMC 與 Re-ID

```text
Tracker：BoT-SORT
GMC：sparse optical flow
Re-ID：啟用
Re-ID model：auto
track_buffer：30
```

用途：在 GMC 的基礎上加入 appearance embedding，觀察人物位置變化較大時，外觀特徵是否能協助保留原本的 ID。

### 測試 D：GMC、Re-ID 與較長 Buffer

```text
Tracker：BoT-SORT
GMC：sparse optical flow
Re-ID：啟用
Re-ID model：auto
track_buffer：90
```

用途：將 buffer 從 30 frames 增加到 90 frames，觀察人物短暫離開畫面或受到較長時間遮擋時，舊 track 是否更容易被重新使用。

## 三、舊影片 Ground Truth 流程（目前暫緩）

Ground truth 是人工確認過的正確答案，必須記錄每一幀中真實人物的位置與固定身分。不能直接將 YOLO、ByteTrack 或 BoT-SORT 的輸出當成 ground truth，否則評估結果只會偏向產生該輸出的模型，無法客觀計算追蹤錯誤。

若未來有必要重新評估這段舊影片，可使用 CVAT 建立 person tracking ground truth；目前不執行。參考流程如下：

1. 在 CVAT 建立一個 video annotation task。
2. 上傳原始影片 `inputs/input.mp4`。
3. 建立唯一的 label：`person`。
4. 使用 Track 模式框選人物，而不是每一幀各自建立獨立 rectangle。
5. 在人物移動過程中建立 keyframes，利用 interpolation 自動產生中間 frames 的 bounding boxes。
6. 逐段檢查自動插值，修正快速移動、攝影機晃動、遮擋與畫面邊界附近的框。
7. 人物受到遮擋但仍在畫面中時，標記為 occluded，並維持原本的 ground-truth ID。
8. 人物完全離開畫面時，將該 track 標記為 outside；同一人物重新出現且人工可以確認身分時，繼續原本的 track，而不是建立新的 ground-truth ID。
9. 檢查全部 1503 frames，確保沒有漏標人物、重複 ID 或將不同人物使用同一 ID。
10. 匯出 MOT 1.1／MOTChallenge 格式。

Ground truth 每一列的主要內容為：

```text
frame,gt_id,x,y,width,height,confidence,class,visibility
```

其中：

- `frame`：影格編號；匯出後需確認是否與 prediction 一樣從 1 開始。
- `gt_id`：人工指定的人物固定身分。
- `x, y, width, height`：人物 bounding box。
- `confidence`：ground truth 通常設為 1。
- `class`：MOT 格式中的類別編號；本次只評估 person。
- `visibility`：人物在該幀中的可見程度。

匯出後將 ground-truth 檔案放在：

```text
evaluation/ground_truth/gt.txt
```

為了減少人工工作，可以先將其中一組 tracker prediction 匯入 CVAT 作為預標註，再人工逐幀修正 box 與 ID。不過預標註只能作為起點，仍必須人工檢查所有人物與 ID；不能未經修正就作為 ground truth。

完成標註後需要進行以下品質檢查：

- 影片與 ground truth 都是 1503 frames，frame 編號完全對齊。
- 同一人物跨 frame、遮擋及離場再出現時使用相同 GT ID。
- 不同人物沒有共用 GT ID。
- 所有 person 都有標註，非 person 物體不加入本次評估。
- bounding box 沒有超出影像的 1440×1920 範圍。
- 遮擋、離場與重新出現的邊界 frames 已人工檢查。

Ground truth 通過檢查後，將四組 MOTChallenge prediction 與 `gt.txt` 交給 TrackEval，即可正式計算 MOTA、IDF1、IDSW、Frag、HOTA、DetA 與 AssA。

## 四、歷史結果：只有診斷資料，正式評估暫緩

四種 tracker 設定的程式、追蹤影片、事件紀錄與 MOTChallenge prediction files 已經產生。目前記錄的 unique IDs、`missing_from_output`、`returned_to_output` 與 processing FPS 可以作為除錯及初步觀察資料，但不能直接當成正式的 MOTA、IDF1 或 ID switch 結果。

若要正式計算這段舊影片的 tracking metrics，仍需要對原始影片建立逐幀 ground truth，內容包含：

- 每一幀中所有真實人物的 bounding box。
- 每一位人物固定且一致的 ground-truth ID。
- 人物被遮擋、離開畫面及重新出現的正確身分。

若日後完成該影片的 ground truth，可使用 TrackEval 比較四組 prediction，指標包括：

| 指標 | 用途 |
|---|---|
| MOTA | 綜合評估 False Positive、False Negative 與 ID switch |
| IDF1 | 評估同一人物的 ID 是否能跨 frame 保持一致 |
| IDSW | 統計同一真實人物被更換 Track ID 的次數 |
| Frag | 統計真實軌跡被中斷成多段的次數 |
| HOTA | 平衡 detection、association 與 localization 表現 |
| FPS | 比較各方法的處理速度與運算成本 |

目前進度為：舊四組設定已完成執行與 prediction 輸出，保留為診斷資料。現在不繼續標註此影片；下一次正式選型評估以真實機械手臂的代表性片段為主，並非必須先補完這四組結果。
