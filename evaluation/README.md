# Person tracking evaluation

正式的 MOTA、IDF1、ID switch 與 HOTA 都需要 ground truth。Tracker 自己的輸出不能當 ground truth，否則只能證明它和自己一致。

目前暫緩舊影片的完整標註，等機械手臂與同步影像／運動資料就緒後，先對少量代表性片段建立 Ground Truth。選片與三方案比較條件以 [Tracker 選型與評估安排](../docs/tracker-selection-plan.md) 為準；Ground Truth 不是目前硬體整合的前置作業。

## 舊實驗的評估範圍（保留參考）

- 影片：`inputs/input.mp4`
- 類別：只評估 COCO class `person`（class ID 0）
- frame 編號：從 1 開始
- 每個真實人物在整段影片中使用固定 ground-truth ID
- 人物離開畫面後再回來，若人工可以確認是同一人，沿用原 ground-truth ID

## 建立 ground truth（未來啟動評估時使用）

以下以舊影片示範。新手臂資料需按片段分開保存影片、同步關節紀錄、GT 與 predictions，例如 `evaluation/sequences/<sequence_id>/`；這是建議佈局，目前尚未建立。不要把新片段標註覆蓋到舊影片的 GT 路徑。

1. 在 CVAT 建立 video task，加入 `person` label。
2. 上傳選定的評估片段；舊實驗的示例為 `inputs/input.mp4`。
3. 使用 Track 工具框選人物，利用 interpolation 減少逐幀操作。
4. 人物被遮擋時標示 occluded；完全離開畫面時結束可見區段。
5. 人物重新出現後，人工確認身分並沿用同一 ground-truth ID。
6. 檢查該片段內所有 frames 與評估目標，修正自動插值與遮擋邊界；只有重評舊影片時才是 1503 frames。
7. 匯出 MOT 1.1/MOTChallenge 格式，將 `gt.txt` 放入對應 sequence 的 GT 目錄；`evaluation/ground_truth/gt.txt` 保留給舊影片。

每個片段都要核對 frame 編號從 1 開始、GT 與 predictions 對齊、影像尺寸正確，以及補償方案的輸出已轉回原始影像座標。不可直接將固定參考座標或世界座標與像素框 GT 比較。

Detector 或 tracker 可以協助預標註，但必須人工修正；不能直接把其中一種 tracker 的輸出當成答案。

## Prediction files

現有 `lessons/lesson_06_compare_trackers.py` 只支援舊影片與四組設定，每個 variant 會在 `outputs/comparison/` 產生 MOTChallenge prediction；尚未支援新手臂資料集、外部補償或 Norfair：

```text
frame,track_id,x,y,width,height,confidence,-1,-1,-1
```

這些 prediction 可在 ground truth 完成後交給 TrackEval，計算：

- CLEAR：MOTA、MOTP、MT、ML、Frag、IDSW
- Identity：IDF1、IDP、IDR
- HOTA：HOTA、DetA、AssA、LocA

在 ground truth 尚未完成前，`summary.csv` 中的 unique IDs、missing/return events 只能當診斷 proxy，不能稱為正式 tracking metrics。
