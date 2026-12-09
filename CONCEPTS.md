# 從影片到 Track ID：OpenCV、YOLO、ByteTrack 流程式概念地圖

這份文件不按學科分類，而是跟著一個 frame 在程式中的移動順序學習。每走到一個階段，才引入該階段真正需要的概念。

第一輪只需要回答「這一段接收什麼、輸出什麼、解決什麼問題」。公式與訓練細節先建立位置感，不必背誦。

## 0. 我們最後要完成的流程

```text
MP4 影片（之後換成 Webcam）
    ↓
OpenCV 解碼出一張 frame
    ↓
YOLO 前處理 frame
    ↓
YOLO backbone → neck → detection head
    ↓
候選 boxes + class scores
    ↓
confidence threshold、NMS 等後處理
    ↓
detections：box + class + confidence
    ↓
ByteTrack：Kalman 預測 + 兩階段 association
    ↓
tracks：box + class + track ID
    ↓
OpenCV 畫框並輸出影片
```

三個工具的責任先記成一句話：

- OpenCV：把影片拆成 frames，最後再畫圖與輸出。
- YOLO：回答「目前這一幀有什麼物體、在哪裡」。
- ByteTrack：回答「目前的物體和前幾幀哪一個是同一個」。

### 0.1 Ultralytics 是什麼？

`Ultralytics` 是目前程式安裝的 Python 套件／開發框架，不是另一種 detection 或 tracking 演算法。它把模型載入、YOLO inference、結果物件、繪圖，以及 ByteTrack／BoT-SORT 整合成高階 API：

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
result = model.track(frame, tracker="bytetrack.yaml")[0]
```

責任可以分成：

```text
Ultralytics：提供 Python API 並串起整段流程
YOLO26：負責 detection
ByteTrack：負責 association 與 Track ID
OpenCV：負責讀取、顯示與寫入影像
```

所以 `model.track()` 看起來只有一行，但裡面同時呼叫了 Detector 與 Tracker。真正的 ByteTrack association 不會直接出現在 lesson 的高階呼叫旁邊。

---

## 1. 程式開始前：`yolo26n.pt` 從哪裡來？

真正處理影片前，程式會先載入：

```python
model = YOLO("yolo26n.pt")
```

### 1.1 Architecture 與 weights

Model 可以想成一個數學函式：

```text
影像像素 → model → boxes、classes、confidence
```

它包含兩種不同東西：

- Architecture：資料要經過哪些層、各層如何連接。
- Weights／parameters：各層內部從資料學到的數值。

Architecture 像機器的構造，weights 像機器調整完成後的所有旋鈕位置。只有構造、沒有學好的 weights，通常無法正確辨識物體。

### 1.2 Checkpoint

`yolo26n.pt` 是已訓練完成的 checkpoint，內含模型所需的 weights 與相關資訊。

本練習固定使用：

```text
模型家族：Ultralytics YOLO26
模型規模：Nano（n）
任務：Object Detection
權重檔：yolo26n.pt
輸出類別：COCO 80 classes
```

`n`、`s`、`m`、`l`、`x` 是由小到大的模型規模。模型越大通常越準，但也越慢、越耗記憶體。第一版用 `n`，因為現在的目標是理解流程，之後還要移植到 edge device。

### 1.3 Training 與 inference

這兩個階段要完全分開：

```text
Training：圖片 + 正確標註 → 調整 weights
Inference：新圖片 + 固定 weights → 產生預測
```

我們目前只做 inference。程式逐幀執行 YOLO 時，不會偷偷重新訓練模型。

### 1.4 梯度下降在流程中的位置

梯度下降發生在製作 `yolo26n.pt` 的 Training 階段，不發生在我們目前的影片 inference loop。

訓練的一次循環是：

```text
圖片進入模型
    ↓ forward pass
得到預測
    ↓ 與正確標註比較
計算 loss
    ↓ backpropagation
計算每個 weight 的 gradient
    ↓ optimizer
更新 weights
```

最基本的 gradient descent 更新式：

```text
new_weight = old_weight - learning_rate × gradient
```

- Loss：用數字表示預測有多錯。
- Gradient：某個 weight 改動時，loss 往哪個方向改變。
- Backpropagation：利用 chain rule 算出各層 gradients。
- Optimizer：依 gradients 實際更新 weights。
- Learning rate：每次更新跨多大一步。

YOLO 的 detection loss 不只一項，因為模型同時要學 box 位置與 class 等資訊。實際訓練使用的 optimizer 也比最原始 gradient descent 複雜，但核心仍是「用 gradient 找到能降低 loss 的更新方向」。

現在只需要知道：

> 梯度下降解釋 weights 如何被學出來；載入 `yolo26n.pt` 後，我們只使用學習結果。

---

## 2. MP4 進入 OpenCV：從影片取得一張 frame

第一個實作階段會做：

```python
capture = cv2.VideoCapture(video_path)
ret, frame = capture.read()
```

### 2.1 影片不是一張大圖片

影片是依時間排列的一系列 frames：

```text
Frame 1 → Frame 2 → Frame 3 → ...
```

FPS 是每秒 frames 數量。例如 30 FPS 表示平均每約 33.3 ms 出現一個新 frame。

### 2.2 Container 與 codec

- `.mp4` 是 container，負責封裝影像、音訊與時間資訊。
- H.264、H.265、MP4V 等是 codec，負責壓縮與解壓影像。

因此 `.mp4` 副檔名正確，不代表目前環境一定能解碼。影片打不開時，也可能是 codec 或 backend 問題，不一定是程式邏輯錯誤。

### 2.3 `VideoCapture.read()` 的輸出

`capture.read()` 一次回傳兩個值，Python 會依位置拆給兩個變數，這種語法稱為 tuple unpacking：

```python
ret, frame = capture.read()
```

```text
ret：布林值，表示是否成功取得下一張 frame
frame：目前影像的 NumPy array
```

`ret` 通常是 return／return value 的縮寫；OpenCV 文件也常把第一個回傳值寫成 `retval`。它只是一般變數名稱，不是 Python 關鍵字，也可以改名成 `ok` 或 `success`。

Python 版 OpenCV 把 `read()` 的結果包成二元素 tuple：

```python
(是否成功, 影像資料)
```

因此 `ret, frame = ...` 分別接住第一個和第二個元素。`ret` 通常是：

- `True`：成功取得 frame，此時才能使用 `frame`。
- `False`：影片結束、檔案解碼失敗，或 Webcam 讀取失敗；此時 `frame` 通常無效或為 `None`。

`ret=False` 只告訴你「這次沒有讀到有效 frame」，本身不會詳細區分是影片結束、攝影機中斷或解碼錯誤。

所以每次讀取後都要先判斷：

```python
ret, frame = capture.read()

if not ret:
    break

# 確定成功後，才能把 frame 送進 YOLO
```

### 2.4 Pixel、channel 與 shape

彩色 frame 由 pixels 組成。OpenCV frame 通常具有：

```text
shape = (height, width, channels)
```

例如：

```text
(720, 1280, 3)
```

代表高 720、寬 1280、三個色彩 channels。

OpenCV 預設常使用 BGR channel 順序；許多其他影像工具使用 RGB。順序錯誤時，紅色與藍色可能對調。

### 2.5 影像座標

OpenCV 影像的原點通常在左上角：

```text
(0, 0) ─────→ x
  │
  │
  ↓ y
```

這會直接影響 bounding box 與未來機械手臂所需的目標中心誤差。

### 2.6 這一步的輸入與輸出

```text
輸入：MP4 檔案
輸出：一張 BGR frame array
```

此時還沒有 AI、box 或 ID。

---

## 3. Frame 送進 YOLO 前：preprocessing

OpenCV frame 不能假設已經符合模型要求，因此會經過 preprocessing。使用 Ultralytics 高階 API 時，它會代為處理大部分工作。

### 3.1 Resize 與 resolution

模型通常以固定或受控大小進行 inference，例如 `640×640`。來源影片可能是 `1920×1080`，所以需要縮放。

解析度越高，小物件通常保留更多 pixels，但運算量也更大。

### 3.2 Aspect ratio 與 letterbox

若把 `1920×1080` 直接拉成正方形，物體形狀會變形。Letterbox 會先等比例縮放，再在空白處補邊。

模型輸出 box 後，框座標必須正確映射回原始 frame。Ultralytics API 會處理這類轉換，但我們仍要理解為什麼模型尺寸和原圖尺寸可能不同。

### 3.3 Array 轉 tensor

OpenCV frame 是 NumPy array，常見排列為：

```text
HWC = height, width, channels
```

深度學習模型通常使用 tensor，常見排列為：

```text
BCHW = batch, channels, height, width
```

Tensor 是可以在 CPU 或 GPU 上進行大量數值運算的多維陣列。

### 3.4 dtype 與 normalization

OpenCV 像素常是 `uint8`，範圍 `0..255`。模型通常會轉成浮點數，並將數值縮放到較合適的範圍，例如 `0..1`。

### 3.5 這一步的輸入與輸出

```text
輸入：OpenCV BGR frame
輸出：尺寸、排列與數值範圍符合 YOLO 的 tensor
```

---

## 4. Tensor 通過 YOLO：backbone、neck、head

YOLO 內部可先理解成三個連續階段：

```text
image tensor
    ↓
backbone：抽取多層次特徵
    ↓
neck：融合不同尺度特徵
    ↓
detection head：把特徵轉成 boxes 與 class scores
```

### 4.1 先理解 feature，不要把模型想成找圖片範本

模型不只是拿整張圖和記憶中的照片做比對。它會將 pixels 逐層轉成 feature maps。

較前面的層可能對邊緣、方向和簡單紋理有反應；較深的層會組合出更複雜的形狀與語意資訊。

### 4.2 Convolution

Convolution 使用小型 kernel 滑過輸入，對局部區域做加權運算並產生新的 feature map。

```text
pixels / feature map
    ↓ learned convolution kernels
new feature maps
```

Kernel 中的數字就是 training 學到的一部分 weights。

### 4.3 Backbone 是什麼？

Backbone 的工作是把原始 pixels 轉成多層次 feature maps。

```text
輸入：image tensor
輸出：不同解析度、不同語意深度的 features
```

它回答的不是「這是 person」；它先建立可供後續判斷的視覺特徵。

Backbone 越往後，feature map 通常越小，但每個位置能看到的原圖範圍越大。這讓模型逐漸從細節走向高階語意。

### 4.4 為什麼一個 backbone 輸出多個尺度？

同一張圖可能同時包含：

- 遠處的小人物；
- 近處的大人物；
- 大範圍背景。

高解析度 feature map 保留較多位置細節，有利於小物體；低解析度且較深的 feature map 擁有較強語意與較大 receptive field，有利於大物體及整體判斷。

### 4.5 Neck 是什麼？

Neck 接收 backbone 的多尺度 features，再把它們上下傳遞與融合。

```text
輸入：backbone 的多尺度 feature maps
輸出：兼具位置細節與高階語意的融合 features
```

如果只有深層特徵，小物體位置細節可能不足；如果只有淺層特徵，又缺少判斷物體類別的語意。Neck 的目的就是讓兩種資訊互相補足。

YOLO 常見 FPN、PAN 等多尺度融合概念。第一版不需背每個模組名稱，只要記住 neck 解決「不同大小物體所需資訊如何融合」。

### 4.6 Detection head 是什麼？

Head 把融合 features 轉成最終任務需要的預測。

對 object detection 而言：

```text
輸入：neck 融合後的 features
輸出：候選 box 位置 + 各 class scores
```

同一個 backbone 若接不同 head，可以執行 detection、segmentation 或 pose 等不同任務。因此 `head` 指任務輸出端，不是另一個獨立 AI。

### 4.7 一句話總結三者

```text
Backbone：看出特徵
Neck：融合大小尺度的特徵
Head：把特徵轉成任務答案
```

### 4.8 這一步的輸入與輸出

```text
輸入：preprocessed tensor
輸出：大量候選 boxes 與 class scores
```

注意這時可能仍包含重複、低可信或不應接受的候選預測。

---

## 5. 候選預測變成 detections：confidence threshold、IoU、NMS

YOLO head 的原始候選不能全部直接交給 ByteTrack，需要先做後處理。

### 5.1 每個 detection 包含什麼？

經過後處理後，每個 detection 至少包含：

```text
bounding box
class ID
confidence
```

例如：

```text
box=(100, 80, 260, 420), class=person, confidence=0.92
```

Confidence 是 YOLO 對這筆 detection 的信心，不是 ByteTrack 對 ID 的信心。不同 YOLO 版本內部如何形成 confidence 可能不同，不應把所有版本都硬套成同一條乘法公式。

### 5.2 Confidence threshold 是什麼？

Confidence threshold 是「最低接受分數」：

```text
confidence >= threshold → 讓這筆預測繼續往後走
confidence < threshold  → 忽略
```

假設 threshold 是 `0.50`：

```text
person 0.92 → 保留
person 0.63 → 保留
person 0.31 → 移除
```

它不是模型重新思考一次，而是程式在模型輸出後做篩選。

### 5.3 Threshold 的取捨

Threshold 太高：

- 背景誤檢較少；
- 但遮擋、小物體或模糊物體更容易漏掉。

Threshold 太低：

- 找回更多可能物體；
- 但背景假框也會增加。

這對應兩個重要概念：

- Precision：模型報出的 detections 中，多少是真的。
- Recall：所有真實物體中，多少被模型找到。

提高 threshold 通常偏向 precision；降低 threshold 通常偏向 recall，但不是每個資料集都會完全一致。

### 5.4 Detection threshold 與 ByteTrack thresholds 不同

整個 pipeline 可能出現多個門檻：

```text
YOLO confidence filter
ByteTrack track_high_thresh
ByteTrack track_low_thresh
ByteTrack new_track_thresh
ByteTrack match_thresh
```

它們名稱相似，但責任不同。尤其如果 YOLO 在進入 tracker 前就把低分框全部丟掉，ByteTrack 就沒有低分框可用於第二次 association。

實作時會逐一確認每個 threshold 發生在哪個邊界，不會一次亂調全部數值。

### 5.5 Bounding-box 格式

常見格式：

- `xyxy`：左上 `(x1, y1)`、右下 `(x2, y2)`。
- `xywh`：中心 `(x, y)`、width、height。
- `tlwh`：左上 `(x, y)`、width、height。
- Normalized coordinates：座標除以圖片寬高，落在約 `0..1`。

同一個 box 可以轉換格式，但中心座標和左上座標不能混用。

### 5.6 IoU 是什麼？

Intersection over Union 衡量兩個 boxes 的重疊程度：

```text
IoU = 交集面積 / 聯集面積
```

- `IoU = 1`：完全重合。
- `IoU = 0`：沒有重疊。

IoU 後面還會再次出現在 ByteTrack，但用途不同：此處可用於移除重複框；追蹤時則用來判斷 detection 是否接近預測 track。

### 5.7 NMS 是什麼？

模型可能為同一個人產生多個相近候選框。Non-Maximum Suppression 大致會：

1. 先選較高 confidence 的框。
2. 計算其他框與它的 IoU。
3. 移除高度重疊、看起來像重複預測的框。

YOLO26 預設推論路徑仍可使用 NMS，也提供可選的 NMS-free 輸出。第一版維持官方預設，不先修改這個選項。

### 5.8 Class 與 instance

Class 是物體種類；instance 是某一個具體物體。

```text
Person A：class person，instance 1
Person B：class person，instance 2
```

兩人 class 相同，但應有兩個 boxes。外層 box 包含小物體，也不代表小物體必然被合併；模型可以輸出互相重疊或包含的 boxes。

### 5.9 COCO 80 classes

`yolo26n.pt` 可輸出 COCO 80 類。本練習先使用：

```text
class ID 0 = person
```

常見類別還有 bicycle、car、motorcycle、bus、truck、bird、cat、dog、bottle、cup、chair、laptop、cell phone、book 等。完整且最新的 ID 對照以官方 [`coco.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml) 為準。

若最終機械手臂要追蹤 COCO 沒有的零件或自製物體，就需要之後的 custom training 流程。

### 5.10 這一步的輸入與輸出

```text
輸入：YOLO 候選預測
輸出：可交給 tracker 的 detections
```

每個 detection 仍只屬於目前 frame，還沒有跨 frame 的 ID。

---

## 6. 為什麼有 detections 還需要 ByteTrack？

YOLO 可以在每個 frame 找到人，但它通常不負責保證跨 frame 的身分一致：

```text
Frame 1：person box A
Frame 2：person box B
Frame 3：person box C
```

ByteTrack 要判斷 A、B、C 是否為同一個人，並輸出：

```text
Frame 1：box A → Track ID 7
Frame 2：box B → Track ID 7
Frame 3：box C → Track ID 7
```

### 6.1 Detection、track 與 tracklet

- Detection：YOLO 在目前 frame 看見的一個 box。
- Track：Tracker 維護的跨 frame 狀態，包含 ID、位置估計與生命週期。
- Tracklet：一段由多個 matched detections 串起來的短軌跡；程式與文章中有時會和 track 混用。

一句話區分：

> Box 是單一時間點的觀測；track ID 是把多個時間點串起來的標籤。

### 6.2 Tracking-by-detection

ByteTrack 屬於 tracking-by-detection：它依賴 YOLO 等 Detector 先產生 boxes，再做 association。

因此：

- YOLO 完全沒有偵測到的物體，ByteTrack 無法憑空建立可靠新 track。
- YOLO 的 false positives 與 false negatives 會影響 tracking。

---

## 7. 每一幀的 ByteTrack 流程

假設目前已經有一些 tracks，又收到新 frame 的 YOLO detections。ByteTrack 每幀大致依下列順序工作。

### 7.1 Step A：Kalman Filter 預測 tracks 的目前位置

每條 track 保存一個運動 state，例如 box 位置、大小、速度與不確定性。

Kalman Filter 有兩個核心操作：

```text
Predict：根據上一狀態預測這一幀的位置
Update：配到 detection 後，用觀測修正預測
```

如果暫時沒有 detection，就只有 Predict，沒有 Update。預測框不會停在最後位置，而會依運動模型繼續推進。

#### Covariance／uncertainty

Kalman Filter 不只保存「猜的位置」，也表示估計有多不確定。越久沒有 detection 修正，預測通常越不可靠。

#### 限制

短時間內速度與方向近似穩定時，預測較有效。突然轉彎、加速、長時間遮擋或攝影機移動時，預測可能偏離。

### 7.2 Step B：把 detections 分成高分與低分

```text
high-score detections
low-score detections
低於最低門檻的 detections
```

低分不等於一定是背景。物體遮擋、模糊或只露出一部分時，YOLO confidence 也可能下降。

### 7.3 Step C：第一輪 association

```text
Kalman 預測後的 tracks ↔ high-score detections
```

Tracker 會建立每條 track 與每個 detection 的 cost：

```text
             Det 1   Det 2   Det 3
Track 7       0.1     0.8     0.9
Track 12      0.7     0.2     0.8
```

若 cost 使用 `1 - IoU`，數字越小代表 boxes 越相似。閱讀程式時要先確認變數是 similarity 還是 distance，因為兩者判斷方向相反。

#### Hungarian algorithm

Hungarian algorithm 根據整張 cost matrix 找出整體成本較小的一對一 assignment。

一對一表示同一輪中：

- 一條 track 最多配一個 detection。
- 一個 detection 最多配一條 track。

Hungarian algorithm 不會產生 box，也不懂 person；它只解決「已知成本時，整組 pair 應該怎麼分配」。

#### Matching threshold／gating

最低成本仍可能很不合理，因此還要用門檻拒絕距離太遠或重疊太低的 pair。Association 不會強迫所有 tracks 和 detections 都必須配對。

### 7.4 Step D：第二輪 association

```text
第一輪未匹配的 active tracks ↔ low-score detections
```

這是 ByteTrack 的核心想法：被遮擋物體可能只剩低 confidence box，但該 box 仍與舊 track 預測位置相符，因此可以延續原 ID。

### 7.5 Step E：更新 track 狀態

配對結果可能產生：

```text
matched track + detection
    → Kalman Update
    → 延續原 track ID

未匹配且夠可靠的 high-score detection
    → 建立新 track／新 ID

未匹配的 low-score detection
    → 通常捨棄，不建立新 ID

兩輪都未匹配的 active track
    → 標記 Lost
```

低分框主要用來救回舊 tracks，而不是自由建立新 IDs，否則背景誤檢會產生大量短暫假軌跡。

### 7.6 Track state

常見生命週期：

```text
Unconfirmed → Tracked → Lost → Removed
                  ↑       │
                  └───────┘ re-activate
```

- Unconfirmed：剛建立，尚未累積足夠連續證據。
- Tracked／active：目前正常配對。
- Lost：暫時沒有 matching detection，但仍保留重連資格。
- Removed：超過保留期限，不再參與配對。

### 7.7 `track_buffer`

`track_buffer` 決定 Lost track 最多保留多久。它只表示「舊 ID 還有重新連上的資格」，不表示 Kalman 一定能準確預測那麼久。

- Buffer 太短：短暫遮擋容易斷 ID。
- Buffer 太長：過時 tracks 增多，可能提高誤配風險。

### 7.8 Lost track 如何 re-activate？

在 buffer 期限內，Lost track 仍保留狀態。若物體重新出現，新的高分 detection 與其預測位置符合 matching 條件，就能 re-activate 並沿用舊 ID。

若實際位置離預測太遠，原始 ByteTrack 無法神奇地知道是同一物體：舊 track 繼續 Lost，新 detection 可能建立新 ID。

### 7.9 ID switch 與 fragmentation

- ID switch：同一真實物體原本是 ID 7，後來變成 ID 12。
- Identity swap：兩個物體交錯後彼此交換 IDs。
- Fragmentation：同一真實軌跡被切成多段 predicted tracks。

原始 ByteTrack 的核心不是 Re-ID。若要利用外觀重新辨識，需加入 Re-ID 或選擇支援外觀特徵的 tracker；若攝影機本身移動，camera motion compensation 也可能重要。這些先不放進第一版。

### 7.10 這一步的輸入與輸出

```text
輸入：目前 frame 的 detections + 先前 tracks 狀態
輸出：目前 frame 的 tracked boxes + track IDs + 更新後狀態
```

### 7.11 `model.track()` 的即時追蹤參數

每次把 Webcam frame 送入 YOLO 與 ByteTrack 時會使用：

```python
result = model.track(
    frame,
    persist=True,
    tracker=TRACKER_CONFIG,
    conf=DETECTION_CONFIDENCE,
    imgsz=MODEL_IMAGE_SIZE,
    verbose=False,
)[0]
```

這裡三個參數的用途是：

#### `persist=True`

告訴 Ultralytics：「這次的 frame 是上一個 frame 的延續。」Tracker 因此保留前一幀的追蹤狀態，讓同一物體能延續原本的 Track ID。

它不是把結果存進硬碟，也不是永久保存身分。程式結束後狀態就會消失；若逐幀呼叫時沒有維持 tracker 狀態，ID 也無法可靠地跨 frame 延續。

#### `imgsz=MODEL_IMAGE_SIZE`

設定 YOLO inference 使用的影像大小；目前 `MODEL_IMAGE_SIZE = 640`。Ultralytics 會先將 Webcam frame resize／letterbox 到模型使用的尺寸，推論後再把 box 座標映射回原始 frame。

它不是在設定 Webcam 本身的拍攝解析度：

- 較大的 `imgsz`：通常保留較多小物體細節，但更慢、更耗記憶體。
- 較小的 `imgsz`：通常較快，但可能漏掉小物體或細節。

#### `verbose=False`

關閉 Ultralytics 每一幀的詳細終端輸出，避免即時 Webcam 執行時一直洗版。它只影響 log 顯示，不會改變 detection 或 tracking 結果。

### 7.12 為什麼 lesson 看不到兩次 association？

因為 lesson 呼叫的是 Ultralytics 的高階 API：

```python
result = model.track(...)[0]
```

`model.track()` 回傳以前，套件內部已經完成：

```text
YOLO 產生 detections
    ↓
Ultralytics 將 detections 傳給 BYTETracker.update()
    ↓
依 detection confidence 分成 high-score 與 low-score
    ↓
第一輪：tracked/lost tracks ↔ high-score detections
    ↓
第二輪：第一輪沒配     到的 active tracks ↔ low-score detections
    ↓
未配對且符合建立門檻的 high-score detection 才可能建立新 ID
    ↓
回傳已經帶有 track_id 的最終 result
```

目前安裝的 Ultralytics `8.4.192` 搭配預設 `bytetrack.yaml`，關鍵門檻是：

```text
model.track(conf=0.10)
    → Detector 最低 confidence 門檻，讓低分框有機會進入 Tracker

track_high_thresh = 0.25
    → confidence >= 0.25 的 detection 進入第一輪 association

track_low_thresh = 0.10
    → 0.10 < confidence < 0.25 的 detection 進入第二輪 association
```

重點是：

> High／low 是依 detection confidence 分組，不是依 `track_id` 分組。

Detection 在 association 前只有 box、class、confidence，還沒有最終 `track_id`。Association 成功後，它才會沿用既有 track 的 ID；配對失敗且高分 detection 符合 `new_track_thresh` 時，才可能建立新 ID。因此你看到畫面上的 ID 改變，是 association 的「結果」，不是分組 association 的「輸入」。

Lesson 5 從 `result.boxes.id` 讀到的已經是兩輪 association 完成後的 ID。若要直接觀察第一輪與第二輪各配到哪些 detection，必須在 `BYTETracker.update()`、`_first_association()`、`_second_association()` 內加入診斷輸出；單看最終 `result` 無法完整還原每一輪配對過程。

### 7.13 `set[int]`、`dict[int, int]` 是什麼語法？

Webcam／影片追蹤程式會用三個容器保存觀察紀錄：

```python
previous_visible_ids: set[int] = set()
last_visible_frame: dict[int, int] = {}
last_class_name: dict[int, str] = {}
```

冒號右邊的 `set[int]`、`dict[int, int]` 是 type hint（型別標註），用來告訴閱讀者、編輯器和 type checker 這個變數預期保存什麼資料。一般 Python 執行時不會只因為 type hint 就自動阻止錯誤型別。

#### `previous_visible_ids: set[int] = set()`

- `set[int]`：預期是一組整數。
- `set()`：建立空集合。
- 集合不保存重複值，適合記錄「上一幀有哪些 Track ID」。

例如上一幀看見 ID 3、8：

```python
previous_visible_ids = {3, 8}
```

目前這一幀若只剩 `{8}`，便能用集合差集找出消失的 ID：

```python
disappeared_ids = previous_visible_ids - current_visible_ids
# 結果是 {3}
```

#### `last_visible_frame: dict[int, int] = {}`

- `dict[int, int]`：key 是整數，value 也是整數。
- `{}`：建立空字典。
- 本程式用 `Track ID → 最後出現的 frame 編號` 保存資料。

```python
last_visible_frame = {
    3: 120,
    8: 125,
}
```

表示 ID 3 最後出現在第 120 幀，ID 8 最後出現在第 125 幀。

實際迴圈中的：

```python
last_visible_frame[track_id] = processed_frames
```

意思是「用 `track_id` 當 key，把它最後一次出現的 frame 編號更新成目前的 `processed_frames`」。若該 key 已存在就覆蓋舊值；不存在就新增一筆。

#### `last_class_name: dict[int, str] = {}`

- `dict[int, str]`：key 是整數，value 是字串。
- 本程式用 `Track ID → 最後一次看到的 class name` 保存資料。

```python
last_class_name = {
    3: "person",
    8: "car",
}
```

實際迴圈中的：

```python
last_class_name[track_id] = class_name
```

意思是記住該 Track ID 最後一次對應的類別名稱，之後即使它在目前 frame 消失，仍能在 `missing_from_output` 事件中寫出原本的 class。

這兩行只是 lesson 自己的統計／事件紀錄，執行時間在 `model.track()` 回傳之後；它們不會參與 ByteTrack association，也不會決定或修改 Track ID。

三者合起來的用途是：集合負責比較前後兩幀有哪些 ID；兩個字典負責用 Track ID 查回它最後出現的 frame 與 class。

---

## 8. Tracks 回到 OpenCV：畫圖與輸出影片

Tracker 完成後，我們會把結果畫回原始 frame：

```text
bounding box
class name
YOLO confidence
track ID
```

繪圖只是視覺化，不會修改 YOLO 或 ByteTrack 的判斷。

### 8.1 `result.plot()` 與 `writer.write()`

```python
annotated_frame = result.plot()
writer.write(annotated_frame)
```

第一行：

```python
annotated_frame = result.plot()
```

Ultralytics 讀取 `result` 內已完成的 boxes、class、confidence 與 Track ID，在原始 frame 的副本上畫框和文字，再回傳一張新的 BGR NumPy image。它只是把現有結果畫出來，不會再次執行 YOLO 或 association。

第二行：

```python
writer.write(annotated_frame)
```

OpenCV 將這張已畫好標記的 frame 編碼並追加到輸出影片。每跑一次迴圈就寫入一張，最後才形成完整影片。

```text
result：結構化追蹤結果
    ↓ result.plot()
annotated_frame：已畫框的影像 array
    ↓ writer.write()
輸出影片中的一幀
```

Webcam 即時版不一定要寫檔，因此使用 `cv2.imshow()` 顯示 `annotated_frame`；影片版才用 `writer.write()` 保存。

### 8.2 `VideoWriter`

輸出影片需要固定：

- frame width 與 height；
- FPS；
- codec；
- 色彩格式。

寫入的 frame 尺寸若和建立 writer 時不同，可能寫入失敗或得到損壞影片。

### 8.3 Resource lifecycle

`VideoCapture`、`VideoWriter` 與攝影機會持有系統資源。程式結束時需要 `release()`；若使用 GUI window，也要正確關閉。

### 8.4 此時才觀察效能

- Latency：一個 frame 從輸入到結果花多久。
- Throughput／FPS：每秒處理多少 frames。

即時機械控制更在意最新 frame 的 latency；離線處理可能更在意整體 throughput。高處理 FPS 也不一定代表沒有輸入排隊造成的延遲。

---

## 9. 如何判斷結果好不好？

評估也要沿著 pipeline 分開。

### 9.1 YOLO detection metrics

- Precision：模型報出的 detections 中，多少是真的。
- Recall：真實物體中，多少被模型找到。
- AP：單一 class 在不同 operating points 下的 precision-recall 表現摘要。
- mAP：多個 classes 的 AP 平均。

### 9.2 ByteTrack tracking metrics

- IDs：ID switch 次數，越少越好。
- IDF1：跨時間的身分一致性，越高越好。
- MOTA：綜合 false positives、false negatives 與 ID switches；容易受 Detector 品質影響。
- HOTA：同時考量 detection 與 association 品質。

不同資料集的長度與物體數不同，不能直接比較 raw IDs 數量。

### 9.3 系統指標

- FPS／latency。
- CPU、GPU 與記憶體使用量。
- 長時間執行是否累積延遲。
- Webcam 或影片讀取是否丟 frame。

---

## 10. WSL 影片版如何移到 Windows Webcam？

我們會讓核心流程不依賴單一輸入來源：

```text
WSL：VideoCapture("test.mp4")
Windows：VideoCapture(0)
```

後面的步驟保持相同：

```text
frame → YOLO → detections → ByteTrack → tracks → draw
```

### 10.1 為什麼 Python environment 不能共用？

WSL 與 Windows 是不同作業系統環境。兩邊需要各自建立 virtual environment 並安裝 packages；source code 可以共用，但 `.venv` 中的可執行檔與編譯套件不能直接共用。

### 10.2 CPU 與 GPU

相同模型可在 CPU 或支援的 GPU 執行，主要差異是速度、記憶體與安裝需求。第一版先使用 CPU，以免把 GPU driver 問題和 OpenCV／ByteTrack 學習混在一起。

---

## 11. 未來真的要訓練自訂物體時，流程放在哪裡？

只有當最終目標不在 COCO classes 中，才進入另一條 training pipeline：

```text
蒐集目標物圖片
    ↓
為每張圖標註 class 與 bounding boxes
    ↓
切分 train / validation / test
    ↓
從 pretrained weights 開始 fine-tune
    ↓
forward → loss → backpropagation → optimizer update
    ↓ 重複多個 batches / epochs
驗證 precision、recall、mAP 與 overfitting
    ↓
輸出自己的 best.pt
    ↓
把 inference pipeline 的 yolo26n.pt 換成 best.pt
```

### 11.1 Batch、iteration、epoch

- Sample：一筆訓練資料。
- Batch：一次送入模型的多筆資料。
- Iteration／step：用一個 batch 更新一次 weights。
- Epoch：全部 training data 大致看過一輪。

### 11.2 Train、validation、test

- Train set：用來更新 weights。
- Validation set：訓練期間選擇設定與檢查泛化，不更新 weights。
- Test set：最後評估，不應反覆拿來調參。

### 11.3 Overfitting

Overfitting 是模型記住 training data 細節，卻不能處理新場景。更多且更具代表性的資料、data augmentation、regularization 和適時停止訓練可協助緩解。

### 11.4 Transfer learning

從 `yolo26n.pt` 開始 fine-tune，而不是從隨機 weights 開始，稱為 transfer learning。模型保留一般視覺特徵，再學習自己的 classes。

這整段是未來工作，不會混入第一版 tracking 練習。

---

## 12. 開始寫 code 前的流程檢查

沿著同一條資料流，用自己的話回答：

1. MP4 如何變成一張 frame？
2. Frame 為什麼要 resize、轉 tensor 與 normalize？
3. Backbone、neck、head 各自接收什麼、輸出什麼？
4. Confidence threshold 在哪裡篩選資料？調高、調低各有什麼代價？
5. Detection 與 track 有何不同？
6. ByteTrack 為什麼要做兩輪 association？
7. Kalman Filter 在有 detection 與沒有 detection 時分別做什麼？
8. `track_buffer` 為什麼不代表保證能追蹤固定幀數？
9. 最後是哪個元件負責把框和 ID 畫到影片？

若某一題說不清楚，就回到該流程階段，不需要把整份文件重新讀一遍。

## 13. 接下來的實作順序

```text
Step 1  OpenCV 讀取一張 frame
Step 2  檢查 frame 的 shape、dtype 與座標
Step 3  OpenCV 跑完整段影片並輸出副本
Step 4  YOLO 對單張 frame 做 detection
Step 5  逐項印出 box、class、confidence
Step 6  對連續 frames 啟用 ByteTrack
Step 7  讀出並畫出 track ID
Step 8  製造短暫遮擋，觀察 Lost、re-activate 與 new ID
Step 9  沿著這個流程閱讀 `BYTETracker.update()` 原始碼
Step 10 在 Windows 將影片來源換成 Webcam
```

每一步只新增一個變因。發生錯誤時先確認是哪一個流程邊界失敗，不同時更換模型、tracker、影片和執行環境。

## 14. 參考資料

- [Ultralytics YOLO architecture](https://docs.ultralytics.com/guides/yolo-architecture/)
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- [Ultralytics COCO dataset](https://docs.ultralytics.com/datasets/detect/coco/)
- [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)
- [OpenCV VideoWriter](https://docs.opencv.org/4.x/dd/d9e/classcv_1_1VideoWriter.html)
- [ByteTrack paper](https://arxiv.org/abs/2110.06864)
- [FoundationVision ByteTrack source](https://github.com/FoundationVision/ByteTrack)
