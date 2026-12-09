# 模擬器選型與雙人協作整合規劃（目前主用 CoppeliaSim EDU / 預留 Isaac Sim）

> [!IMPORTANT]
> **目前專案狀態**：考量本機筆電硬體（RTX 3060 Laptop 6 GB VRAM）與開發效率，**目前暫時將模擬器由 `isaac_sim` 改為 `coppelia`（CoppeliaSim EDU）**，並建立專用的 `coppelia` Conda 房間與 `bytetrack` 房間搭配測試。

## 1. 背景與硬體條件

* **本機硬體規格**：NVIDIA GeForce RTX 3060 Laptop GPU（**6 GB VRAM**）
* **雙房間 Conda 環境配置**：
  * **房間 A（`D:\Miniconda3\envs\bytetrack`）**：Python 3.10 + PyTorch 2.6.0+cu124 + Ultralytics YOLO + ByteTrack / BoT-SORT + Norfair + ZeroMQ
  * **房間 B（`D:\Miniconda3\envs\coppelia`）**：Python 3.10 + `coppeliasim-zmqremoteapi-client` + `pyzmq` + OpenCV（搭配 **CoppeliaSim EDU** 主程式）
  * *(保留備用：`D:\Miniconda3\envs\isaac_sim`)*
* **團隊分工**：
  * **Partner（機構與模擬端）**：使用 **FreeCAD** 設計機械手臂機構，匯出 URDF / 3D 模型至 **CoppeliaSim EDU**（或未來切換回 Isaac Sim）。
  * **我方（視覺與控制端）**：負責 **YOLO 目標偵測 + 多目標追蹤（ByteTrack / BoT-SORT / Norfair）+ 視覺伺服控制邏輯**。

---

## 2. 為什麼現階段先改用 CoppeliaSim EDU？

1. **對 6 GB VRAM 極度友善（可直接在單機同時跑「方法二」！）**：
   * CoppeliaSim EDU 啟動快速、記憶體與顯存佔用極低（通常不到 1 GB VRAM），**你的 RTX 3060 筆電可以同時開著 CoppeliaSim EDU + 即時跑 YOLO 與 BoT-SORT**，完全不會爆顯存！
2. **原生內建 ZeroMQ Remote API（完美契合雙房間架構）**：
   * CoppeliaSim 4.x 內建官方 `coppeliasim-zmqremoteapi-client`，外部 Python 房間（`coppelia` 或 `bytetrack`）只要幾行程式碼就能直接讀取 CoppeliaSim 裡的 **Vision Sensor（虛擬相機畫面）**、取得物體真實 3D/2D 座標（自動產生 Ground Truth），並直接驅動機械手臂關節（`sim.setJointTargetPosition`）。
3. **完美支援 FreeCAD URDF 匯入**：
   * Partner 在 FreeCAD 設計完的機械手臂匯出成 **URDF + STL/OBJ** 後，CoppeliaSim EDU 內建 **Modules → Importers → URDF Importer**，可一鍵匯入機械手臂並掛上 Vision Sensor。

---

## 3. 階段策略：先方法一（檔案接力），再方法二（即時通訊）

### 方法一：檔案接力法（階段一：評估與選型 Tracker）

```text
[CoppeliaSim EDU + coppelia 房間]
  1. 載入機械手臂與 Vision Sensor (虛擬相機)，執行預設旋轉/平移軌跡
  2. 輸出相機畫面 (coppelia_arm.mp4)
  3. 自動透過 sim.getObjectPosition / 投影矩陣匯出 100% 精準 2D Bounding Box (gt.txt) 與關節角度 (joint_states.csv)
          │
          ▼
[bytetrack 房間 (lesson_06_compare_trackers.py)]
  4. 讀取同一支 coppelia_arm.mp4 與 gt.txt
  5. 公平比較 ByteTrack、BoT-SORT (GMC / Re-ID)、Norfair 的 MOTA、IDF1、ID Switch
```

### 方法二：本機／跨機通訊連線（階段二：閉迴路即時控制）

```text
[環境 B：CoppeliaSim EDU 模擬器]             [環境 A：bytetrack 房間 (未來的 Raspberry Pi)]
  扮演「虛擬機械手臂 + Vision Sensor」  <===>    扮演「YOLO + Tracker + 控制演算法」
  1. 透過 ZMQ Remote API 送出相機畫面    --->     2. 接收畫面，執行 YOLO + 最佳 Tracker
  4. 接收目標角度，驅動虛擬手臂馬達      <---     3. 計算目標偏移量，回傳 Servo 控制指令
```

---

## 4. FreeCAD → CoppeliaSim EDU / Isaac Sim 轉換對照表

| 比較項目 | CoppeliaSim EDU（目前採用） | NVIDIA Isaac Sim（未來備用） | PyBullet / MuJoCo |
|---|---|---|---|
| **FreeCAD 匯入方式** | 內建 **URDF Importer**（或直接匯入 STL/OBJ 組裝關節） | 內建 **URDF Importer** 轉 `.usd` | 程式碼載入 `.urdf` |
| **Python 通訊方式** | 官方內建 **ZMQ Remote API** (`from coppeliasim_zmqremoteapi_client import RemoteAPIClient`) | 需自寫 Socket / ROS 2 | 需自寫 Socket |
| **硬體資源需求** | **低（6 GB VRAM 可同時開模擬器 + 跑 YOLO）** | **極高（單開即吃滿 6 GB VRAM）** | **極低** |
| **虛擬相機與貼圖** | 支援 Vision Sensor，可載入擬真人物模型或貼上真實照片紋理供 YOLO 偵測 | RTX 光線追蹤擬真渲染 | 傳統 OpenGL 色塊 |
