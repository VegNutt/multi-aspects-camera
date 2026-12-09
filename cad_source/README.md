# FreeCAD 機構原始檔區 (`cad_source/`)

本資料夾供機構組存放 **FreeCAD 原始設計檔 (`.FCStd`)**。

## 雙人協作與匯出流程
1. 於 FreeCAD 完成或修改機械手臂連桿與關節設計後，請儲存 `.FCStd` 於本資料夾。
2. 使用 FreeCAD 的 **`CROSS` (RobotCAD)** 外掛（或手動匯出各連桿 `.stl`），將最新版的 **`.urdf` 與 `meshes/*.stl`** 匯出至隔壁的 [`../robot_description/`](../robot_description/) 資料夾。
3. `git commit` 並 `git push` 後，視覺控制組即可直接以 `python lessons/lesson_11_3d_visual_servoing.py --urdf robot_description/<檔名>.urdf` 自動載入最新手臂尺寸！
