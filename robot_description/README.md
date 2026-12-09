# 機械手臂 URDF 與 3D 網格交接區 (`robot_description/`)

本資料夾為**機構組（FreeCAD）**與**視覺控制組（YOLO + Motor FK + HAL）**的標準交接介面：

- `so_arm100_sample.urdf`：5 軸桌面伺服手臂標準 URDF 結構範本（已通過 `arm_control/urdf_kinematics.py` 運動學精準度驗證，誤差 `< 0.002 mm`）。
- 當機構組從 FreeCAD 匯出正式手臂之 `.urdf` 與 `meshes/*.stl` 放入此處後：
  - **GitHub 網頁端**可直接點開 `.stl` 進行 3D 旋轉預覽。
  - **視覺控制端**無須修改任何矩陣程式碼，直接執行：
    ```bash
    python lessons/lesson_11_3d_visual_servoing.py --urdf robot_description/your_arm.urdf
    ```
