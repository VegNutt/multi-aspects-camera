"""
一鍵在已開啟的 CoppeliaSim EDU 中自動建立「雙軸追蹤機械手臂雲台 + 640x480 Vision Sensor + 走動人物 (Walking Bill)」測試場景！

使用步驟：
1. 開啟 CoppeliaSim EDU 空白場景
2. 執行：python setup_coppelia_demo_scene.py
3. 接著直接執行：python lesson_08_target_lock_servo.py --source coppelia --classes 0
   即可看到手臂上的相機自動鎖定並轉頭跟著走動的人物跑！
"""

from __future__ import annotations

import math
from pathlib import Path

from coppeliasim_zmqremoteapi_client import RemoteAPIClient


COPPELIA_MODELS_DIR = Path(r"D:\CoppeliaSimEdu\models")


def main() -> None:
    print("正在連線至 CoppeliaSim EDU 建立自動追蹤測試場景...")
    client = RemoteAPIClient()
    sim = client.require("sim")

    if sim.getSimulationState() != sim.simulation_stopped:
        sim.stopSimulation()

    # 1. 建立底座柱 (Base)
    base = sim.createPrimitiveShape(sim.primitiveshape_cylinder, [0.15, 0.15, 0.8], 0)
    sim.setObjectAlias(base, "arm_base")
    sim.setObjectPosition(base, [0.0, 0.0, 0.4], sim.handle_world)
    sim.setObjectInt32Param(base, sim.shapeintparam_static, 1)
    sim.setObjectInt32Param(base, sim.shapeintparam_respondable, 0)

    # 2. 建立左右旋轉馬達 (/pan_joint, 繞 Z 軸轉動)
    pan_joint = sim.createJoint(sim.joint_revolute_subtype, sim.jointmode_kinematic, 0, [0.12, 0.04])
    sim.setObjectAlias(pan_joint, "pan_joint")
    sim.setObjectPosition(pan_joint, [0.0, 0.0, 0.82], sim.handle_world)
    sim.setObjectParent(pan_joint, base, True)

    pan_link = sim.createPrimitiveShape(sim.primitiveshape_cuboid, [0.08, 0.08, 0.12], 0)
    sim.setObjectAlias(pan_link, "pan_link")
    sim.setObjectPosition(pan_link, [0.0, 0.0, 0.90], sim.handle_world)
    sim.setObjectInt32Param(pan_link, sim.shapeintparam_static, 1)
    sim.setObjectInt32Param(pan_link, sim.shapeintparam_respondable, 0)
    sim.setObjectParent(pan_link, pan_joint, True)

    # 3. 建立上下俯仰馬達 (/tilt_joint, 繞水平軸轉動)
    tilt_joint = sim.createJoint(sim.joint_revolute_subtype, sim.jointmode_kinematic, 0, [0.10, 0.03])
    sim.setObjectAlias(tilt_joint, "tilt_joint")
    sim.setObjectPosition(tilt_joint, [0.0, 0.0, 0.98], sim.handle_world)
    # 將關節 Z 軸轉成指向 +Y 軸，使正轉/負轉對應鏡頭上下抬頭低頭
    sim.setObjectOrientation(tilt_joint, [-math.pi / 2.0, 0.0, 0.0], sim.handle_world)
    sim.setObjectParent(tilt_joint, pan_link, True)

    camera_mount = sim.createPrimitiveShape(sim.primitiveshape_cuboid, [0.10, 0.06, 0.06], 0)
    sim.setObjectAlias(camera_mount, "camera_mount")
    sim.setObjectPosition(camera_mount, [0.05, 0.0, 0.98], sim.handle_world)
    sim.setObjectInt32Param(camera_mount, sim.shapeintparam_static, 1)
    sim.setObjectInt32Param(camera_mount, sim.shapeintparam_respondable, 0)
    sim.setObjectParent(camera_mount, tilt_joint, True)

    # 4. 建立 640x480 透視 Vision Sensor (/Vision_sensor)，朝向 +X 前方
    # options=0, intParams=[resX, resY, 0, 0], floatParams=[nearClip, farClip, viewAngle, ...]
    vision_sensor = sim.createVisionSensor(
        0,
        [640, 480, 0, 0],
        [0.05, 30.0, math.radians(60.0), 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    sim.setObjectAlias(vision_sensor, "Vision_sensor")
    sim.setObjectPosition(vision_sensor, [0.11, 0.0, 0.98], sim.handle_world)
    # 讓 Vision Sensor 的拍攝軸 (+Z) 朝向世界座標的 +X 方向，且畫面正立 (+Y 朝下或對應翻轉)
    sim.setObjectOrientation(
        vision_sensor,
        [-math.pi / 2.0, math.pi / 2.0, 0.0],
        sim.handle_world,
    )
    sim.setObjectParent(vision_sensor, camera_mount, True)

    # 5. 載入內建走動人物模型 (Walking Bill) 放在鏡頭前方 (+X = 2.8m)
    bill_model = COPPELIA_MODELS_DIR / "people" / "Walking Bill.ttm"
    if bill_model.exists():
        bill_handle = sim.loadModel(str(bill_model))
        sim.setObjectPosition(bill_handle, [2.8, -1.2, 0.0], sim.handle_world)
        sim.setObjectOrientation(bill_handle, [0.0, 0.0, math.pi / 2.0], sim.handle_world)
        print(f"已載入走動人物目標: {bill_model.name}")
    else:
        print(f"[提示] 找不到 {bill_model}，你可手動從左側 people 拖入人物模型")

    print("\n=== 場景建立完成！===")
    print("已建立物件：")
    print("  - /pan_joint     (底座左右旋轉馬達)")
    print("  - /tilt_joint    (手臂上下俯仰馬達)")
    print("  - /Vision_sensor (640x480 RGB 虛擬相機)")
    print("\n現在請直接執行：")
    print("  conda activate bytetrack")
    print("  python lesson_08_target_lock_servo.py --source coppelia --classes 0")


if __name__ == "__main__":
    main()
