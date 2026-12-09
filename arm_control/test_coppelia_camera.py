"""
測試連線至 CoppeliaSim EDU 並讀取虛擬相機 (Vision Sensor) 或控制關節。
使用前請先開啟 CoppeliaSim EDU 主程式。
"""
import cv2
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient


def main():
    print("正在連線至 CoppeliaSim EDU (ZMQ Remote API, 預設 port 23000)...")
    client = RemoteAPIClient()
    sim = client.require("sim")

    version = sim.getInt32Param(sim.intparam_program_full_version)
    print(f"成功連上 CoppeliaSim！版本號代碼: {version}")

    # 範例：若場景中有名為 '/Vision_sensor' 的虛擬相機，可取消下方註解讀取畫面
    # sensor_handle = sim.getObject('/Vision_sensor')
    # sim.startSimulation()
    # img_bytes, [res_x, res_y] = sim.getVisionSensorImg(sensor_handle)
    # img = np.frombuffer(img_bytes, dtype=np.uint8).reshape((res_y, res_x, 3))
    # img = cv2.cvtColor(cv2.flip(img, 0), cv2.COLOR_RGB2BGR)
    # cv2.imshow("CoppeliaSim Vision Sensor", img)
    # cv2.waitKey(0)
    # sim.stopSimulation()


if __name__ == "__main__":
    main()
