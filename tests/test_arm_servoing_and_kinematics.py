import json
import numpy as np

from arm_control.motor_motion_compensation import (
    MotorFKTransformation,
    compute_motor_fk_affine_warp,
    so_arm100_camera_fk,
)
from arm_control.robot_arm_hal import ArmJointState
from arm_control.target_recovery_reid import SmartTargetLockManager
from arm_control.urdf_kinematics import URDFKinematicsChain
from lessons.lesson_08_target_lock_servo import (
    DetectedBox,
    PanTiltPDController,
    TargetLockManager,
)
from lessons.lesson_11_3d_visual_servoing import PanTiltReach3DController


def test_target_lock_manager_holds_locked_id_under_distractor_and_occlusion() -> None:
    mgr = TargetLockManager(auto_lock=True, max_lost_frames=10)
    det_center = DetectedBox(1, 32, "sports ball", 0.90, (290.0, 210.0, 350.0, 270.0))
    det_side = DetectedBox(2, 32, "sports ball", 0.95, (40.0, 50.0, 100.0, 110.0))

    state, locked = mgr.update([det_side, det_center], 640, 480)
    assert state == "LOCKED"
    assert locked is det_center
    assert mgr.locked_id == 1

    # When ID 1 is temporarily occluded while ID 2 remains visible, manager stays in SEARCHING and does NOT hijack ID 2
    state2, locked2 = mgr.update([det_side], 640, 480)
    assert state2 == "SEARCHING"
    assert locked2 is None
    assert mgr.locked_id == 1


def test_pan_tilt_pd_controller_deadzone_and_polarity() -> None:
    ctrl = PanTiltPDController(deadzone=0.05, pan_sign=-1.0, tilt_sign=-1.0)
    # Inside deadzone -> zero motor movement
    _, _, dp0, dt0 = ctrl.compute(325.0, 242.0, 640, 480)
    assert dp0 == 0.0 and dt0 == 0.0

    # Target to the right (x > 320) -> negative pan delta
    ex, ey, dp, dt = ctrl.compute(520.0, 380.0, 640, 480)
    assert ex > 0.0 and ey > 0.0
    assert dp < 0.0 and dt < 0.0


def test_urdf_kinematics_matches_analytic_so_arm100_fk() -> None:
    chain = URDFKinematicsChain("robot_description/so_arm100_sample.urdf")
    assert chain.active_joint_names == ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]

    q = [0.25, -1.35, 1.25, 0.35, -1.5708]
    pos_urdf, rot_urdf = chain.forward_kinematics(q)
    pos_analytic, rot_analytic = so_arm100_camera_fk(*q)

    assert np.allclose(pos_urdf, pos_analytic, atol=1e-4)
    assert np.allclose(rot_urdf, rot_analytic, atol=1e-4)


def test_motor_fk_transformation_roundtrip_and_affine_warp() -> None:
    p0, r0 = so_arm100_camera_fk(0.0, -1.35, 1.30, 0.42)
    p1, r1 = so_arm100_camera_fk(0.08, -1.35, 1.30, 0.42)
    tf0 = MotorFKTransformation(p0, r0)
    tf1 = MotorFKTransformation(p1, r1)

    pts = np.array([[220.0, 180.0], [340.0, 290.0]])
    roundtrip = tf0.abs_to_rel(tf0.rel_to_abs(pts))
    assert np.allclose(pts, roundtrip, atol=1e-6)

    warp = compute_motor_fk_affine_warp(tf0, tf1)
    assert warp.shape == (2, 3)
    # Turning pan +0.08 rad (left) shifts image points to the right (+u)
    assert warp[0, 2] > 5.0


def test_smart_target_recovery_coasting_patrol_and_hsv_reid() -> None:
    mgr = SmartTargetLockManager(auto_lock=True, coasting_frames=3, reid_similarity_thresh=0.80)
    frame1 = np.full((480, 640, 3), (120, 160, 190), dtype=np.uint8)
    frame1[200:280, 440:520] = (20, 30, 230)  # Red ball on right
    det1 = DetectedBox(1, 32, "sports ball", 0.92, (440.0, 200.0, 520.0, 280.0))

    st, _ = mgr.update([det1], frame1)
    assert st == "LOCKED" and mgr.locked_id == 1

    st_coast, _ = mgr.update([], frame1)
    assert st_coast == "COASTING"
    dp_coast, _ = mgr.compute_recovery_deltas(st_coast, 0.0, 0.0)
    assert dp_coast < 0.0

    for _ in range(4):
        st_patrol, _ = mgr.update([], frame1)
    assert st_patrol == "PATROL"

    # Re-entry with new ID=9 alongside wrong-color distractor ID=8
    frame2 = np.full((480, 640, 3), (120, 160, 190), dtype=np.uint8)
    frame2[180:260, 80:160] = (235, 45, 20)   # Blue distractor
    frame2[210:290, 340:420] = (24, 34, 226)  # Returning Red ball
    det_blue = DetectedBox(8, 32, "sports ball", 0.91, (80.0, 180.0, 160.0, 260.0))
    det_red_new = DetectedBox(9, 32, "sports ball", 0.89, (340.0, 210.0, 420.0, 290.0))

    st_reid, _ = mgr.update([det_blue, det_red_new], frame2)
    assert st_reid == "LOCKED"
    assert mgr.locked_id == 9
    assert mgr.reid_relock_count == 1


def test_3d_reach_decoupling_and_serial_json_packet() -> None:
    js_near = ArmJointState.from_pan_tilt_reach(0.0, 0.0, -0.4)
    js_far = ArmJointState.from_pan_tilt_reach(0.0, 0.0, +0.4)
    _, r_near = so_arm100_camera_fk(js_near.rotation, js_near.pitch, js_near.elbow, js_near.wrist_pitch, js_near.wrist_roll)
    p_near, _ = so_arm100_camera_fk(js_near.rotation, js_near.pitch, js_near.elbow, js_near.wrist_pitch, js_near.wrist_roll)
    p_far, r_far = so_arm100_camera_fk(js_far.rotation, js_far.pitch, js_far.elbow, js_far.wrist_pitch, js_far.wrist_roll)

    # Reaching forward increases forward extension (-Y) while keeping optical axis direction invariant!
    assert -p_far[1] > -p_near[1] + 0.08
    assert np.allclose(r_near[:, 2], r_far[:, 2], atol=1e-4)

    pkt = json.loads(js_far.to_serial_json_line())
    assert set(pkt.keys()) == {"J1", "J2", "J3", "J4", "J5", "J6"}

    ctrl3d = PanTiltReach3DController(target_box_px=90.0)
    small_far_box = DetectedBox(1, 32, "sports ball", 0.9, (300.0, 220.0, 345.0, 265.0))  # 45px < 90px
    _, _, ez, _, _, _, d_reach = ctrl3d.compute(small_far_box, 640, 480)
    assert ez > 0.0 and d_reach > 0.0


def test_smart_target_rejects_same_id_hijack_and_preserves_frozen_anchor() -> None:
    mgr = SmartTargetLockManager(auto_lock=True, coasting_frames=3, reid_similarity_thresh=0.80)
    frame_red = np.full((480, 640, 3), (120, 160, 190), dtype=np.uint8)
    frame_red[200:280, 280:360] = (20, 30, 230)  # Red ball
    det_red = DetectedBox(1, 32, "sports ball", 0.92, (280.0, 200.0, 360.0, 280.0))

    st0, _ = mgr.update([det_red], frame_red)
    assert st0 == "LOCKED" and mgr.locked_id == 1
    anchor_copy = mgr.anchor_fingerprint.copy()

    # Simulate ByteTrack IoU hijack: same track_id=1 suddenly put onto a Blue ball!
    frame_hijack = np.full((480, 640, 3), (120, 160, 190), dtype=np.uint8)
    frame_hijack[200:280, 280:360] = (235, 45, 20)  # Blue ball wearing ID=1!
    det_hijacked = DetectedBox(1, 32, "sports ball", 0.90, (280.0, 200.0, 360.0, 280.0))

    st1, box1 = mgr.update([det_hijacked], frame_hijack)
    # Must immediately intercept the hijack, refuse to follow the blue ball, and keep frozen anchor uncorrupted!
    assert st1 == "COASTING" and box1 is None
    assert 1 in mgr._known_other_ids
    assert np.allclose(mgr.anchor_fingerprint, anchor_copy)
