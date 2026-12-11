"""
PROJECT ATLAS — Python Candidate Mission Controller (Level 2 Optimized)

Dynamic, deterministic, fault-resilient, and time-optimized pick-and-place
controller for ATLAS-6R. Integrates verified limits from the persistent Level 2
Engineering Black Box (`candidate/black-box/black_box.py`), routes dynamically
around arbitrary 3D obstacles using `planner.py`, compensates bounded sensor
noise via post-grasp offset measurement, and recovers cleanly from transient
`GRIPPER_SLIP_FAULT` events.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Import zero-dependency AtlasClient, planner, and Level 2 Black Box limits
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))
sys.path.insert(0, str(REPO_ROOT / "candidate" / "strategies"))
sys.path.insert(0, str(REPO_ROOT / "candidate" / "black-box"))

from atlas_client import AtlasClient  # noqa: E402
from black_box import get_verified_limits  # noqa: E402
from planner import plan_joint_path  # noqa: E402

LIMITS = get_verified_limits()
MAX_SPEED = LIMITS["max_speed_scale"]  # Verified 1.0 in packages/robot-model/index.js (FACT-01)
MAX_GRASP_ATTEMPTS = 4
RELEASE_HOVER_Z = 0.008  # 8 mm above resting center (well under 45 mm limit, clear of platform)


def _wrap_square_grasp_yaw(obj_yaw: float, obj_size: List[float], ref_yaw: float = 0.0) -> float:
    """
    For square modules (sx == sy), align parallel gripper jaws to the nearest 90-degree
    symmetric face relative to ref_yaw to avoid unnecessary J6 wrist rotation.
    """
    if abs(obj_size[0] - obj_size[1]) < 1e-4:
        quarter = 0.5 * math.pi
        k = round((ref_yaw - obj_yaw) / quarter)
        return obj_yaw + k * quarter
    return obj_yaw


def _execute_joint_path(
    client: AtlasClient,
    joint_waypoints: List[List[float]],
    speed_scale: float,
    planned_xyz: List[List[float]],
) -> List[float]:
    """Execute swept-verified joint waypoints and update 3D dashboard preview path."""
    last_joints: List[float] = []
    for q in joint_waypoints:
        fk = client.compute_fk(q)["data"]
        planned_xyz.append(fk["tcp"]["position"])
        client.set_planned_path(planned_xyz)
        res = client.move_joints(q, {"speedScale": speed_scale})
        if not res.get("ok"):
            raise RuntimeError(f"move_joints failed ({res.get('code')}): {res.get('message')}")
        last_joints = res["data"]["joints"]
    return last_joints


def _grasp_with_recovery(
    client: AtlasClient,
    target_id: str,
    env: Dict[str, Any],
    planned_xyz: List[List[float]],
) -> Tuple[List[float], float]:
    """
    Close gripper and verify hold via inspectGripper().
    On GRIPPER_SLIP_FAULT or missed grasp, open jaws, re-sense pose, re-center if
    needed, and retry cleanly (per MC-412 / REC-06).
    """
    for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
        close_res = client.close_gripper()
        grip = client.inspect_gripper()["data"]

        if close_res.get("ok") and grip.get("holdingObjectId") == target_id:
            tcp_pose = client.get_end_effector_pose()["data"]
            tcp_pos = tcp_pose["position"]
            tcp_rot = tcp_pose["orientation"]["rotationMatrix"]
            grasp_yaw = math.atan2(-tcp_rot[1][0], -tcp_rot[0][0])
            # Once held, getObjectPose() returns the true noise-free object center.
            held_obj = client.get_object_pose(target_id)["data"]
            grasp_offset = [held_obj["position"][i] - tcp_pos[i] for i in range(3)]
            print(
                f"[atlas-py] Grasped {target_id} on attempt #{attempt} "
                f"(quality={grip.get('graspQuality')}, offset={[round(v * 1000, 1) for v in grasp_offset]} mm)"
            )
            return grasp_offset, grasp_yaw

        code = close_res.get("code", "UNKNOWN")
        print(f"[atlas-py] Grasp attempt #{attempt} failed ({code}): {close_res.get('message')}")

        if attempt == MAX_GRASP_ATTEMPTS:
            raise RuntimeError(f"Failed to grasp {target_id} after {MAX_GRASP_ATTEMPTS} attempts ({code}).")

        client.open_gripper()
        refreshed = client.get_object_pose(target_id)
        if refreshed.get("ok"):
            obj_data = refreshed["data"]
            cur_tcp = client.get_end_effector_pose()["data"]["position"]
            d_err = math.hypot(
                obj_data["position"][0] - cur_tcp[0],
                obj_data["position"][1] - cur_tcp[1],
            )
            if d_err > 0.005 or abs(obj_data["position"][2] - cur_tcp[2]) > 0.005:
                cur_q = client.get_joint_positions()["data"]
                realign_path = plan_joint_path(
                    client,
                    cur_q,
                    obj_data["position"],
                    float(obj_data.get("yaw", 0.0)),
                    env,
                    preferred_margin=0.0,
                    endpoint_margin=0.0,
                    speed_scale=MAX_SPEED,
                )
                _execute_joint_path(client, realign_path, MAX_SPEED, planned_xyz)

    raise RuntimeError("Unreachable grasp recovery exit.")


def _compute_place_pose(
    dest: Dict[str, Any],
    obj_size: List[float],
    grasp_offset: List[float],
    grasp_yaw: float,
) -> Tuple[List[float], float]:
    """
    Compute the exact TCP release pose that places the held object center directly
    over Processing Station B within safe drop height (<= 45 mm).
    """
    dest_pos = dest["position"]
    surface_z = float(dest.get("surfaceZ", dest_pos[2] - 0.5 * obj_size[2]))
    resting_center_z = surface_z + 0.5 * obj_size[2]

    if dest.get("yawTolerance") is not None and dest.get("yaw") is not None:
        place_yaw = float(dest["yaw"])
    else:
        place_yaw = grasp_yaw

    d_yaw = place_yaw - grasp_yaw
    cos_d, sin_d = math.cos(d_yaw), math.sin(d_yaw)
    rot_ox = cos_d * grasp_offset[0] - sin_d * grasp_offset[1]
    rot_oy = sin_d * grasp_offset[0] + cos_d * grasp_offset[1]

    target_obj_z = resting_center_z + RELEASE_HOVER_Z
    tcp_place = [
        dest_pos[0] - rot_ox,
        dest_pos[1] - rot_oy,
        target_obj_z - grasp_offset[2],
    ]
    return tcp_place, place_yaw


def run_mission(client: AtlasClient) -> Dict[str, Any]:
    env = client.scan_environment()["data"]
    state = client.get_robot_state()["data"]

    dest = env["destination"]
    target_id = dest["targetObjectId"]
    obj_res = client.get_object_pose(target_id)
    if not obj_res.get("ok"):
        raise RuntimeError(f"Could not sense target object {target_id}: {obj_res.get('message')}")
    obj = obj_res["data"]

    pick_pos = list(obj["position"])
    obj_size = list(obj.get("size", [0.07, 0.07, 0.08]))
    start_rot = state["endEffectorPose"]["orientation"]["rotationMatrix"]
    start_yaw = math.atan2(-start_rot[1][0], -start_rot[0][0])
    pick_yaw = _wrap_square_grasp_yaw(float(obj.get("yaw", 0.0)), obj_size, start_yaw)

    planned_xyz: List[List[float]] = [list(state["endEffectorPose"]["position"])]
    client.set_planned_path(planned_xyz)

    print(
        f"[atlas-py] Scenario={env['scenarioId']} | Pick {target_id} @ "
        f"{[round(v, 3) for v in pick_pos]} (yaw={pick_yaw:.3f}) -> "
        f"Dest @ {[round(v, 3) for v in dest['position']]} | Obstacles={len(env['obstacles'])}"
    )

    if state["gripper"]["state"] != "open":
        client.open_gripper()

    # 1. Plan & execute swept-collision-checked joint-space approach directly to pick pose
    cur_joints = client.get_joint_positions()["data"]
    pick_path = plan_joint_path(
        client,
        cur_joints,
        pick_pos,
        pick_yaw,
        env,
        preferred_margin=0.005,
        endpoint_margin=0.0,
        speed_scale=MAX_SPEED,
    )
    _execute_joint_path(client, pick_path, MAX_SPEED, planned_xyz)

    # 2. Grasp with GRIPPER_SLIP_FAULT recovery & post-grasp noise offset measurement
    grasp_offset, grasp_yaw = _grasp_with_recovery(client, target_id, env, planned_xyz)

    # 3. Plan & execute time-optimal swept-checked transit directly to compensated release pose
    place_pos, place_yaw = _compute_place_pose(dest, obj_size, grasp_offset, grasp_yaw)
    cur_joints = client.get_joint_positions()["data"]
    transit_path = plan_joint_path(
        client,
        cur_joints,
        place_pos,
        place_yaw,
        env,
        preferred_margin=0.005,
        endpoint_margin=0.0,
        speed_scale=MAX_SPEED,
    )
    _execute_joint_path(client, transit_path, MAX_SPEED, planned_xyz)

    # 4. Release safely within 45 mm drop height (no redundant post-release retract overhead)
    open_res = client.open_gripper()
    if not open_res.get("ok"):
        raise RuntimeError(f"open_gripper failed ({open_res.get('code')}): {open_res.get('message')}")

    status = client.get_mission_status()["data"]
    m = status["metrics"]
    err = status["placementError"]
    print(
        f"[atlas-py] Done: success={status['success']} | simTime={m['simTime']}s | "
        f"path={m['endEffectorPathLength']}m | joint={m['totalJointMovement']}rad | "
        f"cmds={m['commandCount']} | dXY={err['xy'] * 1000:.2f}mm | collisions={m['collisionCount']}"
    )
    return status


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
