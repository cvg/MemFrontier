"""Driver-side scene-memory utilities: per-step keyframe collection and
keyframe-based stuck/floor recovery."""
import json
import os

import numpy as np

from memory.goal_nav import navigate_to_memory_pose


def collect_keyframe(agent) -> None:
    if agent.scene_memory is None:
        return

    fn = getattr(agent, "collect_keyframe", None)

    if callable(fn):
        fn()
        return

    rgb, depth = agent.get_rgbd()   # agents not derived from NavigationAgent
    agent.scene_memory.maybe_add_keyframe(
        rgb, depth, np.linalg.inv(agent.get_cam_extrinsic()))


def recover_from_stuck(agent, scene_memory, stuck_recoveries,
                       task_floor_y=None, floor_tol=None, reset_counter=True):
    """Robot-stuck recovery: navigate back through the last 3 unique keyframes."""
    seen_pos, stuck_kfs = [], []

    for kf_i in range(scene_memory.num_keyframes - 1, -1, -1):
        if (task_floor_y is not None
                and abs(scene_memory.poses[kf_i][2, 3] - task_floor_y) > floor_tol):
            continue

        pos = scene_memory.poses[kf_i][:3, 3]

        if any(np.sum((pos - p) ** 2) < scene_memory._trans_threshold_sq for p in seen_pos):
            continue

        seen_pos.append(pos)
        stuck_kfs.append(kf_i)

        if len(stuck_kfs) == 3:
            break

    print(f"[StuckRecovery] Robot stuck (recovery #{stuck_recoveries + 1}), "
          f"replaying {len(stuck_kfs)} keyframes: {stuck_kfs}.")

    for skf in stuck_kfs:
        navigate_to_memory_pose(agent, scene_memory.poses[skf])

    agent.last_W_T_C2 = np.linalg.inv(agent.get_cam_extrinsic())

    if reset_counter:
        agent.stuck_counter = 0

    entry = {
        "step": agent.navigation_steps,
        "recovery_num": stuck_recoveries + 1,
        "keyframes_visited": stuck_kfs,
    }

    if task_floor_y is not None:
        entry["agent_y"] = float(np.linalg.inv(agent.get_cam_extrinsic())[2, 3])
        entry["task_floor_y"] = float(task_floor_y)

    with open(os.path.join(agent.logs_dir, "stuck_recovery.jsonl"), "a") as srf:
        srf.write(json.dumps(entry) + "\n")

    return stuck_recoveries + 1


def floor_drift_guard(agent, scene_memory, task_floor_y, floor_tol):
    """If the agent drifted off the task floor."""
    cur_y = np.linalg.inv(agent.get_cam_extrinsic())[2, 3]

    if abs(cur_y - task_floor_y) <= floor_tol:
        return

    floor_kf = None

    for kf_i in range(scene_memory.num_keyframes - 1, -1, -1):
        if abs(scene_memory.poses[kf_i][2, 3] - task_floor_y) <= floor_tol:
            floor_kf = kf_i
            break

    if floor_kf is not None:
        print(f"[FloorChange] Y drifted {task_floor_y:.2f} -> {cur_y:.2f}, "
              f"navigating back to kf={floor_kf} (Y={scene_memory.poses[floor_kf][2, 3]:.2f}).")
        navigate_to_memory_pose(agent, scene_memory.poses[floor_kf])

        print("[FloorChange] Spinning 60 deg to look for new frontiers.")

        for _ in range(2):
            agent.rotate()

        agent.emergency_rotation = False
        agent.rotated_degrees = 0
        agent.ft_manager.reset_emergency_rotation()
    else:
        print(f"[FloorChange] Y drifted {task_floor_y:.2f} -> {cur_y:.2f}, "
              f"no floor-level keyframe available.")

    with open(os.path.join(agent.logs_dir, "floor_change.jsonl"), "a") as fcf:
        fcf.write(json.dumps({
            "step": agent.navigation_steps,
            "task_floor_y": float(task_floor_y),
            "detected_y": float(cur_y),
            "recovery_kf": floor_kf,
            "recovery_kf_y": float(scene_memory.poses[floor_kf][2, 3]) if floor_kf is not None else None,
            "post_y": float(np.linalg.inv(agent.get_cam_extrinsic())[2, 3]) if floor_kf is not None else None,
        }) + "\n")
