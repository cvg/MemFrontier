import os
from dataclasses import replace

import cv2
import numpy as np

from memory.goal_nav import (
    MemoryNavConfig, MemoryGoal, arrival_gate, nav_cfg_from_config,
    navigate_to_memory_goal,
)
from vlm.utils import detect_target_object, verify_image_goal


def _nav_cfg_from(fn_config) -> MemoryNavConfig:
    """goal_nav config for this run."""
    return nav_cfg_from_config(fn_config)


def _agent_pose(agent):
    W_T_C = np.linalg.inv(agent.get_cam_extrinsic())
    return W_T_C, W_T_C[:2, 3].copy(), float(W_T_C[2, 3])

# Visualisation
def _save_termination_frame(habitat_agent, filename):

    if not getattr(habitat_agent, "save_images", False):
        return
    term_rgb, _ = habitat_agent.get_rgbd()
    term_dir = habitat_agent.termination_dir
    os.makedirs(term_dir, exist_ok=True)
    cv2.imwrite(
        os.path.join(term_dir, filename),
        cv2.cvtColor(term_rgb, cv2.COLOR_RGB2BGR),
    )

# Visualisation
def make_memory_recall_frame(shape, goal, target, lines):
    h, w = shape[:2]
    f = np.zeros((h, w, 3), np.uint8)
    img = goal.image

    if img is not None:
        img = img.copy()

        if goal.mask_raw is not None and goal.mask_raw.shape == img.shape[:2]:
            ov = img.copy()
            ov[goal.mask_raw > 0] = [0, 255, 0]
            img = cv2.addWeighted(img, 0.55, ov, 0.45, 0)

        ih, iw = img.shape[:2]
        sc = min(max(h - 60 - 38 * len(lines), 1) / ih, (w * 0.7) / iw)
        img_r = cv2.resize(img, (max(1, int(iw * sc)), max(1, int(ih * sc))))
        y0 = 40 + 38 * len(lines)
        x0 = (w - img_r.shape[1]) // 2
        f[y0:y0 + img_r.shape[0], x0:x0 + img_r.shape[1]] = cv2.cvtColor(img_r, cv2.COLOR_RGB2BGR)

    for i, line in enumerate(lines):
        cv2.putText(f, line, (40, 44 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                    (255, 0, 255), 2, cv2.LINE_AA)

    return f

# Visualisation
def _video_recall(agent, goal, target, cfg, gi, n_try, d0):

    frames = getattr(agent, "video_frames", None)

    if cfg.video_recall_frames and isinstance(frames, list) and frames:
        lines = [f"MEMORY RECALL: '{target}'",
                 f"instance {goal.instance_id} (kf #{goal.keyframe_idx}, conf {goal.confidence:.2f}, "
                 f"{len(goal.source_keyframes)} view(s), {d0:.1f} m away)  [{gi + 1}/{n_try}]",
                 "driving to the remembered object..."]

        try:
            card = make_memory_recall_frame(frames[-1].shape, goal, target, lines)
            frames.extend([card] * cfg.video_recall_hold)
        except Exception as e:
            print(f"[SceneMemory] recall frame failed: {e}")

    if callable(getattr(agent, "set_memory_goal_viz", None)):
        agent.set_memory_goal_viz(goal, target, status=f"{d0:.2f} m away, starting drive")


def _video_outcome(agent, cfg, text, hold=12):
    """Hold the current dashboard frame with an outcome caption."""
    frames = getattr(agent, "video_frames", None)

    if not (cfg.video_recall_frames and isinstance(frames, list) and frames):
        return

    try:
        card = frames[-1].copy()
        cv2.rectangle(card, (0, 0), (card.shape[1], 52), (0, 0, 0), -1)
        cv2.putText(card, text, (40, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                    (255, 0, 255), 2, cv2.LINE_AA)
        frames.extend([card] * hold)
    except Exception as e:
        print(f"[SceneMemory] outcome frame failed: {e}")


def _clear_viz(agent):
    if callable(getattr(agent, "clear_memory_goal_viz", None)):
        agent.clear_memory_goal_viz()


def _mark_hit(agent, keyframe_idx):
    """Highlight the retrieved keyframe on the video map."""
    if callable(getattr(agent, "mark_memory_hit", None)):
        agent.mark_memory_hit(keyframe_idx)


def _post_nav_vlm_verify(agent, query_text, task_type, goal_image, post_nav_verify_vlm,
                         goal=None):
    """Arrival verification once the visibility gate has passed."""
    rgb_now, _ = agent.get_rgbd()

    if goal is not None and callable(getattr(agent, "verify_target_at_goal", None)):
        frames = list(getattr(agent, "memory_approach_frames", None) or []) + [rgb_now]

        try:
            prob, _reason = agent.verify_target_at_goal(
                frames, vlm_model=post_nav_verify_vlm, tag="memory_postnav")
        except Exception as e:
            if "banned" in str(e).lower():
                raise

            print(f"[SceneMemory] Post-nav verify error: {e}")
            prob = None

        prob = float(prob) if prob is not None else 0.0

        return prob, prob >= agent.termination_threshold

    if getattr(agent, "save_images", False) and getattr(agent, "termination_dir", None):
        try:
            os.makedirs(agent.termination_dir, exist_ok=True)
            cv2.imwrite(os.path.join(agent.termination_dir,
                                     f"memory_postnav_step_{agent.navigation_steps}.png"),
                        cv2.cvtColor(rgb_now, cv2.COLOR_RGB2BGR))
        except Exception as e:
            print(f"[SceneMemory] Post-nav frame save failed: {e}")

    try:
        if task_type == "image" and goal_image is not None:
            ok, resp, _ = verify_image_goal(
                rgb_current=rgb_now, rgb_goal=goal_image, vlm_model=post_nav_verify_vlm)
        else:
            ok, resp, _ = detect_target_object(
                rgb=rgb_now, target_object=query_text, vlm_model=post_nav_verify_vlm,
                is_description=(task_type == "description"))

        prob = float(resp.get("probability", 0.0)) if ok else 0.0
    except Exception as e:
        print(f"[SceneMemory] Post-nav verify error: {e}")
        prob = 0.0

    return prob, prob >= agent.termination_threshold


def _drive_to_pose(agent, pose, cfg, tag, label=""):
    """Drive to a stored camera pose."""

    xy = np.asarray(pose[:2, 3], dtype=np.float64)
    z = float(pose[2, 3])
    _, cam_xy, _ = _agent_pose(agent)
    print(f"{tag}    driving to {label or 'pose'} ({np.linalg.norm(xy - cam_xy):.1f} m away)")
    
    synth = MemoryGoal(cloud=np.array([[xy[0], xy[1], z]]), center=np.array([xy[0], xy[1], z]),
                       keyframe_idx=-1, pose=pose, instance_id=-1)
    cfg2 = replace(cfg, stop_radius=0.3,
                   max_nav_steps=min(int(cfg.max_nav_steps), 150),
                   opportunistic_radius=0.0, accumulate_visible=False)
    status, dinfo = navigate_to_memory_goal(agent, synth, cfg2, approach_only=True)
    fwd = np.asarray(pose[:2, 2], dtype=np.float64)

    if np.linalg.norm(fwd) > 1e-6:
        agent.face_xy(xy + fwd / np.linalg.norm(fwd))      # look the way the keyframe looked

    return status, {"drive_status": status, "steps": dinfo.get("steps")}


def _navigate_memory_goals(agent, goals, cfg, tag="[SceneMemory]", verify_fn=None,
                           target_label="", skip_gate=False):
    """Try instance goals nearest first"""
    attempts = []
    n_try = min(len(goals), cfg.max_goal_switches + 1)
    by_id = {int(g.instance_id): g for g in goals}
    rejected: set = set()   # instances the VLM rejected at arrival
    resumed: set = set()    # already resumed once after an opportunistic rejection
    gi = 0

    while gi < n_try:
        goal = goals[gi]

        if int(goal.instance_id) in rejected:
            gi += 1
            continue

        _, cam_xy, _ = _agent_pose(agent)
        _, d0 = goal.closest_point(cam_xy)
        print(f"{tag} -> instance {goal.instance_id} (kf #{goal.keyframe_idx}, "
              f"{len(goal.source_keyframes)} view(s), conf {goal.confidence:.2f}, "
              f"{d0:.2f} m away) [{gi + 1}/{n_try}]")
        _video_recall(agent, goal, target_label, cfg, gi, n_try, d0)
        others = [g for g in goals
                  if g.instance_id != goal.instance_id and int(g.instance_id) not in rejected]
        agent.memory_approach_frames = []   # verification frames

        if d0 <= cfg.stop_radius:
            if skip_gate:
                status = "arrived"
                info = {"steps": 0, "retargets": 0, "min_dist": round(d0, 3), "stop": status,
                        "arrival_dist": round(d0, 3), "at_start": True}
            else:
                gate = arrival_gate(agent, goal, cfg, log=print)
                status = "arrived_visible" if gate["visible"] else "arrived_not_visible"
                info = {"steps": 0, "retargets": 0, "min_dist": round(d0, 3), "stop": status,
                        "gate": gate, "arrival_dist": round(d0, 3), "at_start": True}
        else:
            status, info = navigate_to_memory_goal(agent, goal, cfg, others=others,
                                                   approach_only=skip_gate)

        accepted_goal = goal
        opportunistic = status == "opportunistic_stop"

        if opportunistic:
            accepted_goal = by_id[int(info["opportunistic_instance"])]
            status = "arrived_visible"
            _mark_hit(agent, accepted_goal.keyframe_idx)
            print(f"{tag}    passed instance {accepted_goal.instance_id} (kf #{accepted_goal.keyframe_idx}) "
                  f"{info.get('arrival_dist')} m away and in view on the way to instance "
                  f"{goal.instance_id} — stopping there")

        rec = {"instance_id": goal.instance_id, "keyframe_idx": goal.keyframe_idx,
               "start_dist": round(d0, 3), "status": status, **info}

        if opportunistic:
            rec["stopped_at_instance"] = int(accepted_goal.instance_id)

        attempts.append(rec)
        print(f"{tag}    drive result: {status} (steps {info.get('steps')}, "
              f"min dist {info.get('min_dist')}, gate {info.get('gate', {}).get('fraction')})")

        if status == "episode_over":
            _clear_viz(agent)
            return status, attempts, None

        if (status == "stuck" and info.get("reason") == "no_displacement"
                and (info.get("steps") or 0) <= cfg.stuck_window):
            # Did not move at all from the start pose
            print(f"{tag}    no displacement from the start pose — robot wedged, "
                  f"skipping remaining instances")
            _clear_viz(agent)
            return status, attempts, None

        if status == "arrived":
            # Remembered mask's position is the stop.
            agent.face_xy(goal.center[:2])
            status = rec["status"] = "arrived_visible"
            print(f"{tag}    arrived at the remembered '{target_label}' mask -- stopping here")

        if status != "arrived_visible":
            _video_outcome(agent, cfg, f"instance {goal.instance_id}: {status} -> next")
            gi += 1
            continue

        # Arrival verification of the instance the agent stopped at.
        reject_reason = None

        if verify_fn is not None:
            prob, ok = verify_fn(accepted_goal)
            rec["post_nav_vlm_conf"] = round(prob, 3)
            rec["post_nav_vlm_detected"] = bool(ok)

            if not ok:
                reject_reason = f"visible by geometry but VLM rejects (prob {prob:.2f})"

        if reject_reason is not None:
            rejected.add(int(accepted_goal.instance_id))
            print(f"{tag}    {reject_reason} — "
                  + ("resuming the interrupted drive" if opportunistic and goal.instance_id not in resumed
                     else "trying next instance"))
            _video_outcome(agent, cfg, f"instance {accepted_goal.instance_id}: in view but rejected -> next")

            if opportunistic and goal.instance_id not in resumed:
                resumed.add(goal.instance_id)
                continue

            gi += 1
            continue

        # Stop where the verification passed
        if callable(getattr(agent, "update_memory_goal_status", None)):
            agent.update_memory_goal_status("CONFIRMED — stopping")

        _video_outcome(agent, cfg, f"MEMORY GOAL CONFIRMED: instance {accepted_goal.instance_id} — stop", hold=18)
        _clear_viz(agent)

        return "accepted", attempts, accepted_goal

    _video_outcome(agent, cfg, "no memory instance confirmed -> exploring")
    _clear_viz(agent)

    return (attempts[-1]["status"] if attempts else "no_candidates"), attempts, None


def _query_scene_memory_at_transition(
    scene_memory, habitat_agent, query_text, target, task_type,
    goal_image, save_path, fn_config, use_frontier_memory,
    post_nav_verify_vlm=None, seed_on_stale_hit=False, max_frontier_seeds=None,
):
    """Query scene memory at a subtask transition."""
    cfg = _nav_cfg_from(fn_config)
    _, agent_xy, agent_y = _agent_pose(habitat_agent)
    cam_intrinsic = habitat_agent.cam_intrinsic.intrinsic_matrix
    memory_dir = str(save_path / "memory")

    try:
        goals, qinfo = scene_memory.query_goal_candidates(
            target=query_text,
            agent_floor_y=agent_y,
            agent_xy=agent_xy,
            cam_intrinsic=cam_intrinsic,
            nav_cfg=cfg,
            save_dir=memory_dir,
            is_description=task_type == "description",
            goal_image=goal_image,
            segmentation_model=fn_config.get("segmentation_source", "sam3"),
            object_category=target,
        )
    except Exception as e:
        print(f"[SceneMemory] query_goal_candidates failed for '{target}', skipping memory: {e}")
        return {"used": False, "num_keyframes": scene_memory.num_keyframes}, False

    top = goals[0] if goals else None
    memory_info = {
        "used": bool(goals),
        "num_keyframes": scene_memory.num_keyframes,
        "keyframe_idx": int(top.keyframe_idx) if top else None,
        "vlm_detected": top.vlm_result.get("detected") if top else None,
        "vlm_confidence": top.vlm_result.get("confidence") if top else None,
        "top1_siglip_score": qinfo.get("top1_siglip_score"),
        "has_sam3_mask": bool(goals),
        "has_centroid": bool(goals),
        "candidates": qinfo.get("vlm_candidates"),
        "n_instances": len(goals),
        "instances": qinfo.get("instances"),
        "views": qinfo.get("views"),
        "goal_nav_cfg": {"stop_radius": cfg.stop_radius,
                         "min_visible_fraction": cfg.min_visible_fraction},
    }
    memory_stop_next = False

    def _verify(goal):
        return _post_nav_vlm_verify(habitat_agent, query_text, task_type,
                                    goal_image, post_nav_verify_vlm, goal=goal)

    if goals:
        print(f"[SceneMemory] Memory hit for '{target}': {len(goals)} instance(s), "
              f"nearest kf #{top.keyframe_idx} at {top.closest_point(agent_xy)[1]:.2f} m")

        status, attempts, accepted = _navigate_memory_goals(
            habitat_agent, goals, cfg, verify_fn=_verify, target_label=target)
        memory_info["goal_nav"] = {"status": status, "attempts": attempts}
        memory_info["nav_status"] = status
        memory_info["nav_arrived"] = status == "accepted"
        last = attempts[-1] if attempts else {}
        memory_info["post_nav_vlm_conf"] = last.get("post_nav_vlm_conf")
        memory_info["post_nav_vlm_detected"] = last.get("post_nav_vlm_detected")
        memory_info["visible_fraction"] = (last.get("gate") or {}).get("fraction")
        memory_info["memory_nav_steps"] = int(sum(a.get("steps", 0) or 0 for a in attempts))

        if status == "accepted":
            memory_info["keyframe_idx"] = int(accepted.keyframe_idx)
            memory_info["accepted_instance"] = accepted.summary()
            _save_termination_frame(habitat_agent, "termination_memory.png")
            memory_stop_next = True
            print(f"[SceneMemory] Instance {accepted.instance_id} confirmed in view — stopping.")
        else:
            print(f"[SceneMemory] No instance confirmed ({status}) after {len(attempts)} "
                  f"attempt(s) — continuing exploration.")
            memory_info["stale_hit"] = True

            if seed_on_stale_hit:
                # Stale hit: the remembered instance is gone, so the remaining
                # prior is where the object could be; seed as for a miss.
                _seed_frontiers_on_miss(scene_memory, habitat_agent, query_text, target,
                                        task_type, save_path, use_frontier_memory, memory_info,
                                        goal_image=goal_image, reason="stale hit",
                                        max_seeds=max_frontier_seeds)
    else:
        _seed_frontiers_on_miss(scene_memory, habitat_agent, query_text, target,
                                task_type, save_path, use_frontier_memory, memory_info,
                                goal_image=goal_image, max_seeds=max_frontier_seeds)

    return memory_info, memory_stop_next


def _seed_frontiers_on_miss(scene_memory, habitat_agent, query_text, target, task_type,
                            save_path, use_frontier_memory, memory_info, goal_image=None,
                            reason="miss", max_seeds=None):
    """Seed frontiers from memory when the object is not found in memory."""
    if not use_frontier_memory:
        return

    n_ft_entries = sum(
        1 for fi, t in enumerate(scene_memory.types)
        if t == "frontier" and fi not in scene_memory._pruned_indices
    )
    print(f"[SceneMemory] Keyframe query {reason} for '{target}'. "
          f"Querying {n_ft_entries} stored frontier entries...")

    if n_ft_entries > 0:
        ft_query_dir = str(save_path / "memory_frontier")

        try:
            _fm = getattr(habitat_agent, "ft_manager", None)
            _visited = ([p[:3, 3] for p in _fm.robot_poses.values()]
                        if _fm is not None and getattr(_fm, "robot_poses", None) else None)
            ft_results = scene_memory.query_frontier_entries(
                target=query_text,
                save_dir=ft_query_dir,
                is_description=task_type == "description",
                visited_positions=_visited,          # robot-pose history carried across subtasks
                visited_radius=float(getattr(_fm, "v_tras_thre", 0.5)) if _fm is not None else 0.5,
                goal_image=goal_image if task_type == "image" else None,
            )
        except Exception as fqe:
            print(f"[SceneMemory] query_frontier_entries failed: {fqe}")
            ft_results = []

        if ft_results and max_seeds is not None and len(ft_results) > int(max_seeds):
            # results are best-first (vlm_prob x norm_gain), so keep the head
            print(f"[SceneMemory] {len(ft_results)} frontier(s) passed threshold; "
                  f"capping at max_frontier_seeds={int(max_seeds)}")
            ft_results = ft_results[:int(max_seeds)]

        if ft_results:
            print(f"[SceneMemory] Seeding {len(ft_results)} frontier(s) "
                  f"into ft_manager for '{target}':")

            for ri, r in enumerate(ft_results):
                print(f"  {ri+1}. vlm_prob={r['vlm_prob']:.2f} "
                      f"gain={r['gain']:.2f} "
                      f"| {r['description'][:70]}")

            n_seeded = habitat_agent.seed_frontiers_from_memory(ft_results)
            memory_info["frontier_seeds"] = n_seeded
            memory_info["frontier_seed_probs"] = [
                round(r["vlm_prob"], 3) for r in ft_results
            ]
            memory_info["frontier_seed_descs"] = [
                r["description"][:80] for r in ft_results
            ]
        else:
            print(f"[SceneMemory] No frontier entries passed threshold for '{target}'.")
            memory_info["frontier_seeds"] = 0
    else:
        print(f"[SceneMemory] No frontier entries in memory yet.")
        memory_info["frontier_seeds"] = 0


def _run_memory_fallback(
    scene_memory, habitat_agent, query_text, target, task_type,
    goal_image, save_path, fn_config, fb_prefix,
):
    """End-of-task memory fallback (max_steps / no_frontiers / robot_stuck)."""
    print(f"[MemoryFallback] {fb_prefix} for '{target}', querying memory...")
    
    cfg = _nav_cfg_from(fn_config).for_fallback()
    _, agent_xy, agent_y = _agent_pose(habitat_agent)
    cam_intrinsic = habitat_agent.cam_intrinsic.intrinsic_matrix
    mem_fb_dir = str(save_path / "memory_fallback")
    seg_model = fn_config.get("segmentation_source", "sam3")
    common = dict(
        target=query_text, agent_floor_y=agent_y, agent_xy=agent_xy,
        cam_intrinsic=cam_intrinsic, nav_cfg=cfg,
        is_description=task_type == "description", goal_image=goal_image,
        segmentation_model=seg_model, object_category=target,
    )

    def _query(require_vlm, save_dir):
        try:
            goals, _ = scene_memory.query_goal_candidates(
                save_dir=save_dir, require_vlm=require_vlm, **common)
            return goals
        except Exception as e:
            print(f"[MemoryFallback] memory query ({'VLM' if require_vlm else 'no VLM'}) failed: {e}")
            return []

    # Pass 1: same query as the subtask transition (VLM-reranked keyframes -> SAM3).
    source = "vlm"
    goals = _query(True, mem_fb_dir)

    if not goals:
        # Pass 2: no VLM hit -> SAM3 on every retrieved keyframe, no VLM filter
        print(f"[MemoryFallback] no VLM-confirmed instance -- SAM3 on all SigLIP2 top-{scene_memory.top_k} keyframes")
        source = "siglip_sam3"
        goals = _query(False, os.path.join(mem_fb_dir, "siglip_sam3"))

    last_reason = fb_prefix

    if goals:
        print(f"[MemoryFallback] {len(goals)} instance(s) from {source}; driving nearest first "
              f"(up to {cfg.max_nav_steps} steps each, stuck only if < {cfg.stuck_threshold} m "
              f"over {cfg.stuck_window} steps, no arrival gate).")
        status, attempts, accepted = _navigate_memory_goals(
            habitat_agent, goals, cfg, tag="[MemoryFallback]", target_label=target,
            skip_gate=True)
        scene_memory.log_event(
            "memory_fallback_goal_nav", reason=fb_prefix, target=target, source=source,
            status=status, attempts=attempts)
        suffix = "memory_fallback"

        if status == "accepted":
            last_reason = f"{fb_prefix}_{suffix}"
        elif any(a.get("status") == "arrived_not_visible" for a in attempts):
            last_reason = f"{fb_prefix}_{suffix}_unverified"
            print("[MemoryFallback] Arrived but could not confirm the object — "
                  "claiming an unverified fallback stop.")
        else:
            print(f"[MemoryFallback] Navigation {status} before reaching any "
                  "remembered instance — falling back to the top SigLIP2 keyframe pose.")
            last_reason = _siglip_pose_last_resort(
                scene_memory, habitat_agent, query_text, target, goal_image, agent_y, fb_prefix,
                cfg=cfg)
    else:
        # Last pass: stop at the top-1 SigLIP2 keyframe's pose.
        last_reason = _siglip_pose_last_resort(
            scene_memory, habitat_agent, query_text, target, goal_image, agent_y, fb_prefix,
            cfg=cfg)

    if last_reason != fb_prefix:
        _save_termination_frame(habitat_agent, "termination_memory_fallback.png")

    return last_reason


def _siglip_pose_last_resort(scene_memory, habitat_agent, query_text, target, goal_image,
                             agent_y, fb_prefix, cfg):
    """Last pass helper."""
    siglip_indices, siglip_scores, _ = scene_memory.query_siglip(
        target=query_text, floor_y=agent_y, query_image=goal_image, top_k=1)
    scene_memory.log_event(
        "memory_fallback_siglip", reason=fb_prefix, target=target,
        indices=[int(i) for i in siglip_indices],
        scores=[float(s) for s in siglip_scores])

    if not siglip_indices:
        print(f"[MemoryFallback] No keyframes available for '{target}'.")
        return fb_prefix

    kf = int(siglip_indices[0])
    _mark_hit(habitat_agent, kf)
    pose = np.asarray(scene_memory.poses[kf], dtype=np.float64)
    status, dinfo = _drive_to_pose(habitat_agent, pose, cfg, "[MemoryFallback]",
                                   label=f"top SigLIP2 keyframe #{kf}'s pose")

    if status not in ("arrived",):
        print(f"[MemoryFallback] drive to keyframe #{kf}'s pose ended with {status}")

    scene_memory.log_event("memory_fallback_siglip_stop", reason=fb_prefix, target=target,
                           keyframe=kf, drive=dinfo)

    return f"{fb_prefix}_siglip_fallback"
