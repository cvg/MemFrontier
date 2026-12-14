import argparse
import csv
import gc
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

import cv2
import habitat
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.memory_transition import _query_scene_memory_at_transition, _run_memory_fallback
from memory.utils import collect_keyframe, floor_drift_guard, recover_from_stuck
from nav.pointnav_agent import PointnavAgent
from utils.config_utils import DATA_PATH, goat_bench_config
from utils.frontier_utils import read_config_yaml
from utils.image_goal_utils import load_goal_image
from utils.seed_utils import seed_everything
from vlm.models import VLMModel

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"


def write_metrics(metrics, path="objnav_hm3d.csv"):
    with open(path, mode="w", newline="") as csv_file:
        fieldnames = list(dict.fromkeys(k for row in metrics for k in row.keys()))
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(metrics)


def _make_habitat_config(scene, goat_split, eval_episodes):
    """Return the habitat config for a GOAT-Bench scene."""
    return goat_bench_config(scene=scene, goat_split=goat_split, episodes=eval_episodes)


def _load_subtask_info(t_idx, ep_tasks, episode, scene, goat_split):
    """Load target, task_type, lang_desc, goal_image and image_info for a subtask."""

    target = ep_tasks[t_idx][0]
    task_type = ep_tasks[t_idx][1]
    lang_desc = None
    goal_image = None
    image_info = None

    if task_type == "description":
        lang_desc = episode.goals[t_idx][0]["lang_desc"]
    elif task_type == "image":
        image_idx = ep_tasks[t_idx][3] if len(ep_tasks[t_idx]) > 3 else 0
        object_id = episode.goals[t_idx][0].get("object_id", ep_tasks[t_idx][2])
        goal_image = load_goal_image(
            scene_id=scene, object_id=object_id,
            image_idx=image_idx, goat_split=goat_split,
        )

        if goal_image is not None:
            print(f"[ImageGoal] Loaded goal image for subtask {t_idx} ({target}), shape={goal_image.shape}")
        else:
            raise FileNotFoundError(
                f"[ImageGoal] Missing cached goal image for subtask {t_idx} ({target}). "
                f"Run: python -m utils.image_goal_utils --goat-split {goat_split}"
            )
        
        image_info = {
            "object_id": object_id,
            "instance_id": ep_tasks[t_idx][2],
            "image_idx": image_idx,
            "goal_image_loaded": goal_image is not None,
            "goal_image_shape": list(goal_image.shape) if goal_image is not None else None,
        }

    return target, task_type, lang_desc, goal_image, image_info


def _write_episode_summary(ep_dir, episode_idx, scene, ep_tasks, evaluation_metrics, ep_rows):
    """Print a summary banner."""

    n_tasks = len(ep_rows)
    n_success = sum(1 for r in ep_rows if float(r.get("success", 0.0)) >= 1.0)
    mean_spl = (
        sum(float(r.get("spl", 0.0)) for r in ep_rows) / n_tasks
        if n_tasks > 0 else 0.0
    )
    finite_dtgs = [
        float(r["distance_to_goal"]) for r in ep_rows
        if r.get("distance_to_goal") not in (None, float("inf"))
        and float(r["distance_to_goal"]) < float("inf")
    ]
    mean_dtg = sum(finite_dtgs) / len(finite_dtgs) if finite_dtgs else float("inf")
    n_mem = sum(1 for r in ep_rows if r.get("memory_used"))

    # Aggregate FrontierNet detector stats
    tot_calls = tot_detected = tot_empty = 0

    for si_row in range(n_tasks):
        task_name = ep_tasks[si_row][0].replace(" ", "_")
        for sub in ("success", "failure"):
            sub_dir = ep_dir / sub
            if not sub_dir.exists():
                continue
            for cand in sub_dir.glob(f"task-{si_row}-{task_name}*"):
                rjson = cand / "result.json"
                if not rjson.exists():
                    continue
                try:
                    with open(rjson, "r") as rf:
                        rdata = json.load(rf)
                    fd = (rdata.get("diagnostics") or {}).get("frontier_detector") or {}
                    tot_calls += int(fd.get("detector_calls", 0))
                    tot_detected += int(fd.get("detected", 0))
                    tot_empty += int(fd.get("empty_calls", 0))
                except Exception:
                    pass

    empty_rate = (tot_empty / tot_calls) if tot_calls > 0 else 0.0
    dtg_str = f"{mean_dtg:.2f}m" if mean_dtg != float("inf") else "inf"
    bw = 72
    print("\n".join([
        "#" * bw,
        f" EPISODE {episode_idx} SUMMARY | scene {scene}",
        f" tasks={n_tasks}  successes={n_success} "
        f"({n_success / n_tasks:.0%})  "
        f"mean_spl={mean_spl:.2f}  mean_dtg={dtg_str}",
        f" memory_hits={n_mem}/{n_tasks}  "
        f"frontiers: detector_calls={tot_calls} detected={tot_detected} "
        f"empty_rate={empty_rate:.0%}",
        "#" * bw,
    ]), flush=True)

    ep_summary = {
        "episode": episode_idx,
        "scene": scene,
        "num_tasks": n_tasks,
        "num_success": n_success,
        "success_rate": n_success / n_tasks if n_tasks > 0 else 0.0,
        "mean_spl": mean_spl,
        "mean_dtg": mean_dtg if mean_dtg != float("inf") else None,
        "memory_hits": n_mem,
        "frontier_detector_totals": {
            "detector_calls": tot_calls,
            "detected": tot_detected,
            "empty_calls": tot_empty,
            "empty_rate": round(empty_rate, 3),
        },
        "per_task": [
            {
                "subtask": r.get("subtask"),
                "target": r.get("target"),
                "type": r.get("type"),
                "success": r.get("success"),
                "spl": r.get("spl"),
                "distance_to_goal": r.get("distance_to_goal"),
                "termination_reason": r.get("termination_reason"),
                "memory_used": r.get("memory_used"),
            }
            for r in ep_rows
        ],
    }
    with open(ep_dir / "episode_summary.json", "w") as esf:
        json.dump(ep_summary, esf, indent=2)


def _write_prelim_result(path, episode_idx, t_idx, ep_tasks, episode, dtg,
                         last_reason, diagnostics, mem_info, img_info):
    """Write a subtask's preliminary result.json."""

    prelim = {
        "episode": episode_idx,
        "subtask": t_idx,
        "target": ep_tasks[t_idx][0],
        "type": ep_tasks[t_idx][1],
        "lang_desc": episode.goals[t_idx][0].get("lang_desc") if ep_tasks[t_idx][1] == "description" else None,
        "success": None,
        "spl": None,
        "distance_to_goal": dtg,
        "termination_reason": last_reason,
        "diagnostics": diagnostics,
    }

    if mem_info is not None:
        prelim["memory"] = mem_info

    if img_info is not None:
        prelim["image_goal"] = img_info
    with open(path / "result.json", "w") as rf:
        json.dump(prelim, rf)


def _finalize_goat_subtasks(ep_dir, episode_idx, ep_tasks, episode, metrics,
                            subtask_dtg, subtask_reason, subtask_memory_info,
                            subtask_image_info, last_reason, evaluation_metrics):

    m_success = metrics.get("success") or {}
    m_spl = metrics.get("spl") or {}
    subtask_success = m_success.get("subtask_success", [])
    subtask_spl = m_spl.get("spl_by_subtask", [])

    evaluation_metrics = [m for m in evaluation_metrics if m.get("episode") != episode_idx]

    for si, task_info in enumerate(ep_tasks):
        si_success = float(subtask_success[si]) if si < len(subtask_success) else 0.0
        si_spl = float(subtask_spl[si]) if si < len(subtask_spl) else 0.0
        si_dtg = subtask_dtg.get(si, float("inf"))
        is_last = si == len(ep_tasks) - 1

        if si_success:
            si_reason = "success"
        else:
            si_reason = subtask_reason.get(si, last_reason if is_last else "unknown")
        si_lang_desc = episode.goals[si][0].get("lang_desc") if task_info[1] == "description" else None
        mem_info = subtask_memory_info.get(si)
        img_info = subtask_image_info.get(si)
        row = {
            "episode": episode_idx,
            "subtask": si,
            "target": task_info[0],
            "type": task_info[1],
            "lang_desc": si_lang_desc,
            "success": si_success,
            "spl": si_spl,
            "distance_to_goal": si_dtg,
            "termination_reason": si_reason,
            "memory_used": bool(mem_info.get("used", False)) if mem_info else False,
        }

        if img_info is not None:
            row["image_object_id"] = img_info.get("object_id", "")
            row["image_instance_id"] = img_info.get("instance_id", "")
            row["image_idx"] = img_info.get("image_idx", -1)
            row["goal_image_loaded"] = img_info.get("goal_image_loaded", False)
        evaluation_metrics.append(row)

        task_name = task_info[0].replace(" ", "_")
        task_dir = ep_dir / f"task-{si}-{task_name}"
        if not task_dir.exists():
            continue
        
        prior_diagnostics = None
        prior_result_path = task_dir / "result.json"
        if prior_result_path.exists():
            try:
                with open(prior_result_path, "r") as pf:
                    prior_diagnostics = json.load(pf).get("diagnostics")

            except Exception:
                prior_diagnostics = None

        result_record = {
            "success": si_success, "spl": si_spl,
            "distance_to_goal": si_dtg, "target": task_info[0],
            "type": task_info[1], "lang_desc": si_lang_desc,
            "termination_reason": si_reason,
        }

        if mem_info is not None:
            result_record["memory"] = mem_info
        if img_info is not None:
            result_record["image_goal"] = img_info
        if prior_diagnostics is not None:
            result_record["diagnostics"] = prior_diagnostics
        with open(task_dir / "result.json", "w") as rf:
            json.dump(result_record, rf)
        if si_success:
            new_task_dir = ep_dir / "success" / f"task-{si}-{task_name}"
        else:
            new_task_dir = ep_dir / "failure" / f"task-{si}-{task_name}-{si_reason}"
        new_task_dir.parent.mkdir(parents=True, exist_ok=True)
        if new_task_dir.exists():
            shutil.rmtree(new_task_dir)
        os.rename(task_dir, new_task_dir)

    return evaluation_metrics


class _EpisodeVideo:

    FLUSH_EVERY = 25  # frames kept in the agent's list before a mid-subtask flush

    def __init__(self, ep_dir, fps=15):
        self.path = str(ep_dir / "episode.mp4")
        self.fps = fps
        self.writer = None
        self.size = None
        self.last_frame = None
        self.n_frames = 0

    def write(self, frames, keep_last=0):
        """Writes frames."""

        n = len(frames) - keep_last

        if n <= 0:
            return
        
        for frame in frames[:n]:
            self.last_frame = frame

            if self.writer is None:
                h, w = frame.shape[:2]
                self.size = (w, h)
                self.writer = cv2.VideoWriter(
                    self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
                
            if (frame.shape[1], frame.shape[0]) != self.size:
                frame = cv2.resize(frame, self.size)
            self.writer.write(frame)
        del frames[:n]
        self.n_frames += n

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def get_args():
    p = argparse.ArgumentParser(description="Evaluate on GOAT-Bench (habitat).")

    # Run setup
    run = p.add_argument_group("run")
    run.add_argument("--nickname", type=str, required=True,
                     help="Nickname for the benchmark run")
    run.add_argument("--config", type=str, default="config/habitat/goat-bench.yaml",
                     help="FrontierNet configuration file")
    run.add_argument("--goat-split", type=str, default="val_seen",
                     choices=["val_seen", "val_seen_synonyms", "val_unseen"],
                     help="GOAT-Bench split")
    run.add_argument("--max_steps", "--max-steps", type=int, default=500,
                     help="Maximum navigation steps per subtask")
    run.add_argument("--unet_weight", type=Path, default=Path("model_weights/rgbd_11cls.pth"),
                     help="Path to UNet model weights")
    run.add_argument("--log_level", "-ll", type=int, default=20,
                     help="Logging level (0=notset, 10=debug, 20=info...)")

    # Scene / episode selection
    sel = p.add_argument_group("scene / episode selection")
    sel.add_argument("--split", type=int, default=(1, 1), nargs=2,
                     help="Split index and total: #subset_index #total_subsets")
    sel.add_argument("--max_scenes", "--max-scenes", type=int, default=-1,
                     help="Cap the number of scenes to evaluate (-1 = all)")
    sel.add_argument("--scene", type=str, default=None,
                     help="Run on specific scene(s) by name, comma-separated "
                          "(overrides --split and --max_scenes)")
    sel.add_argument("--eval_episodes", "--eval-episodes", type=int, default=-1,
                     help="Number of episodes to evaluate per scene (-1 = all)")
    sel.add_argument("--episodes", type=str, default=None,
                     help="Run only these episode indices (comma-separated, e.g. '9' or '2,5')")

    # Output
    out = p.add_argument_group("output")
    out.add_argument("--output-path", type=str, required=True,
                     help="Root directory; the run is written to "
                          "<output-path>/<nickname>_<seg>_<prob>_<det><suffix>/")
    out.add_argument("--save-images", "--save_images", dest="save_images",
                     action="store_true", default=False,
                     help="Save the per-step debug images, memory keyframes and "
                          "navigation state dumps.")

    # Scene memory
    mem = p.add_argument_group("scene memory")
    mem.add_argument("--no-memory", action="store_true",
                     help="Ablation: disable scene memory.")
    mem.add_argument("--no-frontier-memory", action="store_true",
                     help="Ablation: disable frontier memory seeding at subtask transitions.")
    mem.add_argument("--memory-top-k", type=int, default=None,
                     help="SigLip2 candidates per memory query.")
    mem.add_argument("--memory-device", type=str, default="cpu",
                     help="SigLIP2 encoder device (cpu or cuda). cuda needs ~4.6 GB VRAM.")

    args, unknown = p.parse_known_args()

    if args.episodes is not None:
        args.episodes = sorted({int(x) for x in args.episodes.split(",") if x.strip()})
        
    if unknown:
        print(f"[Args] WARNING: ignoring unrecognised arguments {unknown} — "
              f"check dash/underscore spelling (e.g. --max-scenes vs --max_scenes)", flush=True)
    return args


if __name__ == "__main__":
    args = get_args()

    output_path = args.output_path
    directory = Path(DATA_PATH + f"goat_bench/hm3d/v1/{args.goat_split}/content/")
    scenes = sorted([f.stem.split(".")[0] for f in directory.glob("*.json.gz")])

    if len(scenes) == 0:
        raise ValueError(f"No scenes found in {directory}")

    if args.scene is not None:
        wanted = [x.strip() for x in args.scene.split(",") if x.strip()]
        missing = [x for x in wanted if x not in scenes]

        if missing:
            raise ValueError(f"Unknown scene(s) for goat_bench/{args.goat_split}: {missing}")
        
        scenes = wanted
    else:
        total_splits = args.split[1]
        split_index = args.split[0] - 1
        scenes = [
            scene for i, scene in enumerate(scenes) if i % total_splits == split_index
        ]

        if args.max_scenes != -1:
            scenes = scenes[:args.max_scenes]

    scenes_data = {}
    killed = False
    exception = None

    fn_config = read_config_yaml(args.config)
    run_seed = seed_everything(fn_config.get("seed"))

    probabilities_source = (
        fn_config.get("probabilities_source", "gemini-2.5").lower().split("-")[0]
    )
    detection_source = (
        fn_config.get("detection_source", "gemini-2.5").lower().split("-")[0]
    )
    segmentation_source = (
        fn_config.get("segmentation_source", "sam3").lower().split("-")[0]
    )

    benchmark_nickname = args.nickname

    # Scene memory settings
    sm_config = fn_config.get("scene_memory") or {}
    runtime_floor_tol = 0.30   # Same-floor height tolerance (m)
    post_nav_verify_vlm = VLMModel(sm_config.get("post_nav_verify_vlm", "gpt-5.5"))
    use_memory = bool(sm_config.get("enabled", True)) and not args.no_memory
    use_frontier_memory = (
        use_memory
        and bool(sm_config.get("frontier_seeding", True))
        and not args.no_frontier_memory
    )

    run_suffix = ("_mem_ftmem" if use_frontier_memory else
                  ("_mem" if use_memory else ""))
    output_dir = Path(
        f"{output_path}/{benchmark_nickname}_{segmentation_source}_{probabilities_source}_{detection_source}{run_suffix}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Config] use_memory={use_memory}  "
          f"use_frontier_memory={use_frontier_memory}  "
          f"keyframe_vlm={sm_config.get('keyframe_vlm', 'gpt-4o')}  "
          f"frontier_vlm={sm_config.get('frontier_vlm', 'gpt-4o')}  "
          f"output_dir={output_dir}")
    
    if use_frontier_memory:
        print("[SceneMemory] Frontier memory seeding ENABLED — at each subtask transition, "
              "frontier SM entries will be queried and seeded into ft_manager as starting candidates.")

    for scene in scenes:
        if killed:
            raise exception if exception is not None else KeyboardInterrupt()

        killed = False
        exception = None

        print("Evaluating Scene: %s" % scene)

        habitat_config = _make_habitat_config(scene, args.goat_split, args.eval_episodes)

        try:
            habitat_env = habitat.Env(habitat_config)
        except Exception as e:
            print(e)
            continue
        if run_seed is not None:
            habitat_env.seed(run_seed)

        if args.eval_episodes == -1:
            num_episodes = habitat_env.number_of_episodes
        else:
            num_episodes = min(args.eval_episodes, habitat_env.number_of_episodes)

        scene_dir = Path.joinpath(output_dir, scene)
        scene_dir.mkdir(parents=True, exist_ok=True)

        metrics_dir = Path.joinpath(output_dir, "metrics/%s.csv" % scene)
        metrics_dir.parent.mkdir(parents=True, exist_ok=True)

        evaluation_metrics = []

        # Load existing metrics to resume eval
        if metrics_dir.exists():
            with open(metrics_dir, mode="r") as csv_file:
                for row in csv.DictReader(csv_file):
                    row["episode"] = int(row["episode"])
                    evaluation_metrics.append(row)

        evaluated_episodes = len(set(m["episode"] for m in evaluation_metrics))

        if evaluated_episodes >= num_episodes:
            print(
                "All %d episodes for scene %s have already been evaluated. Skipping..."
                % (num_episodes, scene)
            )
            habitat_env.close()
            continue

        habitat_agent = None

        # create SigLIP2 once per scene and clear its keyframes between episodes
        if use_memory:
            from memory.scene_memory import SceneMemory
            scene_memory = SceneMemory.from_config(
                fn_config, device=args.memory_device, top_k=args.memory_top_k,
            )
            scene_memory.save_images = args.save_images
        else:
            scene_memory = None

        for i in tqdm(range(num_episodes)):
            if killed:
                break

            obs = habitat_env.reset()

            if args.episodes is not None and i not in args.episodes:
                if i > args.episodes[-1]:
                    break
                continue

            if any(m["episode"] == i for m in evaluation_metrics):
                print(
                    "Episode %d for scene %s has already been evaluated. Skipping..."
                    % (i, scene)
                )
                continue

            episode = habitat_env.current_episode
            ep_tasks = episode.tasks
            ep_dir = scene_dir / f"episode-{i}"
            ep_dir.mkdir(parents=True, exist_ok=True)

            last_reason = "unknown"

            subtask_dtg = {}
            subtask_reason = {}
            subtask_memory_info = {}
            subtask_image_info = {}
            episode_video = _EpisodeVideo(ep_dir)

            try:
                killed = False
                memory_stop_next = False
                stuck_recoveries = 0

                # Initialise agent for the first subtask
                t_idx = habitat_env.task.active_subtask_idx
                target, task_type, lang_desc, goal_image, image_info = _load_subtask_info(
                    t_idx, ep_tasks, episode, scene, args.goat_split,
                )
                if image_info is not None:
                    subtask_image_info[t_idx] = image_info

                target_name = target.replace(" ", "_")
                path = ep_dir / f"task-{t_idx}-{target_name}"
                path.mkdir(parents=True, exist_ok=True)

                if scene_memory is not None:
                    scene_memory.clear()
                    if args.save_images:
                        scene_memory.keyframe_dir = str(ep_dir / "memory")

                habitat_agent = PointnavAgent(
                    habitat_env,
                    args,
                    save_dir=str(path),
                    frontiernet_config=fn_config,
                    habitat_config=habitat_config,
                    scene=scene,
                    target=target,
                    task_type=task_type,
                    lang_desc=lang_desc,
                    goal_image=goal_image,
                )
                habitat_agent.setup_system()
                habitat_agent.initialize()
                habitat_agent.scene_memory = scene_memory

                print(habitat_agent.format_task_banner(
                    scene=scene, episode_idx=i, task_idx=t_idx,
                    total_tasks=len(ep_tasks), target=target,
                    task_type=task_type, lang_desc=lang_desc,
                    goal_image=goal_image,
                ), flush=True)

                if goal_image is not None:
                    cv2.imwrite(
                        str(path / "goal_image.png"),
                        cv2.cvtColor(goal_image, cv2.COLOR_RGB2BGR),
                    )

                task_floor_y = np.linalg.inv(habitat_agent.get_cam_extrinsic())[2, 3]

                while not habitat_env.episode_over:
                    if memory_stop_next:
                        memory_stop_next = False
                        navigate, reason = False, "memory_hit"
                    else:
                        collect_keyframe(habitat_agent)

                        navigate, reason = habitat_agent.navigation()

                        if reason == "stuck_recovery":
                            if scene_memory is not None and scene_memory.num_keyframes > 0:
                                stuck_recoveries = recover_from_stuck(
                                    habitat_agent, scene_memory, stuck_recoveries,
                                    task_floor_y, runtime_floor_tol, reset_counter=False)
                            navigate, reason = True, "continue_navigation"

                        # if agent drifted off the task floor,
                        # navigate back to the most recent keyframe on the correct floor.
                        if scene_memory is not None and scene_memory.num_keyframes > 0:
                            floor_drift_guard(habitat_agent, scene_memory,
                                              task_floor_y, runtime_floor_tol)

                    habitat_agent.update_video()

                    if len(habitat_agent.video_frames) >= _EpisodeVideo.FLUSH_EVERY:
                        episode_video.write(habitat_agent.video_frames, keep_last=1)
                    last_reason = reason

                    subtask_done = (
                        not navigate
                        or habitat_agent.navigation_steps > args.max_steps
                    )
                    if not subtask_done:
                        continue

                    # Fallback to memory
                    if (
                        last_reason in ("max_steps_reached", "no_frontiers", "robot_stuck")
                        and scene_memory is not None
                        and scene_memory.num_keyframes > 0
                    ):
                        fb_prefix = "max_steps" if last_reason == "max_steps_reached" else last_reason
                        query_text = lang_desc if lang_desc else target
                        last_reason = _run_memory_fallback(
                            scene_memory, habitat_agent, query_text, target,
                            task_type, goal_image, path, fn_config, fb_prefix,
                        )

                    cur_dtg = habitat_env.get_metrics().get("distance_to_goal") or {}
                    subtask_dtg[t_idx] = float(cur_dtg.get("distance_to_target", float("inf")))
                    subtask_reason[t_idx] = last_reason

                    task_diagnostics = habitat_agent.build_task_diagnostics()
                    print(habitat_agent.format_task_summary(
                        task_idx=t_idx,
                        target=ep_tasks[t_idx][0],
                        termination_reason=last_reason,
                        success=None,
                        spl=None,
                        distance_to_goal=subtask_dtg[t_idx],
                    ), flush=True)

                    _write_prelim_result(
                        path, i, t_idx, ep_tasks, episode, subtask_dtg[t_idx],
                        last_reason, task_diagnostics,
                        subtask_memory_info.get(t_idx), subtask_image_info.get(t_idx))

                    episode_video.write(habitat_agent.video_frames)
                    if episode_video.last_frame is not None:
                        cv2.imwrite(str(path / "final_frame.png"), episode_video.last_frame)

                    if not habitat_env.episode_over:
                        habitat_env.step("subtask_stop")

                    if habitat_env.episode_over:
                        break

                    t_idx = habitat_env.task.active_subtask_idx
                    target, task_type, lang_desc, goal_image, image_info = _load_subtask_info(
                        t_idx, ep_tasks, episode, scene, args.goat_split,
                    )
                    if image_info is not None:
                        subtask_image_info[t_idx] = image_info

                    target_name = target.replace(" ", "_")
                    path = ep_dir / f"task-{t_idx}-{target_name}"
                    path.mkdir(parents=True, exist_ok=True)
                    habitat_agent.reset_for_new_task(
                        target, new_save_dir=str(path),
                        task_type=task_type, lang_desc=lang_desc,
                        goal_image=goal_image,
                        carry_robot_poses=use_memory,
                    )
                    if not use_memory:
                        habitat_agent.reset_map()
                    task_floor_y = np.linalg.inv(habitat_agent.get_cam_extrinsic())[2, 3]
                    if goal_image is not None:
                        cv2.imwrite(
                            str(path / "goal_image.png"),
                            cv2.cvtColor(goal_image, cv2.COLOR_RGB2BGR),
                        )

                    print(habitat_agent.format_task_banner(
                        scene=scene, episode_idx=i, task_idx=t_idx,
                        total_tasks=len(ep_tasks), target=target,
                        task_type=task_type, lang_desc=lang_desc,
                        goal_image=goal_image,
                    ), flush=True)

                    # Query scene memory for the new target
                    if scene_memory is not None and scene_memory.num_pure_keyframes > 0:
                        query_text = lang_desc if lang_desc else target
                        mem_info, memory_stop_next = _query_scene_memory_at_transition(
                            scene_memory, habitat_agent, query_text, target, task_type,
                            goal_image, path, fn_config, use_frontier_memory,
                            post_nav_verify_vlm=post_nav_verify_vlm,
                        )
                        subtask_memory_info[t_idx] = mem_info

                    last_reason = "unknown"

            except Exception as e:
                if isinstance(e, KeyboardInterrupt):
                    killed = True
                    print("Keyboard Interrupt. Stopping evaluation...")
                    last_reason = "keyboard_interrupt"
                elif "banned" in str(e).lower():
                    killed = True
                    print("Account banned. Stopping evaluation...")
                    last_reason = "account_banned"
                else:
                    print("Exception during evaluation of episode %d: %s" % (i, str(e)))
                    last_reason = "exception_occurred"
                    with open(ep_dir / "exception.txt", "w") as exf:
                        traceback.print_exc(file=exf)

            finally:
                try:
                    if not habitat_env.episode_over:
                        habitat_env.task.measurements.update_measures(
                            episode=habitat_env.current_episode,
                            action={"action": "subtask_stop", "action_args": {}},
                            task=habitat_env.task,
                        )
                    metrics = habitat_env.get_metrics()
                    evaluation_metrics = _finalize_goat_subtasks(
                        ep_dir, i, ep_tasks, episode, metrics,
                        subtask_dtg, subtask_reason, subtask_memory_info,
                        subtask_image_info, last_reason, evaluation_metrics)
                    write_metrics(evaluation_metrics, path=metrics_dir)

                    try:
                        ep_rows = [r for r in evaluation_metrics if r.get("episode") == i]
                        _write_episode_summary(ep_dir, i, scene, ep_tasks, evaluation_metrics, ep_rows)
                    except Exception as ep_e:
                        print(f"[EpisodeSummary] Failed to build summary: {ep_e}")

                    if scene_memory is not None and scene_memory.num_keyframes > 0:
                        scene_memory.save_keyframes(str(ep_dir))

                    if habitat_agent is not None:
                        episode_video.write(habitat_agent.video_frames)
                    episode_video.close()

                    del habitat_agent
                    habitat_agent = None
                    
                    del episode
                    gc.collect()
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                except Exception as inner_e:
                    print("Exception during goat episode metrics logging: %s" % str(inner_e))
                    episode_video.close()

        habitat_env.close()
        del habitat_env
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        print("Closed environment for scene: %s" % scene)
