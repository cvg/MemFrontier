import os
import numpy as np
import cv2


def _default_cache_dir(goat_split: str = "val_seen") -> str:
    from utils.config_utils import DATA_PATH
    return os.path.join(DATA_PATH, "goat_bench", "image_goal_cache", goat_split)


def load_goal_image(
    scene_id: str,
    object_id: str,
    image_idx: int,
    goat_split: str = "val_seen",
    cache_dir: str = None,
) -> np.ndarray:
    """Load a pre-extracted goal image from disk.

    Args:
        scene_id: e.g. "00800-TEEsavR23oF".
        object_id: e.g. "plush toy_771".
        image_idx: index into the episode's image_goals list.
        goat_split: dataset split (determines cache subdirectory).
        cache_dir: override cache root directory.

    Returns:
        np.ndarray: RGB image (H, W, 3) uint8, or None if not found.
    """
    if cache_dir is None:
        cache_dir = _default_cache_dir(goat_split)

    cache_key = f"{scene_id}_{object_id}_{image_idx}"
    cache_path = os.path.join(cache_dir, f"{cache_key}.png")

    if not os.path.exists(cache_path):
        print(f"[ImageGoal] WARNING: cached image not found: {cache_path}")
        print(f"[ImageGoal] Run: python -m utils.image_goal_utils --goat-split {goat_split}")
        return None

    img = cv2.imread(cache_path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _render_goal_image(sim, goal_params: dict) -> np.ndarray:

    import habitat_sim
    from habitat_sim.agent.agent import AgentState, SixDOFPose
    from habitat.utils.geometry_utils import quaternion_from_coeff

    hfov = goal_params.get("hfov")
    if hfov is None:
        print("[ImageGoal] WARNING: image_goal entry has no 'hfov'; using 90. "
              "Goal image will NOT match the official benchmark rendering.")
        hfov = 90.0
    image_dims = goal_params.get("image_dimensions") or (512, 512)

    sensor_uuid = "goal_image_render_sensor"
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = sensor_uuid
    spec.sensor_type = habitat_sim.SensorType.COLOR
    spec.resolution = list(image_dims)
    spec.hfov = hfov
    spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    sim.add_sensor(spec)

    agent = sim.get_agent(0)
    agent_state = agent.get_state()
    agent.set_state(
        AgentState(
            position=agent_state.position,
            rotation=agent_state.rotation,
            sensor_states={
                **agent_state.sensor_states,
                sensor_uuid: SixDOFPose(
                    position=np.array(goal_params["position"], dtype=np.float32),
                    rotation=quaternion_from_coeff(goal_params["rotation"]),
                ),
            },
        ),
        infer_sensor_states=False,
    )

    sim._sensors[sensor_uuid].draw_observation()
    rgb = sim._sensors[sensor_uuid].get_observation()[:, :, :3]
    rgb = np.asarray(rgb).copy()

    del sim._sensors[sensor_uuid]
    habitat_sim.sensor.SensorFactory.delete_subtree_sensor(
        agent.scene_node, sensor_uuid
    )
    del agent._sensors[sensor_uuid]
    agent.agent_config.sensor_specifications = [
        s
        for s in agent.agent_config.sensor_specifications
        if s.uuid != sensor_uuid
    ]

    return rgb


def extract_all_goal_images(
    goat_split: str = "val_seen", cache_dir: str = None, force: bool = False
):
    
    import habitat
    from utils.config_utils import goat_bench_config, DATA_PATH
    from pathlib import Path
    from tqdm import tqdm

    if cache_dir is None:
        cache_dir = _default_cache_dir(goat_split)
    os.makedirs(cache_dir, exist_ok=True)

    data_dir = Path(DATA_PATH) / f"goat_bench/hm3d/v1/{goat_split}/content/"
    scenes = sorted([f.stem.split(".")[0] for f in data_dir.glob("*.json.gz")])
    print(f"[ImageGoal] Found {len(scenes)} scenes in {data_dir}")

    n_subtasks = 0 
    n_rendered = 0
    n_cached = 0
    n_repeats = 0
    failed = []
    done = set()

    for scene in tqdm(scenes, desc="Scenes"):
        habitat_config = goat_bench_config(scene=scene, goat_split=goat_split)

        try:
            env = habitat.Env(habitat_config)
        except Exception as e:
            failed.append((scene, f"scene load failed: {e}"))
            continue

        for _ in range(env.number_of_episodes):
            env.reset()
            episode = env.current_episode

            for t_idx, task_info in enumerate(episode.tasks):
                if task_info[1] != "image":
                    continue

                instance_id = task_info[2]
                image_idx = task_info[3] if len(task_info) > 3 else 0

                goal_list = episode.goals[t_idx]
                if not goal_list:
                    continue
                goal_dict = goal_list[0]

                object_id = goal_dict.get("object_id", instance_id)
                cache_key = f"{scene}_{object_id}_{image_idx}"
                cache_path = os.path.join(cache_dir, f"{cache_key}.png")
                n_subtasks += 1

                if cache_key in done:
                    n_repeats += 1
                    continue
                done.add(cache_key)

                if os.path.exists(cache_path) and not force:
                    n_cached += 1
                    continue

                image_goals = goal_dict.get("image_goals", [])
                if image_idx >= len(image_goals):
                    failed.append((cache_key, f"image_idx out of range ({len(image_goals)} image_goals)"))
                    continue

                rgb = _render_goal_image(env.sim, image_goals[image_idx])
                cv2.imwrite(cache_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                n_rendered += 1

        env.close()

    print(
        f"\n[ImageGoal] {goat_split}: {n_subtasks} image subtasks -> {len(done)} unique goal images\n"
        f"  rendered        {n_rendered}\n"
        f"  already cached  {n_cached}   (from an earlier run; --force re-renders)\n"
        f"  repeats         {n_repeats}   (goal image shared by several subtasks, rendered once)\n"
        f"  failed          {len(failed)}\n"
        f"  cache dir       {cache_dir}"
    )
    for key, reason in failed:
        print(f"  FAILED {key}: {reason}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Pre-extract all goat-bench image-nav goal images."
    )
    parser.add_argument(
        "--goat-split",
        type=str,
        default="val_seen",
        choices=["val_seen", "val_seen_synonyms", "val_unseen"],
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Override output directory (default: data/goat_bench/image_goal_cache/<split>/)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing cached images (use after fixing camera params).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Keep habitat-sim / Magnum startup logs (silenced by default).",
    )
    args = parser.parse_args()

    if not args.verbose:
        os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
        os.environ.setdefault("MAGNUM_LOG", "quiet")
        os.environ.setdefault("GLOG_minloglevel", "2")

    extract_all_goal_images(
        goat_split=args.goat_split, cache_dir=args.cache_dir, force=args.force
    )
