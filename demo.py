import argparse
import gc
import os
import queue
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import viser

from utils.transform import from_habitat_position, from_habitat_rotation
from utils.viser_utils import (
    HM3D_VAL,
    add_scene_mesh,
    frontier_wxyz,
    rotmat_to_wxyz,
    thumbnail,
)

FRONTIER_COLOR = (255, 210, 60)
GOAL_FRONTIER_COLOR = (40, 255, 90)
KEYFRAME_COLOR = (80, 200, 255)
PATH_COLOR = (40, 180, 255)
FOUND_COLOR = (255, 60, 60)
ROBOT_COLOR = (155, 92, 255)
ROBOT_EDGE_COLOR = (217, 196, 255)


def get_args():
    p = argparse.ArgumentParser(
        description="Interactive goal-navigation demo in an HM3D scene with a viser web viewer.")

    # scene and start pose
    p.add_argument("--scene", type=str, default="mv2HUxq3B53", help="HM3D scene id (GOAT-Bench val)")
    p.add_argument("--start", type=float, nargs="+", default=None, metavar="V",
                   help="Start pose instead of the scene's default: x y z [yaw_deg] in Habitat "
                        "coordinates (y up), on the navmesh")

    # agent
    p.add_argument("--config", type=str, default="config/habitat/goat-bench.yaml",
                   help="Agent config; goat-bench.yaml uses the OpenAI API (OPENAI_API_KEY in .env)")
    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=500,
                   help="Step budget per goal")
    p.add_argument("--memory-device", type=str, default="cuda",
                   help="SigLIP2 device for the scene memory (cuda needs ~4.6 GB more VRAM)")

    # viewer
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", type=str, default="127.0.0.1",
                   help="Viewer bind address (0.0.0.0 exposes it on the network)")
    p.add_argument("--output-dir", type=Path, default=Path("output/demo"))
    p.add_argument("--no-fog", action="store_true", help="Show the whole mesh from the start")

    # misc
    p.add_argument("--unet_weight", type=Path, default=Path("model_weights/rgbd_11cls.pth"))
    p.add_argument("--log_level", "-ll", type=int, default=20)

    args = p.parse_args()

    return args


def list_scenes() -> list:
    """GOAT-Bench val scenes whose HM3D mesh is on disk."""
    from utils.config_utils import DATA_PATH
    content = Path(DATA_PATH + "goat_bench/hm3d/v1/val_unseen/content/")
    scenes = sorted(f.name.split(".")[0] for f in content.glob("*.json.gz"))
    return [s for s in scenes if any(HM3D_VAL.glob(f"*-{s}/{s}.glb"))]


class Viewer:
    """Scene-side drawing. Everything here is called from the main thread."""

    def __init__(self, server: viser.ViserServer, habitat_env, args, reveal_mesh):
        self.server = server
        self.env = habitat_env
        self.args = args
        self.reveal_mesh = reveal_mesh
        self.agent = None
        self.path_points: list = []
        self.path_handle = None
        self.frontier_handles: dict = {}
        self.frontier_state: dict = {}
        self.memory_handles: dict = {}
        self.found_handles: list = []
        self.n_found = 0
        self._last_path_draw = 0.0
        self.hit_handles: list = []
        self.last_rgb = None
        self.agent_frustum = self.add_robot()

        with server.gui.add_folder("Agent camera"):
            self.cam_image = server.gui.add_image(np.zeros((120, 160, 3), dtype=np.uint8), label="RGB")

        self.on_step(None)

    def add_robot(self):
        """The agents settings"""
        scene = self.server.scene
        fov, aspect, scale = 0.9, 4 / 3, 0.45
        frustum = scene.add_camera_frustum(
            "/agent", fov=fov, aspect=aspect, scale=scale, thickness=0.03, color=ROBOT_EDGE_COLOR)

        hh = np.tan(fov / 2)
        hw = hh * aspect
        k = scale / np.cbrt(hw * hh / 3.0)
        hw, hh, d = hw * k, hh * k, k
        verts = np.array([[0, 0, 0], [hw, -hh, d], [-hw, -hh, d], [-hw, hh, d],
                          [hw, hh, d]], dtype=np.float32)
        scene.add_mesh_simple(
            "/agent/sides", verts, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]),
            color=ROBOT_COLOR, opacity=0.3, side="double", cast_shadow=False)
        scene.add_mesh_simple(
            "/agent/far", verts, np.array([[1, 2, 3], [1, 3, 4]]),
            color=ROBOT_COLOR, opacity=0.55, side="double", cast_shadow=False)
        scene.add_icosphere("/agent/eye", radius=0.06, color=(255, 255, 255))

        state = self.env.sim.get_agent_state()
        height = float(state.sensor_states["rgb"].position[1] - state.position[1])
        scene.add_line_segments(
            "/agent/stem", points=np.array([[[0, 0, 0], [0, height, 0]]], dtype=np.float32),
            colors=ROBOT_EDGE_COLOR, thickness=0.025)

        def disc(name, radius, y, color):
            a = np.linspace(0, 2 * np.pi, 33)[:-1]
            ring = np.stack([radius * np.cos(a), np.full_like(a, y), radius * np.sin(a)], axis=1)
            v = np.concatenate([[[0, y, 0]], ring]).astype(np.float32)
            f = np.array([[0, 1 + k, 1 + (k + 1) % 32] for k in range(32)])
            scene.add_mesh_simple(name, v, f, color=color, side="double", cast_shadow=False)

        disc("/agent/dot_outer", 0.17, height - 0.04, (255, 255, 255))
        disc("/agent/dot_inner", 0.12, height - 0.05, ROBOT_COLOR)
        return frustum

    def on_step(self, obs) -> None:
        """After every simulator step (also inside memory drives and rotations)."""
        sensor_state = self.env.sim.get_agent_state().sensor_states["rgb"]
        pos = from_habitat_position(sensor_state.position)
        self.agent_frustum.position = tuple(pos)
        self.agent_frustum.wxyz = tuple(rotmat_to_wxyz(from_habitat_rotation(sensor_state.rotation)))

        if not self.path_points or np.linalg.norm(pos - self.path_points[-1]) > 0.02:
            self.path_points.append(pos)
            self.reveal_mesh([pos])

        if obs is not None and "rgb" in obs:
            self.last_rgb = thumbnail(np.asarray(obs["rgb"])[..., :3], 320, 240)
            self.cam_image.image = self.last_rgb

        if time.time() - self._last_path_draw > 0.3:
            self.draw_path()

    def draw_path(self) -> None:
        self._last_path_draw = time.time()

        if len(self.path_points) < 2:
            return

        pts = np.asarray(self.path_points, dtype=np.float32)
        pts = pts - np.array([0.0, 0.0, 0.6], dtype=np.float32)
        segments = np.stack([pts[:-1], pts[1:]], axis=1)
        self.path_handle = self.server.scene.add_line_segments(
            "/run/path", points=segments, colors=PATH_COLOR)

    def refresh(self) -> None:
        """Frontiers and memory keyframes; once per navigation step."""
        agent = self.agent

        if agent is None:
            return

        sm = agent.scene_memory
        goal_id = getattr(agent.ft_manager, "current_goal_ft_id", None)
        live = set()

        for ft in getattr(agent.ft_manager, "valid_frontiers", []) or []:
            ft_id = getattr(ft, "id", None)

            if ft_id is None or not getattr(ft, "is_valid", True):
                continue

            live.add(ft_id)
            pos = np.asarray(ft.pos3d, dtype=np.float32)
            sm_idx = agent._ft_to_sm_idx.get(ft_id)
            state = (tuple(np.round(pos, 2)), ft_id == goal_id, sm_idx)

            if self.frontier_state.get(ft_id) == state:
                continue

            self.frontier_state[ft_id] = state
            image = None

            if sm is not None and sm_idx is not None and sm_idx < len(sm.images):
                image = thumbnail(sm.images[sm_idx])

            self.frontier_handles[ft_id] = self.server.scene.add_camera_frustum(
                f"/run/frontiers/ft_{ft_id}", fov=0.9, aspect=4 / 3,
                scale=0.4 if ft_id == goal_id else 0.25, image=image,
                color=GOAL_FRONTIER_COLOR if ft_id == goal_id else FRONTIER_COLOR,
                position=tuple(pos), wxyz=tuple(frontier_wxyz(ft)))

        for ft_id in set(self.frontier_handles) - live:
            self.frontier_handles.pop(ft_id).remove()
            self.frontier_state.pop(ft_id, None)

        if sm is None:
            return

        pruned = getattr(sm, "_pruned_indices", set())

        for i, (pose, entry_type) in enumerate(zip(sm.poses, sm.types)):
            if entry_type != "keyframe":
                continue

            if i in pruned:
                if i in self.memory_handles:
                    self.memory_handles.pop(i).remove()

                continue

            if i in self.memory_handles:
                continue

            self.memory_handles[i] = self.server.scene.add_camera_frustum(
                f"/run/memory/kf_{i}", fov=0.9, aspect=4 / 3, scale=0.18,
                image=thumbnail(sm.images[i]), color=KEYFRAME_COLOR,
                position=tuple(pose[:3, 3]), wxyz=tuple(rotmat_to_wxyz(pose[:3, :3])))

    def clear_frontiers(self) -> None:
        for handle in self.frontier_handles.values():
            handle.remove()

        self.frontier_handles.clear()
        self.frontier_state.clear()

    def set_scene(self, habitat_env, reveal_mesh) -> None:
        self.env = habitat_env
        self.reveal_mesh = reveal_mesh
        self.reset()

    def reset(self) -> None:
        """Back to a blank scene: no path, frontiers, keyframes or found objects, fog restored."""
        self.agent = None
        self.clear_frontiers()

        self.clear_hits()

        for handle in [*self.memory_handles.values(), self.path_handle]:
            if handle is not None:
                handle.remove()

        self.memory_handles.clear()
        self.path_handle = None
        self.path_points = []
        self.n_found = 0
        self.on_step(None)
        self.reveal_mesh.reset(self.path_points[-1])

    def mark_found(self) -> None:
        """Red frustum with the agent's view where it stopped at an object found by exploring."""
        sensor_state = self.env.sim.get_agent_state().sensor_states["rgb"]
        self.found_handles.append(self.server.scene.add_camera_frustum(
            f"/run/found/{self.n_found}", fov=0.9, aspect=4 / 3, scale=0.45, thickness=0.04,
            image=self.last_rgb, color=FOUND_COLOR,
            position=tuple(from_habitat_position(sensor_state.position)),
            wxyz=tuple(rotmat_to_wxyz(from_habitat_rotation(sensor_state.rotation)))))
        self.n_found += 1

    def highlight_keyframes(self, indices) -> None:
        """Larger red frustum on the memory keyframe that shows the current goal."""
        self.clear_hits()
        sm = self.agent.scene_memory if self.agent is not None else None

        if sm is None:
            return

        for i in indices:
            if not 0 <= i < len(sm.poses):
                continue

            pose = sm.poses[i]
            self.hit_handles.append(self.server.scene.add_camera_frustum(
                f"/run/hits/kf_{i}", fov=0.9, aspect=4 / 3, scale=0.45, thickness=0.04,
                image=thumbnail(sm.images[i]), color=FOUND_COLOR,
                position=tuple(pose[:3, 3]), wxyz=tuple(rotmat_to_wxyz(pose[:3, :3]))))

    def clear_hits(self) -> None:
        """Drop every red frustum (confirmed keyframes and found views)."""
        for handle in [*self.hit_handles, *self.found_handles]:
            handle.remove()

        self.hit_handles.clear()
        self.found_handles.clear()


def hook_memory_queries(scene_memory, callback) -> None:
    """Report the best keyframe of each memory query: the one the chosen goal instance comes from."""
    original = scene_memory.query_goal_candidates

    def query(*a, **kw):
        goals, info = original(*a, **kw)

        try:
            callback([int(goals[0].keyframe_idx)] if goals else [])
        except Exception as e:
            print(f"[Viewer] update failed: {e}")

        return goals, info

    scene_memory.query_goal_candidates = query


def hook_env_steps(habitat_env, callback) -> None:

    original = habitat_env.step

    def step(*a, **kw):
        obs = original(*a, **kw)

        try:
            callback(obs)
        except Exception as e:
            print(f"[Viewer] update failed: {e}")

        return obs

    habitat_env.step = step


def run_goal(agent, scene_memory, fn_config, viewer, goal_dir, stop_requested, set_status,
             memory_stop_next=False, memory_info=None):
    """Navigate to the agent's current goal."""
    from memory.memory_transition import _run_memory_fallback
    from memory.utils import collect_keyframe, floor_drift_guard, recover_from_stuck

    env = agent.habitat_env
    task_floor_y = np.linalg.inv(agent.get_cam_extrinsic())[2, 3]
    stuck_recoveries = 0
    reason = "unknown"

    while True:
        if env.episode_over:
            return "episode_over", memory_info

        if stop_requested():
            return "stopped_by_user", memory_info

        if memory_stop_next:
            navigate, reason = False, "memory_hit"
        else:
            collect_keyframe(agent)
            navigate, reason = agent.navigation()

            if reason == "stuck_recovery":
                if scene_memory is not None and scene_memory.num_keyframes > 0:
                    stuck_recoveries = recover_from_stuck(
                        agent, scene_memory, stuck_recoveries, task_floor_y, 0.30,
                        reset_counter=False)

                navigate, reason = True, "continue_navigation"

            if scene_memory is not None and scene_memory.num_keyframes > 0:
                floor_drift_guard(agent, scene_memory, task_floor_y, 0.30)

        agent.video_frames = []
        viewer.refresh()
        set_status(f"Searching for **{agent.goal}** · step {max(agent.navigation_steps, 0)}"
                   f" / {agent.max_steps}")

        if navigate and agent.navigation_steps <= agent.max_steps:
            continue

        break

    if (reason in ("max_steps_reached", "no_frontiers", "robot_stuck")
            and scene_memory is not None and scene_memory.num_keyframes > 0):
        set_status(f"**{agent.goal}** not confirmed ({reason}); falling back to memory…")
        prefix = "max_steps" if reason == "max_steps_reached" else reason
        reason = _run_memory_fallback(
            scene_memory, agent, agent.goal_prompt, agent.goal, agent.task_type,
            None, goal_dir, fn_config, prefix)

    return reason, memory_info


def describe_outcome(reason: str) -> tuple:

    if reason == "memory_hit":
        return True, "found from memory"

    if "fallback" in reason:
        return False, f"not confirmed; stopped at the best memory match ({reason})"

    if reason in ("max_steps_reached", "no_frontiers", "robot_stuck",
                  "stopped_by_user", "episode_over"):
        return False, reason.replace("_", " ")

    return True, f"found ({reason.replace('_', ' ')})"


def main():
    args = get_args()

    import habitat
    import torch
    from habitat.config.read_write import read_write

    from memory.memory_transition import _query_scene_memory_at_transition
    from memory.scene_memory import SceneMemory
    from nav.pointnav_agent import PointnavAgent
    from utils.config_utils import goat_bench_config
    from utils.frontier_utils import read_config_yaml
    from utils.seed_utils import seed_everything
    from vlm.models import VLMModel

    fn_config = read_config_yaml(args.config)
    seed_everything(fn_config.get("seed"))
    sm_config = fn_config.get("scene_memory") or {}
    post_nav_verify_vlm = VLMModel(sm_config.get("post_nav_verify_vlm", "gpt-5.5"))

    server = viser.ViserServer(host=args.host, port=args.port)
    server.gui.configure_theme(control_width="large")

    scene = habitat_config = habitat_env = start_state = start = reveal_mesh = None

    def load_scene(name: str, start_pose=None) -> None:
        nonlocal scene, habitat_config, habitat_env, start_state, start, reveal_mesh
        print(f"Loading scene {name}…", flush=True)

        if habitat_env is not None:
            habitat_env.close()
            reveal_mesh.remove()

        scene = name
        # the default start pose is the scene's first val_unseen episode
        habitat_config = goat_bench_config(scene=scene, goat_split="val_unseen")

        with read_write(habitat_config):
            # one endless episode
            habitat_config.habitat.environment.max_episode_steps = 10 ** 9

        habitat_env = habitat.Env(habitat_config)
        habitat_env.reset()

        if start_pose:
            import habitat_sim
            yaw = np.deg2rad(start_pose[3]) if len(start_pose) > 3 else 0.0
            q = habitat_sim.utils.common.quat_from_angle_axis(float(yaw), np.array([0.0, 1.0, 0.0]))
            habitat_env.sim.set_agent_state(list(start_pose[:3]), [q.x, q.y, q.z, q.w])

        start_state = habitat_env.sim.get_agent_state()
        start = from_habitat_position(start_state.sensor_states["rgb"].position)
        reveal_mesh = add_scene_mesh(server, args, scene, start)

    def aim_camera(client: viser.ClientHandle) -> None:
        client.camera.position = (float(start[0]) - 6.0, float(start[1]) - 6.0, float(start[2]) + 9.0)
        client.camera.look_at = tuple(float(v) for v in start)

    load_scene(args.scene, args.start)

    # GUI
    goals: queue.Queue = queue.Queue()
    stop_flag = {"stop": False, "reset": False, "scene": None}
    history: list = []

    scenes = list_scenes()

    if scene not in scenes:
        scenes.insert(0, scene)

    with server.gui.add_folder("Scene"):
        scene_dropdown = server.gui.add_dropdown(
            "HM3D scene", options=scenes, initial_value=scene,
            hint="Switching scene resets the agent, its map and its memory")

    with server.gui.add_folder("Goal"):
        goal_input = server.gui.add_text(
            "Go to", initial_value="",
            hint="An object ('refrigerator') or a sentence singling one out "
                 "('the chair next to the window')")
        use_memory = server.gui.add_checkbox("Use scene memory", initial_value=True)
        go_button = server.gui.add_button("Go")
        stop_button = server.gui.add_button("Stop", color="red", disabled=True)
        reset_button = server.gui.add_button(
            "Reset", color="gray",
            hint="Stop, return to the start pose and forget the map, memory and history")
        status = server.gui.add_markdown("Loading models…")

    with server.gui.add_folder("History"):
        history_md = server.gui.add_markdown("_No goals yet._")

    with server.gui.add_folder("Legend", expand_by_default=False):
        server.gui.add_markdown(
            "- **violet** frustum: the agent\n- **yellow**: frontiers (**green** = current goal)\n"
            "- **cyan**: memory keyframes (**red** = shows the goal)\n- **red** frustum: view of a found object\n"
            "- **blue** line: path")

    def set_status(text: str) -> None:
        status.content = text

    def submit(_event=None) -> None:
        text = goal_input.value.strip()

        if text:
            goals.put(text)
            goal_input.value = ""

    go_button.on_click(submit)

    @stop_button.on_click
    def _(_event) -> None:
        stop_flag["stop"] = True

    @reset_button.on_click
    def _(_event) -> None:
        stop_flag["reset"] = True
        stop_flag["stop"] = True

    @scene_dropdown.on_update
    def _(_event) -> None:
        if scene_dropdown.value != scene:
            stop_flag["scene"] = scene_dropdown.value
            stop_flag["reset"] = True
            stop_flag["stop"] = True

    server.on_client_connect(aim_camera)

    viewer = Viewer(server, habitat_env, args, reveal_mesh)
    hook_env_steps(habitat_env, viewer.on_step)

    scene_memory = SceneMemory.from_config(fn_config, device=args.memory_device)
    scene_memory.clear()
    hook_memory_queries(scene_memory, viewer.highlight_keyframes)

    print(f"\nOpen http://localhost:{args.port} and type a goal. Ctrl-C to quit.")
    set_status("Ready. Type a goal and press **Go**.")

    agent = None
    n_goals = 0

    def reset_demo() -> None:
        nonlocal agent
        set_status("Resetting…")

        while not goals.empty():
            goals.get_nowait()

        agent = None
        scene_memory.clear()
        viewer.agent = None
        gc.collect()
        torch.cuda.empty_cache()
        new_scene, stop_flag["scene"] = stop_flag["scene"], None

        if new_scene and new_scene != scene:
            set_status(f"Loading scene **{new_scene}**…")
            load_scene(new_scene)
            hook_env_steps(habitat_env, viewer.on_step)
            viewer.set_scene(habitat_env, reveal_mesh)

            for client in server.get_clients().values():
                aim_camera(client)
        else:
            habitat_env.sim.set_agent_state(start_state.position, start_state.rotation)
            viewer.reset()

        viewer.on_step(habitat_env.sim.get_sensor_observations())
        history.clear()
        history_md.content = "_No goals yet._"
        stop_flag["reset"] = stop_flag["stop"] = False
        stop_button.disabled = True
        print("[Demo] reset", flush=True)
        set_status("Ready. Type a goal and press **Go**.")

    try:
        while True:
            if stop_flag["reset"]:
                reset_demo()

            try:
                target = goals.get(timeout=0.2)
            except queue.Empty:
                continue

            if stop_flag["reset"]:
                continue

            stop_flag["stop"] = False
            stop_button.disabled = False
            # more than a short object name is treated as a language description
            is_description = len(target.split()) > 3
            task_type = "description" if is_description else "object"
            lang_desc = target if is_description else None
            goal_dir = args.output_dir / scene / (
                f"goal-{n_goals}-" + "".join(c if c.isalnum() else "_" for c in target))
            goal_dir.mkdir(parents=True, exist_ok=True)
            n_goals += 1
            print(f"\n===== Goal {n_goals}: {target!r} ({task_type}) =====", flush=True)
            set_status(f"Starting search for **{target}**…")

            memory_info, memory_stop_next = None, False
            viewer.clear_hits()

            if agent is None:
                agent = PointnavAgent(
                    habitat_env, args, save_dir=str(goal_dir), frontiernet_config=fn_config,
                    habitat_config=habitat_config, scene=scene, target=target,
                    task_type=task_type, lang_desc=lang_desc)
                agent.setup_system()
                agent.initialize()
                agent.scene_memory = scene_memory
                viewer.agent = agent
            else:
                agent.reset_for_new_task(target, new_save_dir=str(goal_dir),
                                         task_type=task_type, lang_desc=lang_desc)
                viewer.clear_frontiers()

                if use_memory.value and scene_memory.num_pure_keyframes > 0:
                    set_status(f"Querying scene memory for **{target}** "
                               f"({scene_memory.num_pure_keyframes} keyframes)…")
                    memory_info, memory_stop_next = _query_scene_memory_at_transition(
                        scene_memory, agent, agent.goal_prompt, target, task_type, None,
                        goal_dir, fn_config, bool(sm_config.get("frontier_seeding", True)),
                        post_nav_verify_vlm=post_nav_verify_vlm)

            t0 = time.time()
            steps_before = len(viewer.path_points)
            reason, memory_info = run_goal(
                agent, scene_memory, fn_config, viewer, goal_dir,
                lambda: stop_flag["stop"] or stop_flag["reset"], set_status,
                memory_stop_next=memory_stop_next, memory_info=memory_info)
            if stop_flag["reset"]:
                continue

            viewer.draw_path()
            viewer.refresh()

            found, outcome = describe_outcome(reason)

            if found and reason != "memory_hit":
                viewer.mark_found()

            history.append(
                f"{'Found' if found else 'Failed'} **{target}**: {outcome}, "
                f"{len(viewer.path_points) - steps_before} moves, {time.time() - t0:.0f} s")
            history_md.content = "\n\n".join(f"{i + 1}. {h}" for i, h in enumerate(history))
            print(f"[Demo] {target!r}: {outcome}", flush=True)
            stop_button.disabled = True
            set_status(f"**{target}**: {outcome}. Type the next goal "
                       f"(memory: {scene_memory.num_pure_keyframes} keyframes).")

            if habitat_env.episode_over:
                set_status("The simulator episode ended; restart the demo.")
                break

        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        habitat_env.close()


if __name__ == "__main__":
    main()
