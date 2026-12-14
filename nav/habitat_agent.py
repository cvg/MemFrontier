import habitat

from .agent import NavigationAgent
from utils.transform import habitat_camera_intrinsic
from habitat.utils.visualizations.maps import colorize_draw_agent_and_fit_to_height

from planner.habitat_planner import HabitatPlanner
from utils.transform import (
    from_habitat_position,
    from_habitat_rotation,
)
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import cv2


# Top-down video map params
KEYFRAME_COLOR = (255, 200, 80)
MEMORY_HIT_COLOR = (60, 60, 255)
KEYFRAME_LEN = 14
KEYFRAME_HIT_LEN = 20


class HabitatAgent(NavigationAgent):
    def __init__(
        self,
        habitat_env: habitat.Env,
        args: dict,
        save_dir: str,
        frontiernet_config: dict,
        habitat_config,
        scene: str,
        target: str = None,
        task_type: str = "object",
        lang_desc: str = None,
        goal_image: np.ndarray = None,
    ):
        episode = habitat_env.current_episode

        scene_node = habitat_env.sim.get_active_scene_graph().get_root_node()
        scene_bb = scene_node.cumulative_bb
        self.bbox = [
            scene_bb.min[0],
            scene_bb.max[0],
            -scene_bb.max[2],
            -scene_bb.min[2],
            scene_bb.min[1],
            scene_bb.max[1],
        ]

        self.planner = HabitatPlanner(sim=habitat_env.sim, params=frontiernet_config)

        self.habitat_env = habitat_env

        agent_state = habitat_env.sim.get_agent_state()
        cam_state = agent_state.sensor_states["rgb"]
        height_diff = cam_state.position[1] - agent_state.position[1]
        cam_to_agent = np.eye(4)
        cam_to_agent[2, 3] = height_diff

        if target is None:
            target = episode.goals[0].object_category

        self.target = target
        self.scene = scene

        fix_view_level = False

        if scene == "6s7QHgap2fW":
            if target == "bed":
                target = "queen_bed"
        elif scene == "5cdEh9F2hJL":
            if target == "tv_monitor":
                target = "computer_monitor"
        elif scene == "MHPLjHsuG27":
            if target == "bed":
                target = "queen_bed"
            elif target == "plant":
                target = "flowers"
        elif scene == "Dd4bFSTQ8gi":
            if target == "chair":
                target = "brown chair"
        elif scene == "HY1NcmCgn3n":
            fix_view_level = True
            if target == "plant":
                target = "plant_special_no_purple_flowers"

        if target == "tv_monitor":
            target = "television_screen"
        elif target == "plant":
            target = "potted_plant"
        elif target == "sofa":
            target = "loveseat"

        super().__init__(
            args=args,
            target=target,
            planner=self.planner,
            save_dir=save_dir,
            cam_intrinsic=habitat_camera_intrinsic(habitat_config),
            bbox=self.bbox,
            get_rgbd=self.get_rgbd,
            get_cam_extrinsic=self.get_cam_extrinsic,
            move_fn=self.move_actions,
            rotate_fn=self.rotate_fn,
            cam_to_agent=cam_to_agent,
            fix_view_level=fix_view_level,
            task_type=task_type,
            lang_desc=lang_desc,
            goal_image=goal_image,
        )

        self.video_frames = []
        self.memory_nav_steps = 0
        self.memory_goal_viz = None
        self.memory_hit_keyframes: set = set()

    def reset_for_new_task(self, new_target: str, new_save_dir: str,
                          task_type: str = "object", lang_desc: str = None,
                          goal_image: np.ndarray = None,
                          carry_robot_poses: bool = True) -> None:
        self.target = new_target
        self.video_frames = []
        self.memory_nav_steps = 0
        self.memory_goal_viz = None
        self.memory_hit_keyframes = set()
        super().reset_for_new_task(new_target, new_save_dir,
                                  task_type=task_type, lang_desc=lang_desc,
                                  goal_image=goal_image,
                                  carry_robot_poses=carry_robot_poses)

    def draw_topdown(self, topdown_image):
        viz = self.memory_goal_viz
        if viz is not None and viz.get("goal") is not None:
            goal = viz["goal"]
            pts = goal.cloud[:: max(1, len(goal.cloud) // 400)]
            for p in pts:
                x, y = self.position_to_topdown(p, topdown_image)
                cv2.circle(topdown_image, (x, y), 2, (255, 0, 255), -1)
            x, y = self.position_to_topdown(goal.center, topdown_image)
            cv2.drawMarker(topdown_image, (x, y), (255, 0, 255), cv2.MARKER_STAR, 28, 3)
            cv2.putText(topdown_image, f"mem inst {goal.instance_id}", (x + 16, y - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
        for pos in self.ft_manager._unreachable_positions:
            x, y = self.position_to_topdown(pos, topdown_image)
            cv2.circle(topdown_image, (x, y), 10, (50, 50, 50), -1)

        if self.detected_objects is not None and len(self.detected_objects) > 0:
            for obj in self.detected_objects:
                obj_pose = obj.centroid
                x, y = self.position_to_topdown(obj_pose, topdown_image)
                status = obj.verification_status
                if status == "unverified":
                    cv2.circle(topdown_image, (x, y), 10, (0, 0, 255), -1)
                elif status == "true_positive":
                    cv2.circle(topdown_image, (x, y), 10, (0, 255, 0), -1)
                elif status == "no_frontier":
                    cv2.line(
                        topdown_image, (x - 7, y - 7), (x + 7, y + 7), (50, 50, 50), 3
                    )
                    cv2.line(
                        topdown_image, (x - 7, y + 7), (x + 7, y - 7), (50, 50, 50), 3
                    )
                elif status == "false_positive":
                    cv2.line(
                        topdown_image, (x - 7, y - 7), (x + 7, y + 7), (0, 0, 255), 3
                    )
                    cv2.line(
                        topdown_image, (x - 7, y + 7), (x + 7, y - 7), (0, 0, 255), 3
                    )

        if self.ft_manager is not None and len(self.ft_manager.valid_frontiers) > 0:
            utilities = [
                ft.utility if ft.utility is not None else 0
                for ft in self.ft_manager.valid_frontiers
            ]
            min_utility = min(utilities)
            max_utility = max(utilities)
            utility_range = (
                max_utility - min_utility if max_utility > min_utility else 1.0
            )
            yellow_red_cmap = LinearSegmentedColormap.from_list(
                "yellow_red", ["#F6FF55", "#FF0202"]
            )

            goal_ft = self.ft_manager.goal_frontier

            for ft in self.ft_manager.valid_frontiers:
                is_memory_ft = bool(getattr(ft, "label", None) and ft.label.startswith("m"))

                util_val = ft.utility if ft.utility is not None else 0.0
                weight = (util_val - min_utility) / utility_range
                color_value = min(weight, 1.0)
                color = yellow_red_cmap(color_value)[:3]

                if goal_ft is not None and ft.id == goal_ft.id:
                    x, y = self.position_to_topdown(ft.pos3d, topdown_image)
                    cv2.circle(topdown_image, (x, y), 15, (0, 255, 0), 8)

                ft_pose = ft.pose6d
                if ft_pose is None:
                    x, y = self.position_to_topdown(ft.pos3d, topdown_image)
                    angle = 0.0
                else:
                    x, y, angle = self.pose_to_topdown(ft_pose, topdown_image)

                if is_memory_ft:
                    arrow_color = MEMORY_HIT_COLOR
                    pts = np.array([
                        [x, y - 12], [x + 10, y], [x, y + 12], [x - 10, y]
                    ], dtype=np.int32)
                    cv2.fillPoly(topdown_image, [pts], arrow_color)
                    cv2.polylines(topdown_image, [pts], True, (0, 0, 0), 1)
                else:
                    arrow_color = (int(color[2] * 255), int(color[1] * 255), int(color[0] * 255))

                cv2.arrowedLine(
                    topdown_image,
                    (int(x - 10 * np.cos(angle)), int(y - 10 * np.sin(angle))),
                    (int(x + 10 * np.cos(angle)), int(y + 10 * np.sin(angle))),
                    arrow_color,
                    6,
                    tipLength=1,
                )

                if util_val < 1e5:
                    util = f"{ft.label or ''} {util_val:.2f}|{int(ft.probability*100)}%" if is_memory_ft else f"{util_val:.2f}|{int(ft.probability*100)}%"
                else:
                    util = f"{ft.label or ''}inf" if is_memory_ft else "inf"

                cv2.putText(
                    topdown_image,
                    util,
                    (x + 10, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    MEMORY_HIT_COLOR if is_memory_ft else (0, 0, 0),
                    1 if not is_memory_ft else 2,
                    cv2.LINE_AA,
                )

        return topdown_image

    def _camera_hfov(self) -> float:
        """Horizontal FOV from the RGB intrinsics"""
        try:
            K = np.asarray(self.cam_intrinsic.intrinsic_matrix, dtype=float)
            hfov = 2.0 * np.arctan2(K[0, 2], K[0, 0])
            if np.isfinite(hfov) and 0.2 < hfov < 3.0:
                return float(hfov)
        except Exception:
            pass
        return float(np.deg2rad(79.0))

    def draw_keyframes(self, topdown_image):

        sm = getattr(self, "scene_memory", None)
        if sm is None or not getattr(sm, "poses", None):
            return topdown_image
        pruned = getattr(sm, "_pruned_indices", None) or set()
        hits = self.memory_hit_keyframes
        floor_tol = float(getattr(sm, "floor_tolerance", float("inf")))
        try:
            cam_z = float(np.linalg.inv(self.get_cam_extrinsic())[2, 3])
        except Exception:
            cam_z = None
        half = 0.5 * self._camera_hfov()

        def wedge(pose, length):
            x, y, angle = self.pose_to_topdown(pose, topdown_image)
            return np.array([
                [x, y],
                [x + length * np.cos(angle - half), y + length * np.sin(angle - half)],
                [x + length * np.cos(angle + half), y + length * np.sin(angle + half)],
            ], dtype=np.int32)

        hit_polys = []
        for i, (pose, entry_type) in enumerate(zip(sm.poses, sm.types)):
            if entry_type != "keyframe" or i in pruned:
                continue
            if cam_z is not None and abs(float(pose[2, 3]) - cam_z) > floor_tol:
                continue
            if i in hits:
                hit_polys.append(wedge(pose, KEYFRAME_HIT_LEN))
                continue
            cv2.polylines(topdown_image, [wedge(pose, KEYFRAME_LEN)], True,
                          KEYFRAME_COLOR, 1, cv2.LINE_AA)
        for pts in hit_polys:
            cv2.fillPoly(topdown_image, [pts], MEMORY_HIT_COLOR)
            cv2.polylines(topdown_image, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)
        return topdown_image

    def draw_custom(self, topdown_image):
        if self.path_to_go is not None and len(self.path_to_go) > 0:
            last_pose = self.path_to_go[-1]

            x, y, angle = self.pose_to_topdown(last_pose, topdown_image)
            cv2.arrowedLine(
                topdown_image,
                (
                    int(x - 10 * np.cos(angle)),
                    int(y - 10 * np.sin(angle)),
                ),
                (
                    int(x + 10 * np.cos(angle)),
                    int(y + 10 * np.sin(angle)),
                ),
                (255, 0, 0),
                6,
                tipLength=1,
            )
            for pose in self.path_to_go:
                position = pose[:3, 3]
                x, y = self.position_to_topdown(position, topdown_image)
                cv2.circle(topdown_image, (x, y), 3, (255, 0, 0), -1)

        return topdown_image

    def update_video(self) -> None:

        self.metrics = self.habitat_env.get_metrics()

        topdown_image = cv2.cvtColor(
            colorize_draw_agent_and_fit_to_height(self.metrics["top_down_map"], 1024),
            cv2.COLOR_BGR2RGB,
        )

        topdown_image = self.draw_keyframes(topdown_image)

        topdown_image = self.draw_custom(topdown_image)

        topdown_image = self.draw_topdown(topdown_image)

        ep = self.habitat_env.current_episode
        task = self.habitat_env.task
        subtask_idx = task.active_subtask_idx if hasattr(task, "active_subtask_idx") else 0
        n_subtasks = len(ep.tasks) if hasattr(ep, "tasks") else "?"
        task_type = ep.tasks[subtask_idx][1] if hasattr(ep, "tasks") and subtask_idx < len(ep.tasks) else ""
        goal_display = self.goal if len(self.goal) <= 30 else self.goal[:27] + "..."
        topdown_image = cv2.putText(
            topdown_image,
            f"Ep {ep.episode_id} | Subtask {subtask_idx+1}/{n_subtasks} ({task_type}) | {goal_display} | Step {self.navigation_steps}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

        bgr, _ = self.get_rgbd()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Draw a black border around the rgb image
        rgb[:5, :, :] = 0
        rgb[-5:, :, :] = 0
        rgb[:, :5, :] = 0
        rgb[:, -5:, :] = 0

        # Write "Camera View" on the rgb image
        cv2.putText(
            rgb,
            "Camera View",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2,
            cv2.LINE_AA,
        )

        som_image = self.last_som_img

        if som_image is not None:
            som_image = np.array(som_image)

            # resize som_image to match rgb
            som_image = cv2.resize(som_image, (rgb.shape[1], rgb.shape[0]))
            som_image_rgb = cv2.cvtColor(som_image, cv2.COLOR_BGR2RGB)

            # Draw a black border around the som image
            som_image_rgb[:5, :, :] = 0
            som_image_rgb[-5:, :, :] = 0
            som_image_rgb[:, :5, :] = 0
            som_image_rgb[:, -5:, :] = 0

            # Write "Frontiers" on the som image
            cv2.putText(
                som_image_rgb,
                "Frontiers",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
                cv2.LINE_AA,
            )
            rgb = cv2.vconcat([rgb, som_image_rgb])

        segm_image = self.segmentation_image
        if segm_image is not None:
            segm_image = cv2.resize(segm_image, (segm_image.shape[1], rgb.shape[0]))
            segm_image = cv2.cvtColor(segm_image, cv2.COLOR_BGR2RGB)

            segm_image[:5, :, :] = 0
            segm_image[-5:, :, :] = 0
            segm_image[:, :5, :] = 0
            segm_image[:, -5:, :] = 0

            cv2.putText(
                segm_image,
                "Segmentation",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
                cv2.LINE_AA,
            )
            rgb = cv2.hconcat([rgb, segm_image])

        mem_panel = self._memory_goal_panel(rgb.shape[0], rgb.shape[1] // 1)
        if mem_panel is not None:
            rgb = cv2.hconcat([rgb, mem_panel])

        topdown_shape = topdown_image.shape
        rgb_shape = rgb.shape

        # If topdown is larger, fill the height of rgb with black, else vice versa
        if topdown_shape[0] > rgb_shape[0]:
            diff = topdown_shape[0] - rgb_shape[0]
            pad_top = diff // 2
            pad_bottom = diff - pad_top
            rgb = cv2.copyMakeBorder(
                rgb, pad_top, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )
        else:
            diff = rgb_shape[0] - topdown_shape[0]
            pad_top = diff // 2
            pad_bottom = diff - pad_top
            topdown_image = cv2.copyMakeBorder(
                topdown_image,
                pad_top,
                pad_bottom,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=[0, 0, 0],
            )
        combined_image = cv2.hconcat([rgb, topdown_image])


        self.video_frames.append(combined_image)

    # Memory goal video overlay
    def set_memory_goal_viz(self, goal, target: str, status: str = "") -> None:
        img = None
        if goal.image is not None:
            img = goal.image.copy()
            if goal.mask_raw is not None and goal.mask_raw.shape == img.shape[:2]:
                overlay = img.copy()
                overlay[goal.mask_raw > 0] = [0, 255, 0]
                img = cv2.addWeighted(img, 0.55, overlay, 0.45, 0)
        self.memory_goal_viz = {"goal": goal, "target": target, "status": status,
                                "image": img}
        self.mark_memory_hit(getattr(goal, "keyframe_idx", None))

    def mark_memory_hit(self, keyframe_idx) -> None:
        if keyframe_idx is not None:
            self.memory_hit_keyframes.add(int(keyframe_idx))

    def update_memory_goal_status(self, status: str) -> None:
        if self.memory_goal_viz is not None:
            self.memory_goal_viz["status"] = status

    def clear_memory_goal_viz(self) -> None:
        self.memory_goal_viz = None

    def _memory_goal_panel(self, height: int, width: int):
        """BGR panel (height x ~width) with the remembered view + captions, or
        None when no memory goal is active."""
        viz = self.memory_goal_viz
        if viz is None:
            return None
        goal = viz["goal"]
        img = viz.get("image")
        if img is None:
            img = np.zeros((240, 320, 3), np.uint8)
        panel = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        scale = height / panel.shape[0]
        panel = cv2.resize(panel, (max(1, int(panel.shape[1] * scale)), height))
        panel[:5, :, :] = 0; panel[-5:, :, :] = 0; panel[:, :5, :] = 0; panel[:, -5:, :] = 0
        tgt = viz["target"] if len(viz["target"]) <= 28 else viz["target"][:25] + "..."
        lines = [
            f"Memory goal: {tgt}",
            f"inst {goal.instance_id}  kf #{goal.keyframe_idx}  conf {goal.confidence:.2f}  "
            f"{len(goal.source_keyframes)} view(s)",
        ]
        if viz.get("status"):
            lines.append(viz["status"])
        band = panel[:14 + 28 * len(lines), :, :]
        band[:] = (band * 0.25).astype(np.uint8)   # darken behind the captions
        for i, line in enumerate(lines):
            cv2.putText(panel, line, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6 if i else 0.7, (255, 0, 255), 2, cv2.LINE_AA)
        return panel

    def get_rgbd(self):
        obs = self.habitat_env.sim.get_sensor_observations()
        img = obs["rgb"]
        depth = obs["depth"]

        if np.max(img) <= 1:
            img = (img * 255).astype(np.uint8)

        if img.shape[2] == 4:
            img = img[:, :, :3]

        return img, depth

    def get_cam_extrinsic(self):
        position_hab = (
            self.habitat_env.sim.get_agent_state().sensor_states["rgb"].position
        )
        rotation_hab = (
            self.habitat_env.sim.get_agent_state().sensor_states["rgb"].rotation
        )
        T = np.eye(4)
        T[:3, :3] = from_habitat_rotation(rotation_hab)
        T[:3, 3] = from_habitat_position(position_hab)
        return np.linalg.inv(T)

    def move_actions(self):
        actions = self.planner.actions
        if actions is None or len(actions) == 0 or actions[0] is None:
            print("No action from planner, stopping.")
            return
        action = actions.pop(0)
        self.habitat_env.step(action)


    def rotate_fn(self):
        self.habitat_env.step("turn_right")

    def step(self, action) -> None:
        """Execute one simulator action."""
        self.habitat_env.step(action)

    @property
    def episode_over(self) -> bool:
        return self.habitat_env.episode_over

    def rotate_step(self) -> None:
        saved = self.rotated_degrees
        self.rotate()
        self.rotated_degrees = saved
        self.memory_nav_steps += 1
        self.update_video()

    def face_xy(self, target_xy) -> int:
        """Turn in place until the camera faces target"""
        from memory.goal_nav import bearing_deg
        W_T_C = np.linalg.inv(self.get_cam_extrinsic())
        ang = bearing_deg(W_T_C, target_xy)
        n_right = int(round(((-ang) % 360.0) / 30.0)) % 12
        for _ in range(n_right):
            self.rotate_step()
        return n_right

    def position_to_topdown(self, position, topdown_image):
        map_size_x, map_size_y, _ = topdown_image.shape
        x_box = [self.bbox[0], self.bbox[1]]
        y_box = [self.bbox[2], self.bbox[3]]
        map_width = x_box[1] - x_box[0]
        map_height = y_box[1] - y_box[0]
        x_ratio = (position[0] - x_box[0]) / (map_width)
        y_ratio = (position[1] - y_box[0]) / (map_height)

        if map_width > map_height:
            x_pixel = int((x_ratio) * map_size_y)
            y_pixel = int((1 - y_ratio) * map_size_x)
        else:
            y_pixel = int((1 - x_ratio) * map_size_x)
            x_pixel = int((1 - y_ratio) * map_size_y)

        return x_pixel, y_pixel

    def pose_to_topdown(self, pose, topdown_image):
        rotation = pose[:3, :3]
        position = pose[:3, 3]
        x_axis = rotation[:, 0]
        angle = np.arctan2(x_axis[1], x_axis[0])

        map_size_x, map_size_y, _ = topdown_image.shape
        x_box = [self.bbox[0], self.bbox[1]]
        y_box = [self.bbox[2], self.bbox[3]]
        map_width = x_box[1] - x_box[0]
        map_height = y_box[1] - y_box[0]
        x_ratio = (position[0] - x_box[0]) / (map_width)
        y_ratio = (position[1] - y_box[0]) / (map_height)

        if map_width > map_height:
            x_pixel = int((x_ratio) * map_size_y)
            y_pixel = int((1 - y_ratio) * map_size_x)
            angle = -angle - np.pi / 2
        else:
            angle = -angle + np.pi
            y_pixel = int((1 - x_ratio) * map_size_x)
            x_pixel = int((1 - y_ratio) * map_size_y)

        return x_pixel, y_pixel, angle
