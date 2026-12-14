import os
import json
import time
import logging
import traceback
import argparse
from typing import Optional, List, Callable
import numpy as np
import torch
import open3d as o3d
import cv2
from vlm.utils import (
    detect_frontiers_with_descriptions,
    segment_target_object,
    detect_target_object,
    verify_image_goal,
    COMPOSITIONS,
    COMPRESSION,
)

from sklearn.cluster import DBSCAN
from scipy.spatial.transform import Rotation as R

# FrontierNet
from frontier.detector import FrontierDetector
from frontier.frontier import Frontier
from frontier.model.predict import load_model
from utils.frontier_utils import read_config_yaml, draw_marks

# Mapping
from mapping.wavemap import WaveMapper

# Frontier Manager
from frontier.manager import FrontierManager
from nav.detected_object import DetectedObject

np.set_printoptions(precision=3, suppress=True)

# Guards for Isaac Sim imports
from planner.planner_base import PlannerBase
try:
    from planner.pointnav_planner import PointnavPlanner
except ModuleNotFoundError as e:
    if e.name is None or e.name.split(".")[0] not in ("habitat", "habitat_baselines"):
        raise
    PointnavPlanner = None
from utils.geometry import is_same_pose, pose_difference


class NavigationAgent:
    """
    A lightweight wrapper for the navigation loop and state.
    """

    # ---------- constants / defaults ----------
    REFRESH_RATE = 50  # Hz
    VOX_SIZE = 0.1

    def __init__(
        self,
        args: argparse.Namespace,
        target: str,
        planner: PlannerBase,
        cam_intrinsic: np.ndarray,
        save_dir: str,
        bbox: List[float],
        get_rgbd: Callable,
        get_cam_extrinsic: Callable,
        move_fn: Callable,
        rotate_fn: Callable,
        cam_to_agent: np.ndarray = np.eye(4),
        fix_view_level = False,
        task_type: str = "object",
        lang_desc: str = None,
        goal_image: np.ndarray = None,
    ) -> None:

        self.args = args
        self.goal = target
        self.task_type = task_type
        self.lang_desc = lang_desc
        self.goal_image = goal_image
        self.bbox = bbox
        self.cam_intrinsic = cam_intrinsic
        self.save_dir = save_dir
        self.C_T_R = cam_to_agent

        self.get_rgbd = get_rgbd
        self.get_cam_extrinsic = get_cam_extrinsic
        self.move_simulation = move_fn
        self.rotate_simulation = rotate_fn

        self.planner: PlannerBase = planner
        # Config
        self.config = read_config_yaml(args.config)
        # --save-images: write the per-step debug PNGs and navigation_state.json.
        self.save_images: bool = bool(getattr(args, "save_images", False))
        self.predict_interval: int = int(self.config.get("predict_interval", 6))
        self.plan_interval: int = int(self.config.get("plan_interval", 15))
        self.map_interval: int = int(self.config.get("map_interval", 6))
        self.map_loop: int = 0
        self.termination_threshold: float = float(
            self.config.get("termination_threshold", 0.7)
        )
        self.success_threshold: float = float(self.config.get("success_threshold", 1.0))
        self.reach_object_horizontal: bool = bool(
            self.config.get("reach_object_horizontal", False)
        )
        self.segmentation_source: str = self.config.get("segmentation_source", "sam3")
        self.probabilities_source: str = self.config.get(
            "probabilities_source", "gemini-2.5-flash"
        )
        self.detection_source: str = self.config.get(
            "detection_source", "gemini-2.5-flash"
        )

        # Frontier, mapping, detector
        self.mapper: Optional[WaveMapper] = None
        self.ft_manager: Optional[FrontierManager] = None
        self.ft_detector: Optional[FrontierDetector] = None
        self.VOX_SIZE = float(self.config.get("voxel_size", 0.1))

        self.use_map = bool(self.config.get("use_free_grid", True)
                            or self.config.get("use_occ_grid", True))

        # Path & motion tracking
        self.path_to_go: List[np.ndarray] = []
        self.move_enough: bool = True
        self.last_W_T_C2: np.ndarray = np.eye(4)

        self.rotated_degrees = 0
        self._lockin_best_dist = float("inf")   # best distance achieved toward locked-in object
        self._lockin_stall_counter = 0           # steps without improving by > 0.05 m


        self.logs_dir = os.path.join(save_dir, "logs")
        self.viz_dir  = os.path.join(save_dir, "viz")

        self.vlm_log_file        = os.path.join(self.logs_dir, "vlm_log.txt")
        self.logging_file        = os.path.join(self.logs_dir, "navigation_log.txt")
        self.json_path           = os.path.join(self.logs_dir, "navigation_state.json") if self.save_images else None
        self.path_taken_file     = os.path.join(save_dir, "navigation_path.npy")

        self.composition_dir = os.path.join(self.viz_dir, "composition")
        self.som_dir         = os.path.join(self.viz_dir, "som")
        self.termination_dir = os.path.join(self.viz_dir, "termination")
        self.segmentation_dir = os.path.join(self.viz_dir, "segmentation")
        self.depth_seg_dir   = os.path.join(self.viz_dir, "depth_segmentation")

        self.planner.logging_file = self.logging_file

        # Create dir tree
        os.makedirs(self.logs_dir, exist_ok=True)
        self._make_viz_dirs(clear=True)

        self.last_rgb = None
        self.last_som_img = None
        self.last_som_info = None
        self.path_taken = []

        # Stuck recovery
        self.stuck_counter = 0
        self.frozen_counter = 0
        self.robot_stuck_steps = int(self.config.get("robot_stuck_steps", 0))
        self.robot_stuck_radius = float(self.config.get("robot_stuck_radius", 0.5))
        self.robot_stuck_recoveries = int(self.config.get("robot_stuck_recoveries", 2))
        self._recent_positions = []
        self._stuck_recoveries = 0
        self.stuck_recovery_steps = int(self.config.get("stuck_recovery_steps", 0))

        # Reset the files
        open(self.vlm_log_file, "w").close()
        open(self.logging_file, "w").close()

        self.n_images = int(self.config.get("n_images", 6))

        try:
            self.composition_dims = COMPOSITIONS[self.n_images]
        except KeyError:
            raise ValueError(
                f"Unsupported n_images: {self.n_images}. Supported values are: {list(COMPOSITIONS.keys())}"
            )

        self.segmentation_image = None
        self.composition_images = []
        self.termination_images = []
        self.composition_depths = []
        self.composition_viewpoints = []
        self.detected_objects = []
        self.goal_object = None
        self.appoaching_object = False

        self.optimal_path_length = float("inf")

        self.pure_exploration = (
            True if self.config.get("seeking_weight", 0.0) == 0.0 else False
        )
        self.detect_target = True

        self.navigation_steps = -1
        self.emergency_rotation = False
        self.fix_view_level = fix_view_level
        self.timings = {}

        # Memory
        self.scene_memory = None
        self._ft_to_sm_idx: dict[int, int] = {}

        self.frontier_stats = self._empty_frontier_stats()

    @property
    def is_description(self) -> bool:
        return self.task_type == "description"

    @property
    def goal_prompt(self) -> str:
        """Return the VLM-facing goal string based on task type."""
        if self.is_description and self.lang_desc:
            return self.lang_desc
        return self.goal

    # ---------- main navigation logic ----------

    def initialize(self) -> None:
        assert self.ft_manager is not None and (self.mapper is not None or not self.use_map)

        self.max_steps = self.args.max_steps
        self.start_time = time.time()

        # Initial mapping (one frame) to bootstrap map
        rgb, depth0 = self.get_rgbd()

        self.segmentation_image = self.compose_images([rgb] * self.n_images)
        self.last_som_img = rgb.copy()

        C2_T_W = self.get_cam_extrinsic()
        W_T_C2 = np.linalg.inv(C2_T_W)

        if self.use_map:
            self.mapper.insert_depth_to_buffer(
                depth=depth0, transform=W_T_C2
            )  # camera IN world frame
            self.log("info", self.logging_file, "Initial mapping round started.")

            self.mapper.integrate_from_buffer()
            self.mapper.interpolate_occupancy_grid()
            og = self.mapper.get_occupancy_grid()
            self.ft_manager.update_map(free_map=og["free"], occ_map=og["occupied"])

        self.poses = [W_T_C2.copy()]

        self.is_pointnav = (PointnavPlanner is not None
                            and isinstance(self.planner, PointnavPlanner))

    def _make_viz_dirs(self, clear: bool = False) -> None:
        if not self.save_images:
            return
        for dir_path in [
            self.composition_dir, self.som_dir, self.segmentation_dir,
            self.termination_dir, self.depth_seg_dir,
        ]:
            os.makedirs(dir_path, exist_ok=True)
            if clear:
                for f in os.listdir(dir_path):
                    os.remove(os.path.join(dir_path, f))

    def navigation(self) -> None:
        """
        Main navigation loop.
        """
        navigation_start = time.time()
        sam_time = 0.0
        frontier_time = 0.0
        
        self.navigation_steps += 1
        C2_T_W = self.get_cam_extrinsic()
        W_T_C2 = np.linalg.inv(C2_T_W)
        self.poses.append(W_T_C2.copy())

        self.planner.nav_level = W_T_C2[2, 3] - self.C_T_R[2, 3]
        self.ft_manager.planner.nav_level = W_T_C2[2, 3] - self.C_T_R[2, 3]

        if self.fix_view_level:
            self.ft_detector.fix_view_level(
                np.linalg.inv(self.get_cam_extrinsic())[2, 3])

        self.log(
            "info",
            self.logging_file,
            f" -------Current navigation step: {self.navigation_steps} -------",
        )

        if self.navigation_steps >= self.max_steps:
            self.log(
                "info", self.logging_file, "Maximum steps reached, navigation finished."
            )
            return False, "max_steps_reached"

        rgb, depth = self.get_rgbd()

        # Always keep the latest n_images for termination
        if len(self.termination_images) == self.n_images:
            self.termination_images.pop(0)

        self.composition_images.append(rgb)
        self.termination_images.append(rgb)
        self.composition_depths.append(depth)
        self.composition_viewpoints.append(W_T_C2.copy())

        if (
            self.detect_target
            and len(self.composition_images) == self.n_images
            and self.ft_manager.object_lockin is None
        ):
            start_segm = time.time()

            rgb_composition = self.compose_images(self.composition_images)

            if self.save_images:
                composition_save_path = os.path.join(
                    self.composition_dir, f"composition_step_{self.navigation_steps}.png"
                )
                cv2.imwrite(
                    composition_save_path,
                    cv2.cvtColor(rgb_composition, cv2.COLOR_RGB2BGR),
                )

            for _ in range(3):
                try:
                    start_sam = time.time()
                    response = segment_target_object(
                        rgb_composition=rgb_composition,
                        n_images=self.n_images,
                        target_object=self.goal_prompt,
                        segmentation_model=self.segmentation_source,
                        is_description=self.is_description,
                        object_category=self.goal,
                    )
                    end_sam = time.time()
                    if "sam" not in self.timings:
                        self.timings["sam"] = {"total_time": 0.0, "calls": 0}
                    self.timings["sam"]["total_time"] += (end_sam - start_sam)
                    self.timings["sam"]["calls"] += 1
                    sam_time = (end_sam - start_sam)
                    break

                except Exception as e:
                    self.log(
                        "error",
                        self.logging_file,
                        f"Error during target object detection: {e}",
                    )

                    response = None

                    if "exhausted" in str(e).lower() or "429" in str(e):
                        self.log(
                            "info",
                            self.logging_file,
                            "VLM rate limited (429); retrying in 15 s.",
                        )
                        time.sleep(15.0)

                    elif "permission denied" in str(e).lower() or "403" in str(e):
                        self.log(
                            "info",
                            self.logging_file,
                            "Account banned. Ending navigation.",
                        )
                        raise Exception("Account banned.")

                    else:
                        time.sleep(15.0)

            if response is None or len(response) != 2 or len(response[0]) == 0:
                self.log(
                    "info",
                    self.logging_file,
                    f"No masks returned.",
                )
                self.segmentation_image = rgb_composition.copy()
            else:
                masks, image = response

                self.segmentation_image = np.array(image.copy())
                if self.save_images:
                    segmentation_save_path = os.path.join(
                        self.segmentation_dir,
                        f"segmentation_step_{self.navigation_steps}.png",
                    )
                    segm_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGBA2BGR)
                    cv2.imwrite(segmentation_save_path, segm_image)

                depth_compositions = {}

                for mask in masks:
                    image_index = mask["image_index"]
                    mask_depth = self.composition_depths[image_index]
                    viewpoint = self.composition_viewpoints[image_index]

                    obj = DetectedObject.from_mask(
                        mask=mask,
                        depth=mask_depth,
                        viewpoint=viewpoint,
                        intrinsic_mat=self.cam_intrinsic.intrinsic_matrix,
                    )

                    self.detected_objects.append(obj)

                    # For debugging
                    depth_image = (mask_depth * 1000).astype(np.uint16)
                    if depth_compositions.get(image_index) is None:
                        depth_compositions[image_index] = depth_image
                    else:
                        depth_compositions[image_index] += depth_image

                self.merge_objects()

                if self.detected_objects:
                    new_ids = self.ft_manager.add_robot_poses([W_T_C2])
                    self.ft_manager.add_objects(
                        objects=self.detected_objects, parent_ids=new_ids
                    )
                    self.ft_manager.filter_frontiers()

                if self.save_images:
                    # Save depth segmentation visualizations
                    depth_segmentation_save_path = os.path.join(
                        self.depth_seg_dir,
                        f"depth_segmentation_step_{self.navigation_steps}.png",
                    )
                    depth_images = []
                    for i in range(self.n_images):
                        if depth_compositions.get(i) is not None:
                            depth_img = depth_compositions[i]
                        else:
                            depth_img = np.zeros_like(
                                self.composition_depths[i], dtype=np.uint16
                            )
                        depth_colormap = cv2.applyColorMap(
                            cv2.convertScaleAbs(depth_img, alpha=0.03),
                            cv2.COLORMAP_JET,
                        )
                        depth_images.append(depth_colormap)
                    depth_composition = self.compose_images(depth_images, compress=False)
                    cv2.imwrite(depth_segmentation_save_path, depth_composition)

                with open(self.vlm_log_file, "a") as log_f:
                    log_f.write(
                        str(self.navigation_steps)
                        + "\t"
                        + str(self.segmentation_source)
                        + "\tSegmentation\tMasks: "
                        + str(len(masks))
                        + " Objects: "
                        + str(len(self.detected_objects))
                        + "\n"
                    )

                self.log(
                    "info",
                    self.logging_file,
                    f"Target object detection - masks obtained: {len(masks)}. Detected objects so far: {len(self.detected_objects)}",
                )

            self.composition_images = []
            self.composition_depths = []
            self.composition_viewpoints = []
            end_segm = time.time()
            if "total_segmentation" not in self.timings:
                self.timings["total_segmentation"] = {"total_time": 0.0, "calls": 0}
            self.timings["total_segmentation"]["total_time"] += (end_segm - start_segm)
            self.timings["total_segmentation"]["calls"] += 1
        
        no_more_frontier = (
            len(self.ft_manager.valid_frontiers) == 0 and self.navigation_steps > 10
        )

        reach_next_update = len(self.path_to_go) == 0 or (
            (self.navigation_steps - 1) % self.predict_interval == 0
        )
        

        if (
            self.emergency_rotation  # When doing lifesaving rotation, check on every step
            or self.ft_manager.object_lockin is None
            and (no_more_frontier or reach_next_update)
        ):
            # Frontier update from the current camera view.
            frgb, fdepth = self.get_rgbd()
            _, frontier_time = self.update_frontiers_from_view(
                frgb, fdepth, self.get_cam_extrinsic(), robot_W_T_C=W_T_C2)

        # When to update map
        if self.use_map:
            self.map_loop += 1
            if self.map_loop >= self.map_interval:
                mapping_start = time.time()
                self.mapper.integrate_from_buffer()
                self.mapper.interpolate_occupancy_grid()
                og = self.mapper.get_occupancy_grid()
                self.ft_manager.update_map(free_map=og["free"], occ_map=og["occupied"])
                mapping_end = time.time()
                if "mapping_update" not in self.timings:
                    self.timings["mapping_update"] = {"total_time": 0.0, "calls": 0}
                self.timings["mapping_update"]["total_time"] += (mapping_end - mapping_start)
                self.timings["mapping_update"]["calls"] += 1
                self.map_loop = 0

        self.ft_manager.gain_adjustment()
        self.ft_manager.filter_frontiers()
        self.ft_manager.merge_frontiers()
        self.ft_manager.filter_frontiers()
        self.ft_manager.update_utility(current_pos=W_T_C2[:3, 3])
        self._reconcile_frontier_merges()
        self._sync_sm_with_manager()

        if (
            self.ft_manager.valid_frontiers is None
            or len(self.ft_manager.valid_frontiers) == 0
        ):
            self.log(
                "info", self.logging_file, "No frontiers, adding rotation frontiers..."
            )
            self.ft_manager.add_rotation_frontiers(W_T_C=W_T_C2)
            self.emergency_rotation = True
            if (
                self.ft_manager.valid_frontiers is None
                or len(self.ft_manager.valid_frontiers) == 0
            ):
                self.log("info", self.logging_file, "Still no frontiers, rotating...")
                reach_next_update = False
                self.move_enough = False

                if self.rotate() >= 360:
                    keep_rotating = self.ft_manager.next_emergency_rotation()
                    if not keep_rotating:
                        self.log(
                            "info",
                            self.logging_file,
                            "Maximum emergency rotations reached, ending navigation.",
                        )
                        return False, "no_frontiers"
                    else:
                        self.log(
                            "info",
                            self.logging_file,
                            "Relaxed gain threshold, continuing emergency rotations.",
                        )
                        self.rotated_degrees = 0
        else:
            if self.emergency_rotation:
                self.log(
                    "info",
                    self.logging_file,
                    "Frontiers found, ending emergency rotation.",
                )
            self.emergency_rotation = False
            self.rotated_degrees = 0
            self.ft_manager.reset_emergency_rotation()

        # Replan if needed
        if self.is_pointnav or (reach_next_update and self.move_enough):
            self.log("info", self.logging_file, "Replanning...")
            logging.debug(f"Replanning (interval={self.plan_interval}).")

            pointnav_start = time.time()
            self.path_to_go = (
                self.ft_manager.plan_path_to_goal(W_T_C2, depth=depth, use_graph=False)
                or []
            )
            pointnav_end = time.time()
            if "pointnav_planning" not in self.timings:
                self.timings["pointnav_planning"] = {"total_time": 0.0, "calls": 0}
            self.timings["pointnav_planning"]["total_time"] += (pointnav_end - pointnav_start)
            self.timings["pointnav_planning"]["calls"] += 1

            if self.ft_manager.current_goal_ft_id is not None:
                goal_frontier = self.ft_manager.get_frontier(
                    self.ft_manager.current_goal_ft_id
                )

                if goal_frontier.is_object:
                    self.goal_object = goal_frontier.linked_object

            if self.path_to_go:
                self.log(
                    "info",
                    self.logging_file,
                    f"Path to goal found with {len(self.path_to_go)} steps.",
                )
                self.move_enough = False
            else:
                self.path_to_go = []
                self.move_enough = True  # try again next cycle

        # Check if reached target viewpoint
        if self.ft_manager.object_lockin is None and self.goal_object is not None:

            # If planning failed and path is empty, consider reached to trigger detection
            if self.ft_manager.current_goal_pose is None:
                reached = len(self.path_to_go) == 0

            else:
                trans_diff, rot_diff = pose_difference(
                    self.ft_manager.current_goal_pose.reshape(1, 4, 4),
                    W_T_C2.reshape(1, 4, 4),
                )

                self.log(
                    "info",
                    self.logging_file,
                    f"Approaching object viewpoint. Trans diff: {trans_diff[0, 0]:.2f} m, Rot diff: {rot_diff[0, 0]:.2f}",
                )

                same_pose = is_same_pose(
                    self.ft_manager.current_goal_pose,
                    W_T_C2,
                    trans_thre=0.2,
                    rot_thre=0.2,
                )

                reached = same_pose or len(self.path_to_go) == 0

            if (
                self.reach_object_horizontal
                and not reached
                and getattr(self.goal_object, "centroid", None) is not None
            ):
                horiz = float(
                    np.linalg.norm(
                        (np.asarray(self.goal_object.centroid, dtype=float)
                         - W_T_C2[:3, 3])[:2]
                    )
                )
                if horiz <= self.ft_manager.object_view_distance:
                    reached = True

            if reached:
                self.log(
                    "info",
                    self.logging_file,
                    f"Reached object viewpoint, performing target object detection.",
                )

                if (
                    self.reach_object_horizontal
                    and getattr(self.goal_object, "centroid", None) is not None
                ):
                    _delta = (np.asarray(self.goal_object.centroid, dtype=float)
                              - W_T_C2[:3, 3])
                    _fwd = W_T_C2[:3, 2]
                    _ang = float(np.degrees(
                        np.arctan2(_delta[1], _delta[0])
                        - np.arctan2(_fwd[1], _fwd[0])
                    ))
                    _n_right = int(round(((-_ang) % 360.0) / 30.0)) % 12
                    if _n_right:
                        self.log(
                            "info", self.logging_file,
                            f"Facing object before detection: turning "
                            f"{_n_right * 30} deg right (bearing {_ang:.0f} deg off).",
                        )
                        _saved_rot = self.rotated_degrees
                        for _ in range(_n_right):
                            self.rotate()
                        self.rotated_degrees = _saved_rot
                        _rgb_face, _ = self.get_rgbd()
                        if len(self.termination_images) == self.n_images:
                            self.termination_images.pop(0)
                        self.termination_images.append(_rgb_face)
                        W_T_C2 = np.linalg.inv(self.get_cam_extrinsic())

                probability, reason = self.verify_target_at_goal(
                    self.termination_images,
                )
                if probability is None:
                    pass  # no valid VLM response (logged); goal frontier is dropped below
                else:
                    # Check termination condition
                    if probability >= self.termination_threshold:
                        self.goal_object.verification_status = "true_positive"
                        self.log(
                            "info",
                            self.logging_file,
                            f"Object found with probability {probability}. Approaching object.",
                        )
                        self.ft_manager.lock_into_object(self.goal_object)
                        self._lockin_best_dist = float("inf")
                        self._lockin_stall_counter = 0
                        self.path_to_go = (
                            self.ft_manager.plan_path_to_goal(
                                W_T_C2, depth=depth, use_graph=False
                            )
                            or []
                        )
                    else:
                        self.goal_object.is_valid = False
                        self.goal_object.verification_status = "false_positive"
                        self.log(
                            "info",
                            self.logging_file,
                            f"Object not found (probability {probability}), continuing exploration.",
                        )

                # remove the current goal frontier to avoid repeated checks
                self.goal_object.frontier.set_invalid()
                _cur_gid = self.ft_manager.current_goal_ft_id
                if _cur_gid is not None:
                    _cur_gft = self.ft_manager.get_frontier(_cur_gid)
                    if _cur_gft is not None:
                        _cur_gft.set_invalid()
                self.goal_object = None
                self.ft_manager.filter_frontiers()
                reach_next_update = True
                self.move_enough = True

        if self.ft_manager.object_lockin is not None:
            object_pos = self.ft_manager.object_lockin.centroid
            delta = object_pos - W_T_C2[:3, 3]
            dist = float(np.linalg.norm(delta[:2] if self.reach_object_horizontal
                                        else delta))

            self.log(
                "info",
                self.logging_file,
                f"Approaching locked-in object. Distance to object center: {dist:.2f} m",
            )

            if len(self.path_to_go) == 0 or dist < self.success_threshold:
                self.log(
                    "info",
                    self.logging_file,
                    f"Reached object, navigation finished successfully.",
                )
                return False, "object_found"

            # Stall detection no move larger than 0.05m
            if dist < self._lockin_best_dist - 0.05:
                self._lockin_best_dist = dist
                self._lockin_stall_counter = 0
            else:
                self._lockin_stall_counter += 1
                if self._lockin_stall_counter >= 30:
                    self.log(
                        "info",
                        self.logging_file,
                        f"Lock-in stall: no progress toward object for {self._lockin_stall_counter} steps "
                        f"(best dist={self._lockin_best_dist:.2f} m, current={dist:.2f} m). "
                        f"Abandoning lock-in, resuming exploration.",
                    )
                    self.ft_manager.object_lockin.frontier.set_invalid()
                    self.ft_manager.object_lockin = None
                    self.goal_object = None
                    self._lockin_best_dist = float("inf")
                    self._lockin_stall_counter = 0
                    self.ft_manager.filter_frontiers()
                    reach_next_update = True
                    self.move_enough = True

        navigation_end = time.time() - frontier_time - sam_time 
        if "navigation_step" not in self.timings:
            self.timings["navigation_step"] = {"total_time": 0.0, "calls": 0}
        self.timings["navigation_step"]["total_time"] += (navigation_end - navigation_start)
        self.timings["navigation_step"]["calls"] += 1
        
        # Persist state snapshot
        if self.json_path:
            self.ft_manager.write_to_file(file_path=self.json_path)

        # Execute one movement step if path exists
        if self.path_to_go:
            logging.debug("Moving along the path.")
            self.move(steps=1)

        if np.allclose(W_T_C2[:3, 3], self.last_W_T_C2[:3, 3]):
            self.stuck_counter += 1

            if self.stuck_counter == 200:
                self.log(
                    "info",
                    self.logging_file,
                    "Robot stuck detected after 200 steps, ending navigation.",
                )
                return False, "robot_stuck"

            if (self.stuck_recovery_steps > 0
                    and self.stuck_counter == self.stuck_recovery_steps):
                self.log(
                    "info",
                    self.logging_file,
                    f"No translation for {self.stuck_counter} steps: requesting a "
                    "keyframe replay from the driver (robot_stuck at 200 if it does not help).",
                )
                return True, "stuck_recovery"
        else:
            self.stuck_counter = 0

        # catches oscillation
        if self.robot_stuck_steps > 0:
            cur_xy = W_T_C2[:2, 3].copy()
            self._recent_positions.append(cur_xy)
            if len(self._recent_positions) > self.robot_stuck_steps:
                self._recent_positions.pop(0)
                anchor = self._recent_positions[0]
                if all(np.linalg.norm(p - anchor) < self.robot_stuck_radius
                       for p in self._recent_positions):
                    self._stuck_recoveries += 1
                    if self._stuck_recoveries > self.robot_stuck_recoveries:
                        self.log(
                            "info",
                            self.logging_file,
                            f"Robot made <{self.robot_stuck_radius}m of progress "
                            f"in {self.robot_stuck_steps} steps and "
                            f"{self.robot_stuck_recoveries} recoveries failed, "
                            "ending navigation.",
                        )
                        return False, "robot_stuck"
                    # Recovery
                    gid = self.ft_manager.current_goal_ft_id
                    gf = self.ft_manager.frontiers.get(gid) if gid is not None else None
                    self.log(
                        "info",
                        self.logging_file,
                        f"Robot stuck (<{self.robot_stuck_radius}m in "
                        f"{self.robot_stuck_steps} steps); recovery "
                        f"{self._stuck_recoveries}/{self.robot_stuck_recoveries}: "
                        f"retiring goal frontier {gid} and replanning.",
                    )
                    if gf is not None:
                        if gf.pos3d is not None:
                            self.ft_manager._unreachable_positions.append(gf.pos3d)
                        self.ft_manager.remove_frontiers([gid], planning_failure=True)
                    self.path_to_go = []
                    self.move_enough = True
                    self._recent_positions = []
                    self.rotate()

        if is_same_pose(W_T_C2, self.last_W_T_C2):
            self.frozen_counter += 1

            if self.stuck_counter % 5 == 0:
                self.log(
                    "info",
                    self.logging_file,
                    f"Robot frozen for {self.frozen_counter} steps.",
                )
                reach_next_update = True
                self.move_enough = True
                self.path_to_go = []
                self.rotate()

        else:
            self.frozen_counter = 0
    
        return True, "continue_navigation"

    def _next_path_pose(self) -> np.ndarray:
        """Consume and return the next path pose one per step."""
        return self.path_to_go.pop(0)

    def move(self, steps: int) -> None:
        """
        Execute up to `steps` motions along the path, acquire depth, and update mapper & manager.
        """
        self.rotated_degrees = 0

        if not self.path_to_go:
            self.log("info", self.logging_file, "No path to follow.")
            return

        for _ in range(steps):
            if not self.path_to_go:
                self.log("info", self.logging_file, "Path exhausted.")
                break

            if not self.is_pointnav:
                self.next_W_T_C = self._next_path_pose()

            self.move_simulation()

            # Capture new depth
            _, depth = self.get_rgbd()

            # Insert into mapper
            C2_T_W = self.get_cam_extrinsic()
            W_T_C2 = np.linalg.inv(C2_T_W)

            if self.use_map:
                self.mapper.insert_depth_to_buffer(depth=depth, transform=W_T_C2)

            # If we truly moved, update path bookkeeping
            if not is_same_pose(self.last_W_T_C2, W_T_C2):
                self.last_W_T_C2 = W_T_C2.copy()
                if self.ft_manager is not None:
                    self.ft_manager.add_robot_poses([W_T_C2])
                self.move_enough = True

        # Add to path taken file
        try:
            self.path_taken.append(W_T_C2.copy())
            np.save(
                self.path_taken_file,
                np.array(self.path_taken, dtype=object),
                allow_pickle=True,
            )
        except Exception as e:
            self.log("error", self.logging_file, f"Error saving path taken: {e}")


    def update_frontiers_from_view(self, rgb, depth, C2_T_W, robot_W_T_C=None, tag=""):
        """Frontier update: FrontierNet detection, anchoring, Set-of-Marks VLM
        scoring and storing entries in scene memory.
        """
        W_T_C2 = np.linalg.inv(C2_T_W)
        if robot_W_T_C is None:
            robot_W_T_C = W_T_C2
        full_frontier_start = time.time()
        self.log("info", self.logging_file, "Updating frontiers.")

        ft_start = time.time()
        # Frontier detection + anchoring
        self.ft_detector.detect(
            rgb=rgb,
            depth=depth,
            df_normalizer=self.config.get("df_normalizer", 10),
            df_thr=self.config.get("df_thr", 0.3),
        )
        ft_list = self.ft_detector.anchor_fts(depth=depth, extrinsic=C2_T_W)
        ft_end = time.time()
        if "frontier_detection" not in self.timings:
            self.timings["frontier_detection"] = {"total_time": 0.0, "calls": 0}
        self.timings["frontier_detection"]["total_time"] += (ft_end - ft_start)
        self.timings["frontier_detection"]["calls"] += 1
        self.frontier_stats["detector_calls"] += 1
        _n_det = len(ft_list) if ft_list else 0
        self.frontier_stats["detected"] += _n_det
        if _n_det == 0:
            self.frontier_stats["empty_calls"] += 1

        if ft_list is not None and len(ft_list) > 0:
            for i, ft in enumerate(ft_list):
                ft.label = chr(65 + i) if i < 26 else str(i)  # A-Z, then 0, 1, 2...

                if hasattr(self.planner, "snap_point"):
                    ft.pos3d = self.planner.snap_point(ft.pos3d)
                    ft.pos3d[2] += self.C_T_R[1, 3]  # adjust for camera height

        # Add into manager
        if ft_list is not None:
            new_ids = self.ft_manager.add_robot_poses([robot_W_T_C])
            self.ft_manager.add_frontiers(frontiers=ft_list, parent_ids=new_ids)
            self.ft_manager.filter_frontiers()
            self.ft_manager.gain_adjustment()
            self.ft_manager.filter_frontiers()

        # Remove the frontiers that are not valid
        if ft_list is not None and len(ft_list) > 0:
            ft_list = [ft for ft in ft_list if ft.is_valid]

        if not self.pure_exploration and ft_list is not None and len(ft_list) > 0:

            # visualize and save marks
            image_prompt, labels, unmarked_image = self.ft_detector.get_SoM_img(
                ft_list=ft_list, radius=20, alpha=0.5,
            )

            if self.save_images:
                som_save_path = os.path.join(
                    self.som_dir, f"som_{tag}step_{self.navigation_steps}.png"
                )
                cv2.imwrite(
                    som_save_path, cv2.cvtColor(image_prompt, cv2.COLOR_RGB2BGR)
                )

            self.last_som_img = image_prompt.copy()
            self.last_som_info = {"step": self.navigation_steps, "labels": list(labels), "scores": {}}

            desc_map: dict = {}
            attempts = 0
            while attempts < 3:
                try:
                    som_start = time.time()
                    success, probabilities, desc_map, raw_response = detect_frontiers_with_descriptions(
                        rgb_image=image_prompt,
                        labels=labels,
                        target_object=self.goal_prompt,
                        vlm_model=self.probabilities_source,
                        is_description=self.is_description,
                        with_descriptions=self.scene_memory is not None,
                        goal_image=self.goal_image if self.task_type == "image" else None,
                    )
                    som_end = time.time()
                    if "vlm_probabilities" not in self.timings:
                        self.timings["vlm_probabilities"] = {"total_time": 0.0, "calls": 0}
                    self.timings["vlm_probabilities"]["total_time"] += (som_end - som_start)
                    self.timings["vlm_probabilities"]["calls"] += 1


                    if not success or not probabilities:
                        self.log(
                            "error",
                            self.logging_file,
                            f"Invalid or unexpected response from VLM. {raw_response}",
                        )
                        attempts += 1
                        continue

                    self.log(
                        "info",
                        self.logging_file,
                        f"{len(ft_list)} frontiers detected. {len(probabilities)} with probabilities.",
                    )
                    with open(self.vlm_log_file, "a") as log_f:
                        log_f.write(
                            f"{self.navigation_steps}\t{self.probabilities_source}"
                            f"\tFrontiers\t{probabilities}\n"
                            f"{self.navigation_steps}\t{self.probabilities_source}"
                            f"\tFrontierDescriptions\t{desc_map}\n"
                        )

                    label_to_ft = {ft.label: ft for ft in ft_list}
                    for label in labels:
                        ft = label_to_ft.get(label)
                        if ft is None:
                            continue
                        if label in probabilities:
                            prob_val = probabilities[label][0]
                            ft.probability = float(prob_val[0]) if isinstance(prob_val, (list, tuple)) else float(prob_val)
                            ft.justification = probabilities[label][1]
                        else:
                            ft.probability = 0.5
                            ft.justification = "Failed to get probability from VLM."
                        self.last_som_info["scores"][label] = (ft.probability, str(ft.justification))
                    break

                except Exception as e:
                    self.log(
                        "error",
                        self.logging_file,
                        f"Failed to get frontier probabilities from VLM. {e}",
                    )

                    if "exhausted" in str(e).lower() or "429" in str(e):
                        self.log(
                            "info",
                            self.logging_file,
                            "VLM rate limited (429); retrying in 15 s.",
                        )
                        attempts += 1
                        time.sleep(15.0)

                    elif "permission denied" in str(e).lower() or "403" in str(e):
                        self.log(
                            "info",
                            self.logging_file,
                            "Account banned. Ending navigation.",
                        )
                        raise Exception("Account banned.")

                    else:
                        attempts += 1
                        time.sleep(15.0)

            # Store frontier entries in scene memory
            if self.scene_memory is not None and desc_map:
                try:
                    real_fts = [f for f in ft_list if not f.is_object]
                    unmarked_arr = np.array(unmarked_image)
                    _model_w, _model_h = self.ft_detector.img_size_model
                    for ft in real_fts:
                        ft_id = getattr(ft, "id", None)
                        if ft_id is not None and ft_id in self._ft_to_sm_idx:
                            continue
                        entry = desc_map.get(ft.label) or {
                            "description": f"unexplored space towards frontier {ft.label}",
                            "keywords": [],
                        }
                        description = entry["description"]
                        keywords = entry.get("keywords", [])
                        px = int(ft.pixel_pos[0] * _model_w)
                        py = int(ft.pixel_pos[1] * _model_h)
                        ft_img_bgr = draw_marks(
                            cv2.cvtColor(unmarked_arr, cv2.COLOR_RGB2BGR),
                            points=[(px, py)],
                            labels=[ft.label],
                            radius=20,
                            alpha=0.5,
                        )
                        ft_img = cv2.cvtColor(ft_img_bgr, cv2.COLOR_BGR2RGB)
                        mem_idx = self.scene_memory.add_frontier(
                            rgb=ft_img,
                            depth=depth,
                            pose=W_T_C2,
                            description=description,
                            frontier_pos3d=ft.pos3d,
                            frontier_pose6d=getattr(ft, "pose6d", None),
                            u_gain=float(getattr(ft, "u_gain", None) or getattr(ft, "gain", 0.0) or 0.0),
                            keywords=keywords,
                        )
                        if mem_idx >= 0:
                            if ft_id is not None:
                                self._ft_to_sm_idx[ft_id] = mem_idx
                            print(f"[FrontierDesc]   [{ft.label}] mem_idx={mem_idx}: {description}")
                        else:
                            dup = self.scene_memory.find_frontier_entry(ft.pos3d)
                            if dup is not None and ft_id is not None:
                                self._ft_to_sm_idx[ft_id] = dup
                            print(f"[FrontierDesc]   [{ft.label}] duplicate of sm_{dup}")
                except Exception as _fe:
                    print(f"[SceneMemory] Failed to add frontier entries: {_fe}")
                    traceback.print_exc()

        full_frontier_end = time.time()
        if "full_frontier_update" not in self.timings:
            self.timings["full_frontier_update"] = {"total_time": 0.0, "calls": 0}
        self.timings["full_frontier_update"]["total_time"] += (full_frontier_end - full_frontier_start)
        self.timings["full_frontier_update"]["calls"] += 1
        frontier_time = (full_frontier_end - full_frontier_start)
        return ft_list, frontier_time

    def collect_keyframe(self, rgb=None, depth=None) -> bool:
        """Offer the current observation to scene memory as a keyframe"""
        sm = getattr(self, "scene_memory", None)
        if sm is None:
            return False
        if rgb is None or depth is None:
            rgb, depth = self.get_rgbd()
        return bool(sm.maybe_add_keyframe(
            rgb, depth, np.linalg.inv(self.get_cam_extrinsic())))

    def rotate(self):
        """
        Rotate in place 30 degrees
        """

        self.next_W_T_C = np.linalg.inv(self.get_cam_extrinsic())
        R_curr = self.next_W_T_C[:3, :3]
        R_delta = R.from_euler("Z", -30, degrees=True).as_matrix()
        R_next = R_delta @ R_curr
        self.next_W_T_C[:3, :3] = R_next
        self.rotated_degrees += 30

        self.rotate_simulation()

        # Capture the new view
        rgb, depth = self.get_rgbd()

        # Insert into mapper
        C2_T_W = self.get_cam_extrinsic()
        W_T_C2 = np.linalg.inv(C2_T_W)
        if self.use_map:
            self.mapper.insert_depth_to_buffer(depth=depth, transform=W_T_C2)

        self.collect_keyframe(rgb, depth)

        # If we truly moved, update path bookkeeping
        if not np.allclose(W_T_C2, self.last_W_T_C2):
            self.last_W_T_C2 = W_T_C2
            if self.ft_manager is not None:
                self.ft_manager.add_robot_poses([W_T_C2])
            self.move_enough = True

        try:
            self.path_taken.append(self.next_W_T_C)
            np.save(
                self.path_taken_file,
                np.array(self.path_taken, dtype=object),
                allow_pickle=True,
            )
        except Exception as e:
            self.log("error", self.logging_file, f"Error saving path taken: {e}")

        return self.rotated_degrees

    def verify_target_at_goal(self, frames, vlm_model=None,
                              tag: str = "termination"):
        """Goal verification, shared by the explorerand the memory drive"""
        frames = [f for f in (frames or []) if f is not None][-self.n_images:]
        if not frames:
            _rgb0, _ = self.get_rgbd()
            frames = [_rgb0]
        vlm_model = vlm_model or self.detection_source
        is_image_task = self.task_type == "image" and self.goal_image is not None
        prefix = "" if tag == "termination" else f"{tag}_"

        termination = self.compose_images(frames)
        if is_image_task:
            termination = frames[-1]

        if self.save_images:
            os.makedirs(self.termination_dir, exist_ok=True)
            cv2.imwrite(
                os.path.join(self.termination_dir, f"{tag}_step_{self.navigation_steps}.png"),
                cv2.cvtColor(termination, cv2.COLOR_RGB2BGR),
            )

        response = None
        attempts = 0
        while attempts < 10:
            try:
                detect_start = time.time()
                if self.task_type == "image" and self.goal_image is not None:
                    success, response, raw_response = verify_image_goal(
                        rgb_current=termination,
                        rgb_goal=self.goal_image,
                        vlm_model=vlm_model,
                    )
                else:
                    success, response, raw_response = detect_target_object(
                        rgb=termination,
                        target_object=self.goal_prompt,
                        vlm_model=vlm_model,
                        is_description=self.is_description,
                    )
                detect_end = time.time()
                if "vlm_detection" not in self.timings:
                    self.timings["vlm_detection"] = {"total_time": 0.0, "calls": 0}
                self.timings["vlm_detection"]["total_time"] += (detect_end - detect_start)
                self.timings["vlm_detection"]["calls"] += 1
                if success:
                    break

                else:
                    # Unparseable answer
                    response = None
                    attempts += 1
                    self.log(
                        "info",
                        self.logging_file,
                        f"JSON error during target object detection. {raw_response}",
                    )

            except Exception as e:
                self.log(
                    "error",
                    self.logging_file,
                    f"Error during target object detection: {e}",
                )
                response = None

                if "exhausted" in str(e).lower() or "429" in str(e):
                    self.log(
                        "info",
                        self.logging_file,
                        "VLM rate limited (429); retrying in 15 s.",
                    )
                    attempts += 1
                    time.sleep(15.0)
                elif "permission denied" in str(e).lower() or "403" in str(e):
                    self.log(
                        "info",
                        self.logging_file,
                        "Account banned. Ending navigation.",
                    )
                    raise Exception("Account banned.")

                else:
                    attempts += 1
                    time.sleep(15.0)


        if response is None or not isinstance(response, dict) or len(response) == 0:
            self.log(
                "info",
                self.logging_file,
                f"No valid response from VLM for target object detection: {response}",
            )
            return None, None

        with open(self.vlm_log_file, "a") as log_f:
            log_f.write(
                str(self.navigation_steps)
                + "\t"
                + str(vlm_model)
                + f"\tTarget[{tag}]\t"
                + str(response)
                + "\n"
            )

        probability = float(response.get("probability", 0.0))
        reason = response.get("reason", "")
        self.log(
            "info",
            self.logging_file,
            f"Target object detection [{tag}] - Probability: {probability}, Reason: {reason}",
        )

        # For image tasks, save clean [GOAL | CURRENT] + VLM result as txt
        if self.save_images and self.task_type == "image" and self.goal_image is not None:
            h_t, w_t = termination.shape[:2]
            h_g, w_g = self.goal_image.shape[:2]
            if h_g != h_t:
                scale = h_t / h_g
                goal_resized = cv2.resize(self.goal_image, (int(w_g * scale), h_t))
            else:
                goal_resized = self.goal_image
            comparison = np.concatenate([goal_resized, termination], axis=1)
            step = self.navigation_steps
            comp_path = os.path.join(
                self.termination_dir,
                f"{prefix}goal_vs_current_step_{step}.png",
            )
            cv2.imwrite(comp_path, cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
            # Write VLM result as plain text
            verdict = "MATCH" if probability >= self.termination_threshold else "NO MATCH"
            txt_path = os.path.join(
                self.termination_dir,
                f"{prefix}goal_vs_current_step_{step}.txt",
            )
            with open(txt_path, "w") as _tf:
                _tf.write(f"step: {step}\n")
                _tf.write(f"verdict: {verdict}\n")
                _tf.write(f"probability: {probability}\n")
                _tf.write(f"threshold: {self.termination_threshold}\n")
                _tf.write(f"reason: {reason}\n")

        return probability, reason

    def compose_images(self, image_array, compress=True) -> np.ndarray:
        """
        Compose multiple images into a grid for visualization.
        """
        rows, cols = self.composition_dims
        img_h, img_w = image_array[0].shape[:2]
        canvas_h = rows * img_h
        canvas_w = cols * img_w
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)  # black background

        for idx, img in enumerate(image_array):
            r = idx // cols
            c = idx % cols
            start_y = r * img_h
            start_x = c * img_w
            canvas[start_y : start_y + img_h, start_x : start_x + img_w, :] = img

        if compress:
            canvas = cv2.resize(
                canvas,
                None,
                fx=COMPRESSION,
                fy=COMPRESSION,
                interpolation=cv2.INTER_AREA,
            )
        return canvas

    def merge_objects(self, distance_threshold: float = 0.5) -> None:
        """
        Merge detected objects that are close to each other with DBSCAN
        """

        # Extract centroids
        centroids = []
        for obj in self.detected_objects:
            if obj.centroid is not None:
                centroids.append(obj.centroid)

        if len(centroids) == 0:
            return
        centroids = np.array(centroids)
        # DBSCAN clustering
        clustering = DBSCAN(
            eps=distance_threshold, min_samples=1, metric="euclidean"
        ).fit_predict(centroids)
        merged_objects = []
        for cluster_id in np.unique(clustering):
            cluster_indices = np.where(clustering == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue
            if len(cluster_indices) == 1:
                merged_objects.append(self.detected_objects[cluster_indices[0]])
                continue
            # Merge objects in this cluster
            merged_obj = self.detected_objects[
                cluster_indices[0]
            ]  # start with the first object's data

            merged_centroids = []
            merged_viewpoints = []
            merged_clouds = []
            for idx in cluster_indices:
                obj = self.detected_objects[idx]
                if obj.centroid is not None:
                    merged_centroids.append(obj.centroid)
                if obj.viewpoint is not None:
                    merged_viewpoints.append(obj.viewpoint)
                if getattr(obj, "cloud", None) is not None and len(obj.cloud) > 0:
                    merged_clouds.append(np.asarray(obj.cloud, dtype=np.float64))

                # All objects must be valid to keep the merged one valid
                merged_obj.is_valid = merged_obj.is_valid and obj.is_valid

                # if any object is verified true positive, mark merged as true positive
                if obj.verification_status == "true_positive":
                    merged_obj.verification_status = "true_positive"
                elif obj.verification_status == "false_positive":
                    if merged_obj.verification_status != "true_positive":
                        merged_obj.verification_status = "false_positive"

                if self.goal_object is not None and obj.id == self.goal_object.id:
                    self.goal_object = merged_obj

            if len(merged_centroids) > 0:
                merged_obj.centroid = np.mean(merged_centroids, axis=0)
            if len(merged_viewpoints) > 0:
                merged_obj.viewpoint = np.mean(merged_viewpoints, axis=0)
            if len(merged_clouds) > 0:
                from memory.goal_nav import subsample
                merged_obj.cloud = subsample(np.concatenate(merged_clouds, axis=0), 5000)

            merged_objects.append(merged_obj)

        self.detected_objects = merged_objects

    # ---------- setup ----------
    def setup_system(self) -> None:
        """Init mapper, detector, and manager."""
        # Mapper
        intr2 = self.cam_intrinsic

        params = {
            "min_cell_width": self.VOX_SIZE / 2.0,
            "width": intr2.width,
            "height": intr2.height,
            "fx": intr2.intrinsic_matrix[0, 0],
            "fy": intr2.intrinsic_matrix[1, 1],
            "cx": intr2.intrinsic_matrix[0, 2],
            "cy": intr2.intrinsic_matrix[1, 2],
            "min_range": 0.05,
            "max_range": float(self.config.get("depth_range", 3.5)),
            "resolution": self.VOX_SIZE,
            "query_bounds": self.config.get("query_bounds"),
        }

        # save intrinsics for later
        json_intr_path = os.path.join(self.logs_dir, "camera_intrinsics.json")
        o3d.io.write_pinhole_camera_intrinsic(json_intr_path, intr2)
        self.log(
            "info", self.logging_file, f"Saved camera intrinsics to {json_intr_path}"
        )

        if self.use_map:
            self.mapper = WaveMapper(params=params)

        # FrontierNet
        unet = load_model(
            path=self.args.unet_weight,
            num_classes=self.config.get("num_classes", 11),
            use_depth=True,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ft_detector = FrontierDetector(
            model=unet,
            camera_intrinsic=self.cam_intrinsic.intrinsic_matrix.copy(),
            use_depth=True,
            img_size_model=self.config.get("input_img_size", [320, 320]),
            device=device,
            log_level=self.args.log_level,
        )

        # Frontier Manager
        self.ft_manager = FrontierManager(
            params=self.config, log_level=self.args.log_level, planner=self.planner
        )
        self.ft_manager.logging_file = self.logging_file
        self.ft_manager.filter_bbox = self.bbox
        self.ft_manager.planner.set_bounds(self.bbox)
        self.ft_manager.planner.logging_file = self.logging_file

    # Task level prints to help
    BANNER_WIDTH = 72

    def format_task_banner(
        self,
        scene: str,
        episode_idx: int,
        task_idx: int,
        total_tasks: int,
        target: str,
        task_type: str,
        lang_desc: Optional[str] = None,
        goal_image: Optional[np.ndarray] = None,
    ) -> str:
        """One header block printed to stdout at task start."""
        w = self.BANNER_WIDTH
        top = "=" * w
        mid = "-" * w
        lines = [
            top,
            f" EPISODE {episode_idx} | scene {scene} | TASK {task_idx + 1}/{total_tasks}",
            f" target     : {target}",
            f" type       : {task_type}",
        ]
        if lang_desc:
            _desc = lang_desc.strip()
            if len(_desc) > 2 * (w - 14):
                _desc = _desc[: 2 * (w - 14) - 1] + "…"
            lines.append(f" lang_desc  : {_desc}")
        if goal_image is not None:
            lines.append(f" goal_image : shape={list(goal_image.shape)}")
        lines.append(mid)
        return "\n".join(lines)

    def build_task_diagnostics(self) -> dict:
        """Structured per-task diagnostics for the result.json `diagnostics` key."""
        elapsed = time.time() - self.start_time
        steps = max(self.navigation_steps + 1, 0)

        timings = {}
        for k, v in self.timings.items():
            calls = int(v.get("calls", 0))
            total = float(v.get("total_time", 0.0))
            timings[k] = {
                "total_s": round(total, 3),
                "calls": calls,
                "avg_s": round(total / calls, 3) if calls > 0 else 0.0,
            }

        fs = dict(self.frontier_stats)
        fs["empty_rate"] = (
            round(fs["empty_calls"] / fs["detector_calls"], 3)
            if fs["detector_calls"] > 0 else 0.0
        )

        return {
            "steps": steps,
            "memory_nav_steps": int(getattr(self, "memory_nav_steps", 0)),
            "elapsed_s": round(elapsed, 2),
            "avg_step_s": round(elapsed / steps, 3) if steps > 0 else 0.0,
            "frontier_detector": fs,
            "scene_memory": {
                "keyframes": (
                    self.scene_memory.num_pure_keyframes
                    if getattr(self, "scene_memory", None) is not None else 0
                ),
                "frontier_entries": (
                    sum(1 for t in self.scene_memory.types if t == "frontier")
                    - len(self.scene_memory._pruned_indices)
                    if getattr(self, "scene_memory", None) is not None else 0
                ),
            },
            "timings": timings,
        }

    def format_task_summary(
        self,
        task_idx: int,
        target: str,
        termination_reason: str,
        success: Optional[float] = None,
        spl: Optional[float] = None,
        distance_to_goal: Optional[float] = None,
    ) -> str:
        """One footer block printed to stdout at task end."""
        w = self.BANNER_WIDTH
        mid = "-" * w
        bot = "=" * w
        d = self.build_task_diagnostics()
        fd, sm = d["frontier_detector"], d["scene_memory"]
        status = (
            "SUCCESS" if success and success >= 1.0
            else ("FAIL " if success is not None else "----  ")
        )

        tnames_priority = [
            "navigation_step", "frontier_detection", "full_frontier_update",
            "vlm_probabilities", "vlm_detection", "sam", "total_segmentation",
            "mapping_update", "pointnav_planning",
        ]
        timing_bits = []
        for tn in tnames_priority:
            tv = d["timings"].get(tn)
            if tv and tv["calls"] > 0:
                timing_bits.append(f"{tn}={tv['avg_s']:.2f}s×{tv['calls']}")
        timing_line = ", ".join(timing_bits) if timing_bits else "(no calls recorded)"

        dtg_str = f"{distance_to_goal:.2f}m" if distance_to_goal is not None else "--"
        spl_str = f"{spl:.2f}" if spl is not None else "--"

        lines = [
            mid,
            f" TASK {task_idx} END | {target} | {status} | reason={termination_reason}",
            f" steps={d['steps']}  time={d['elapsed_s']:.1f}s  "
            f"avg_step={d['avg_step_s']:.2f}s  dtg={dtg_str}  spl={spl_str}",
            f" frontiers  : detector_calls={fd['detector_calls']} detected={fd['detected']} "
            f"empty_rate={fd['empty_rate']:.0%} "
            f"sm_kf={sm['keyframes']} sm_ft={sm['frontier_entries']}",
            f" timings    : {timing_line}",
            bot,
        ]
        return "\n".join(lines)

    def _reconcile_frontier_merges(self) -> None:
        """Sync scene_memory after merge"""
        sm = self.scene_memory
        if sm is None:
            return
        merges = getattr(self.ft_manager, "last_frontier_merges", []) or []
        if not merges:
            return

        pruned = sm._pruned_indices
        for merge in merges:
            new_id   = merge.get("new_id")
            old_ids  = list(merge.get("old_ids", []))
            source_id = merge.get("source_id", old_ids[0] if old_ids else None)
            if new_id is None or not old_ids:
                continue

            candidates = [
                (fid, self._ft_to_sm_idx[fid])
                for fid in old_ids
                if fid in self._ft_to_sm_idx and self._ft_to_sm_idx[fid] not in pruned
            ]

            if new_id in self._ft_to_sm_idx and self._ft_to_sm_idx[new_id] not in pruned:
                target_idx = self._ft_to_sm_idx[new_id]
            elif candidates:
                source_cands = [item for item in candidates if item[0] == source_id]
                target_idx = (source_cands[0] if source_cands else candidates[0])[1]
                self._ft_to_sm_idx[new_id] = target_idx
            else:
                continue

            # Update the surviving SM entry to the merged frontier's geometry
            new_ft = self.ft_manager.frontiers.get(new_id)
            if new_ft is not None:
                sm.update_frontier_geometry(
                    target_idx,
                    pos3d=new_ft.pos3d,
                    pose6d=getattr(new_ft, "pose6d", None),
                    gain=float(
                        getattr(new_ft, "u_gain", None) or getattr(new_ft, "gain", 0.0) or 0.0
                    ),
                    merged_from=old_ids,
                )

            # Prune SM entries for all merged-away children
            child_idxs = []
            for old_id in old_ids:
                old_idx = self._ft_to_sm_idx.pop(old_id, None)
                if old_idx is not None and old_idx != target_idx:
                    child_idxs.append(old_idx)
            sm.prune_entries(child_idxs, reason="frontier_merge")
            self._ft_to_sm_idx[new_id] = target_idx

        self.ft_manager.last_frontier_merges = []

    def _sync_sm_with_manager(self) -> None:
        """Drop id SM links for frontiers manager deleted."""
        
        if self.scene_memory is None or not self._ft_to_sm_idx:
            return
        for fid in [f for f in self._ft_to_sm_idx if f not in self.ft_manager.frontiers]:
            self._ft_to_sm_idx.pop(fid, None)

    @staticmethod
    def _empty_frontier_stats() -> dict:
        """Per-task FrontierNet detector counters (task summary / result.json)."""
        return {
            "detector_calls": 0,
            "detected": 0,
            "empty_calls": 0,
        }

    def reset_for_new_task(self, new_target: str, new_save_dir: str,
                          task_type: str = "object", lang_desc: str = None,
                          goal_image: np.ndarray = None,
                          carry_robot_poses: bool = True) -> None:

        self.goal = new_target
        self.task_type = task_type
        self.lang_desc = lang_desc
        self.goal_image = goal_image
        self.save_dir = new_save_dir
        self.logs_dir = os.path.join(new_save_dir, "logs")
        self.viz_dir  = os.path.join(new_save_dir, "viz")

        self.vlm_log_file        = os.path.join(self.logs_dir, "vlm_log.txt")
        self.logging_file        = os.path.join(self.logs_dir, "navigation_log.txt")
        self.json_path           = os.path.join(self.logs_dir, "navigation_state.json") if self.save_images else None
        self.path_taken_file     = os.path.join(new_save_dir, "navigation_path.npy")
        self.composition_dir     = os.path.join(self.viz_dir, "composition")
        self.som_dir             = os.path.join(self.viz_dir, "som")
        self.termination_dir     = os.path.join(self.viz_dir, "termination")
        self.segmentation_dir    = os.path.join(self.viz_dir, "segmentation")
        self.depth_seg_dir       = os.path.join(self.viz_dir, "depth_segmentation")
        self.planner.logging_file = self.logging_file

        os.makedirs(self.logs_dir, exist_ok=True)
        self._make_viz_dirs()

        open(self.vlm_log_file, "w").close()
        open(self.logging_file, "w").close()

        # Recreate manager
        _prev_robot_poses = (
            [p.copy() for p in self.ft_manager.robot_poses.values()]
            if carry_robot_poses and getattr(self, "ft_manager", None) is not None
            else []
        )
        self.ft_manager = FrontierManager(
            params=self.config, log_level=self.args.log_level, planner=self.planner
        )
        if _prev_robot_poses:
            self.ft_manager.add_robot_poses(_prev_robot_poses)
        self.ft_manager.logging_file = self.logging_file
        self.ft_manager.filter_bbox = self.bbox
        self.ft_manager.planner.set_bounds(self.bbox)
        self.ft_manager.planner.logging_file = self.logging_file

        # Reset planner state from the previous subtask
        if hasattr(self.planner, "pointnav_policy"):
            self.planner.pointnav_policy.reset()
        self.planner.is_first_step      = True
        self.planner.forward_failure_heat = 0
        self.planner.rotation_heat      = 0
        self.planner.close_enough       = False
        self.planner.minimum_rho        = float("inf")
        self.planner.last_goal          = None
        self.planner.action             = []

        # Reset navigation counters
        self.detected_objects       = []
        self.goal_object            = None
        self.appoaching_object      = False
        self.path_to_go             = []
        self.stuck_counter          = 0
        self.frozen_counter         = 0
        self._recent_positions      = []
        self._stuck_recoveries      = 0
        self._lockin_best_dist      = float("inf")
        self._lockin_stall_counter  = 0
        self.navigation_steps       = -1
        self.map_loop               = 0
        self.emergency_rotation     = False
        self.optimal_path_length    = float("inf")
        self.last_rgb               = None
        self.last_som_img           = None
        self.last_som_info          = None
        self.path_taken             = []
        self.segmentation_image     = None
        self.composition_images     = []
        self.termination_images     = []
        self.composition_depths     = []
        self.composition_viewpoints = []
        self.start_time             = time.time()

        self.timings                = {}
        self.frontier_stats         = self._empty_frontier_stats()

        self._ft_to_sm_idx.clear()

        # Reset pose list to current position
        C2_T_W = self.get_cam_extrinsic()
        self.poses = [np.linalg.inv(C2_T_W)]

    def reset_map(self) -> None:
        """Rebuild the occupancy map from scratch"""
        if not self.use_map or self.mapper is None:
            return
        self.mapper = WaveMapper(params=self.mapper.get_parameters())
        _, depth = self.get_rgbd()
        W_T_C2 = np.linalg.inv(self.get_cam_extrinsic())
        self.mapper.insert_depth_to_buffer(depth=depth, transform=W_T_C2)
        self.mapper.integrate_from_buffer()
        self.mapper.interpolate_occupancy_grid()
        og = self.mapper.get_occupancy_grid()
        self.ft_manager.update_map(free_map=og["free"], occ_map=og["occupied"])
        self.log("info", self.logging_file, "Occupancy map reset (fresh WaveMapper).")

    def seed_frontiers_from_memory(self, frontier_results: list) -> int:
        """Inject remembered frontier positions into manager with probabilities."""
        if not frontier_results:
            return 0

        seeded = []
        seed_log = []
        sm_indices = []
        for i, r in enumerate(frontier_results):
            ft_pos = r.get("frontier_pos3d")
            if ft_pos is None:
                continue
            ft_pos = np.asarray(ft_pos, dtype=float)

            ft = Frontier()
            ft.pos3d          = ft_pos
            ft.view_direction = np.asarray(r["view_direction"], dtype=float)
            ft.probability    = float(r["vlm_prob"])
            ft.justification  = r.get("vlm_reason", "frontier memory")
            ft.label          = f"m{i}"

            stored_pose6d = r.get("frontier_pose6d")
            if stored_pose6d is not None:
                ft.pose6d = np.asarray(stored_pose6d, dtype=float)

            raw_gain  = float(r.get("gain") or 0.0)
            base_gain = raw_gain if raw_gain > 1e-3 else 1.0
            # Clamp so VLM screened frontier always survive
            min_pass = float(getattr(self.ft_manager, "filter_min_gain", 0.5)) + 0.01
            ft.gain   = max(base_gain, min_pass)
            ft.u_gain = ft.gain

            ft.pixel_pos    = np.array([0.5, 0.5])
            ft.direct_angle = 0.0

            seeded.append(ft)
            sm_indices.append(r.get("sm_idx"))
            seed_log.append({
                "label": ft.label,
                "vlm_prob": round(float(r["vlm_prob"]), 3),
                "vlm_reason": r.get("vlm_reason", ""),
                "gain_raw": round(float(r.get("gain") or 0.0), 3),
                "gain_used": round(float(ft.gain), 3),
                "pos3d": [round(float(v), 3) for v in ft_pos],
                "description": r.get("description", "")[:120],
                "norm_gain": round(float(r.get("norm_gain", 0.0)), 3),
                "combined_score": round(float(r.get("combined", 0.0)), 4),
            })

        if not seeded:
            return 0

        self.ft_manager.add_frontiers(seeded, parent_ids=[])
        for ft, sm_idx in zip(seeded, sm_indices):
            if sm_idx is not None:
                self._ft_to_sm_idx[ft.id] = sm_idx
        self.ft_manager.filter_frontiers()

        survived_labels = {
            ft.label for ft in (self.ft_manager.valid_frontiers or [])
            if ft.label and ft.label.startswith("m")
        }
        n_survived = len(survived_labels)
        for entry in seed_log:
            entry["survived_filter"] = entry["label"] in survived_labels

        print(f"[FrontierMemory] Seeded {len(seeded)} remembered frontiers "
              f"→ {n_survived} survived filter_frontiers")

        os.makedirs(self.logs_dir, exist_ok=True)
        diag = {
            "n_injected": len(seeded),
            "n_survived": n_survived,
            "frontiers": seed_log,
        }
        with open(os.path.join(self.logs_dir, "frontier_seeds.json"), "w") as _f:
            json.dump(diag, _f, indent=2)
        if self.scene_memory is not None:
            self.scene_memory.log_event(
                "seed_frontiers", n_injected=len(seeded),
                n_survived=n_survived, frontiers=seed_log,
            )

        try:
            rgb, _ = self.get_rgbd()
            som = rgb.copy()
            banner_h = 36
            som[:banner_h] = (80, 0, 0)
            cv2.putText(som, f"FRONTIER MEMORY  ({len(seeded)} seeded  |  {n_survived} survived)",
                         (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 60, 60), 2, cv2.LINE_AA)
            y = banner_h + 20
            for entry in seed_log:
                survived_mark = "[OK]" if entry["survived_filter"] else "[X] "
                line = (f"{survived_mark} {entry['label']}  p={entry['vlm_prob']:.2f}"
                        f"  gain={entry['gain_used']:.1f}  {entry['description'][:55]}")
                color = (0, 220, 100) if entry["survived_filter"] else (80, 80, 80)
                cv2.putText(som, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                             0.45, color, 1, cv2.LINE_AA)
                y += 20
                if y > som.shape[0] - 10:
                    break
            if self.save_images:
                os.makedirs(self.som_dir, exist_ok=True)
                cv2.imwrite(os.path.join(self.som_dir, "memory_seed.png"),
                             cv2.cvtColor(som, cv2.COLOR_RGB2BGR))
            self.last_som_img = som.copy()
        except Exception as _e:
            print(f"[FrontierMemory] SOM overlay failed (non-fatal): {_e}")

        return n_survived

    def log(self, level: str, file: str, message: str) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        folder = os.path.dirname(file).split("/")
        folder = f"{folder[-2]}/{folder[-1]}" if len(folder) >= 2 else folder[0]
        message = f"[{folder}]\t[{timestamp}]\t[AGENT]  \t[{level.upper()}]\t{message}"
        with open(file, "a", encoding="utf-8") as f:
            print(message)
            f.write(message + "\n")
