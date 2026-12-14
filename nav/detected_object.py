import numpy as np
from typing import Optional

from memory.goal_nav import (
    backproject_mask, reflective_corrected_depth,
    CLOUD_CAP, REFLECTIVE_RING_PX, REFLECTIVE_DEPTH_GAP,
)


class DetectedObject:

    _next_id = 1

    def __init__(
        self,
    ):

        self.id = DetectedObject._next_id
        DetectedObject._next_id += 1
        self.label = ""
        self.mask = None
        self.image_index = 0
        self.depth = None
        self.viewpoint = None
        self.centroid = None
        self.cloud = None
        self.is_valid = True
        self.verification_status = "unverified"
        self.frontier = None

    @classmethod
    def from_mask(
        cls,
        mask: dict,
        depth: np.ndarray,
        viewpoint: np.ndarray,
        intrinsic_mat: np.ndarray,
        depth_min: float = 0.1,
        depth_max: float = 3.5,
    ):
        obj = cls()
        obj.label = mask.get("label", "")

        mask_array = np.array(mask["mask"])
        # Reflective objects correction
        depth, _ = reflective_corrected_depth(
            mask_array, depth, REFLECTIVE_RING_PX, REFLECTIVE_DEPTH_GAP, depth_min, depth_max)
        mask_depth = mask_array * depth

        obj.depth = depth
        obj.viewpoint = viewpoint
        obj.centroid = cls.get_object_location(mask_depth, viewpoint, intrinsic_mat)
        # Surface cloud from valid depth pixels
        try:
            obj.cloud = backproject_mask(
                mask_array, depth, np.asarray(intrinsic_mat, dtype=np.float64), viewpoint,
                depth_min, depth_max, cap=CLOUD_CAP,
            )
        except Exception:
            obj.cloud = None
        return obj

    @classmethod
    def get_object_location(
        cls,
        mask_depth: np.ndarray,
        viewpoint: np.ndarray,
        intrinsic_mat: np.ndarray,
    ) -> Optional[np.ndarray]:
        points_3d = cls.depth_to_point_cloud(mask_depth, intrinsic_mat)  # Nx3
        if points_3d.shape[0] == 0:
            return None
        # Transform to world coordinates
        ones = np.ones((points_3d.shape[0], 1))
        points_homogeneous = np.hstack((points_3d, ones))  # Nx4
        points_world = (viewpoint @ points_homogeneous.T).T  # Nx4
        centroid = np.mean(points_world[:, :3], axis=0)
        return centroid

    @classmethod
    def depth_to_point_cloud(
        cls, depth: np.ndarray, intrinsic_mat: np.ndarray
    ) -> np.ndarray:
        """
        Convert depth map to 3D point cloud in camera coordinates.
        """
        mask = depth > 0
        indices = np.array(np.nonzero(mask)).T  # Nx2 (v,u)
        if indices.shape[0] == 0:
            return np.zeros((0, 3))
        us = indices[:, 1]
        vs = indices[:, 0]
        zs = depth[vs, us]

        xs = (us - intrinsic_mat[0, 2]) * zs / intrinsic_mat[0, 0]
        ys = (vs - intrinsic_mat[1, 2]) * zs / intrinsic_mat[1, 1]

        points_3d = np.vstack((xs, ys, zs)).T  # Nx3
        return points_3d
