from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, replace
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree


CLOUD_CAP = 5000                  # max points kept per instance cloud
PROJECT_MAX_POINTS = 2000         # cloud subsample for the per-step visibility projection
HDBSCAN_MIN_KEEP_FRACTION = 0.05  # skip the HDBSCAN clean if it would keep less than this

GOAL_UPDATE_DELTA = 0.5           # retarget the drive goal when it moved this far (m)
GOAL_UPDATE_DELTA_NEAR = 0.1      # or this far once close to it
OPPORTUNISTIC_INTERVAL = 5        # steps between opportunistic-stop checks

REFLECTIVE_RING_PX = 6
REFLECTIVE_DEPTH_GAP = 0.15


@dataclass
class MemoryNavConfig:
    """Memory-goal localisation + goal-directed drive tunables
    (`scene_memory.goal_nav:` in the yaml). The first block has no default
    here, the yaml is its only source; the rest are defaults the yaml may
    override."""

    # required, set in config/ yamls
    stop_radius: float                  # Stop within this radius of the remembered surface point (m)
    min_visible_fraction: float         # Share of in-view cloud points matching depth
    sam3_confidence_threshold: float    # SAM3 threshold on memory views
    max_nav_steps: int                  # drive budget per instance
    max_goal_switches: int              # further instances tried after the first
    opportunistic_radius: float         # stop early at another instance that passed the memory check (0 = off)
    fusion_enabled: bool                # multi-view fusion of the instance cloud

    # optional set here
    depth_tolerance: float = 0.3
    max_policy_stop_overrides: int = 5  # if agent still too far, allow this many stops from policy

    # sensor
    depth_min: float = 0.1
    depth_max: float = 3.5

    # localisation
    max_mask_median_depth: float = 3.0
    sam3_batch_size: int = 4
    group_overlap: float = 0.15
    group_proximity: float = 0.5
    group_point_threshold: float = 0.5
    group_centroid_fallback: float = 3.0

    fusion_max_views: int = 5
    fusion_max_distance: float = 3.0
    fusion_frustum_margin: float = 0.1
    fusion_overlap: float = 0.3
    fusion_point_threshold: float = 0.5
    fusion_max_neighbors_total: int = 12

    hdbscan_clean: bool = True
    hdbscan_min_cluster_size: int = 20
    hdbscan_min_samples: int = 5

    # drive loop
    stuck_window: int = 30
    stuck_threshold: float = 0.5
    accumulate_visible: bool = True
    oscillation_window: int = 60
    oscillation_ratio: float = 0.15
    oscillation_min_path: float = 2.0

    # video
    video_recall_frames: bool = True
    video_recall_hold: int = 20

    def for_fallback(self) -> "MemoryNavConfig":
        """End-of-task fallback drive: own step budget, bail only on zero progress."""
        return replace(self, max_nav_steps=500, stuck_window=60, stuck_threshold=0.15,
                       max_goal_switches=2)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "MemoryNavConfig":
        d = d or {}
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known

        if unknown:
            raise ValueError(f"unknown scene_memory.goal_nav keys: {sorted(unknown)}")

        missing = {n for n, f in cls.__dataclass_fields__.items()
                   if f.default is MISSING and f.default_factory is MISSING} - set(d)

        if missing:
            raise ValueError(f"missing scene_memory.goal_nav keys: {sorted(missing)}")

        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def nav_cfg_from_config(fn_config) -> "MemoryNavConfig":
    """MemoryNavConfig from the yaml dict's `scene_memory.goal_nav` section."""
    fn_config = fn_config or {}
    return MemoryNavConfig.from_dict((fn_config.get("scene_memory") or {}).get("goal_nav"))


@dataclass
class MemoryGoal:
    """One object-instance hypothesis recovered from memory."""

    cloud: np.ndarray
    center: np.ndarray
    keyframe_idx: int
    pose: np.ndarray
    confidence: float = 0.0
    source_keyframes: list = field(default_factory=list)
    instance_id: int = 0
    vlm_result: dict = field(default_factory=dict)
    mask_raw: Optional[np.ndarray] = None
    seg_vis: Optional[np.ndarray] = None
    image: Optional[np.ndarray] = None
    depth: Optional[np.ndarray] = None
    seed_cloud: Optional[np.ndarray] = None
    fusion: dict = field(default_factory=dict)
    _xy: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self):
        self.cloud = np.ascontiguousarray(self.cloud, dtype=np.float64)
        self.center = np.asarray(self.center, dtype=np.float64)
        self._xy = np.ascontiguousarray(self.cloud[:, :2])

    def set_cloud(self, cloud: np.ndarray) -> None:
        """Replace the navigation cloud (and bbox centre) after fusion."""
        self.cloud = np.ascontiguousarray(cloud, dtype=np.float64)
        self._xy = np.ascontiguousarray(self.cloud[:, :2])
        self.center = bbox_center(self.cloud)

    def closest_point(self, pos_xy) -> tuple[np.ndarray, float]:
        """Nearest cloud point to pos_xy in the XY plane -> (point3d, dist)."""
        return closest_point_xy(self.cloud, self._xy, np.asarray(pos_xy, dtype=np.float64)[:2])

    @property
    def centroid(self) -> np.ndarray:
        """Alias of `center`."""
        return self.center

    def summary(self) -> dict:
        return {
            "keyframe_idx": int(self.keyframe_idx),
            "instance_id": int(self.instance_id),
            "confidence": round(float(self.confidence), 3),
            "n_points": int(len(self.cloud)),
            "center": [round(float(v), 3) for v in self.center],
            "source_keyframes": [int(k) for k in self.source_keyframes],
            "fusion": self.fusion or None,
        }


def _valid_depth_mask(depth: np.ndarray, depth_min: float, depth_max: float) -> np.ndarray:
    return (depth > depth_min) & (depth < depth_max - 0.02)


def masked_median_depth(mask: np.ndarray, depth: np.ndarray,
                        depth_min: float = 0.1, depth_max: float = 20.0) -> Optional[float]:
    """Median of valid depth under a binary mask, or None if nothing valid."""
    m = (mask > 0) & _valid_depth_mask(depth, depth_min, depth_max)
    vals = depth[m]

    if vals.size == 0:
        return None

    return float(np.median(vals))


def backproject_mask(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, W_T_C: np.ndarray,
                     depth_min: float = 0.1, depth_max: float = 20.0,
                     cap: Optional[int] = None, seed: int = 42) -> Optional[np.ndarray]:
    """Back-project masked depth pixels"""

    if mask is None or depth is None:
        return None

    mask = np.asarray(mask)

    if mask.ndim == 3:
        mask = mask[..., 0]

    if mask.shape != depth.shape[:2]:
        raise ValueError(f"mask {mask.shape} vs depth {depth.shape[:2]} shape mismatch")

    valid = (mask > 0) & _valid_depth_mask(depth, depth_min, depth_max)
    vs, us = np.nonzero(valid)

    if us.size == 0:
        return None

    zs = depth[vs, us].astype(np.float64)
    xs = (us - K[0, 2]) * zs / K[0, 0]
    ys = (vs - K[1, 2]) * zs / K[1, 1]
    P_cam = np.stack([xs, ys, zs], axis=1)
    P_world = P_cam @ W_T_C[:3, :3].T + W_T_C[:3, 3]

    if cap is not None and len(P_world) > cap:
        rng = np.random.default_rng(seed)
        P_world = P_world[rng.choice(len(P_world), cap, replace=False)]

    return P_world


def _dilate_binary(mask: np.ndarray, r: int) -> np.ndarray:
    """8-connected binary dilation by r pixels (numpy only)."""
    out = mask.astype(bool).copy()

    for _ in range(int(r)):
        m = out.copy()
        m[1:, :] |= out[:-1, :]; m[:-1, :] |= out[1:, :]
        m[:, 1:] |= out[:, :-1]; m[:, :-1] |= out[:, 1:]
        m[1:, 1:] |= out[:-1, :-1]; m[:-1, :-1] |= out[1:, 1:]
        m[1:, :-1] |= out[:-1, 1:]; m[:-1, 1:] |= out[1:, :-1]
        out = m

    return out


def reflective_corrected_depth(mask: np.ndarray, depth: np.ndarray, ring_px: int = 6,
                               depth_gap: float = 0.15, depth_min: float = 0.1,
                               depth_max: float = 20.0) -> tuple[np.ndarray, dict]:
    """Glass guard for mask back-projection."""
    info = {"reflective": False, "mask_median": None, "ring_median": None}

    if mask is None or depth is None:
        return depth, info

    m = np.asarray(mask)

    if m.ndim == 3:
        m = m[..., 0]

    m = m > 0
    depth = np.asarray(depth)

    if m.shape != depth.shape[:2] or not m.any():
        return depth, info

    valid = _valid_depth_mask(depth, depth_min, depth_max)
    inside = depth[m & valid]
    ring = _dilate_binary(m, ring_px) & ~m
    around = depth[ring & valid]

    if around.size < 10:
        return depth, info

    med_ring = float(np.median(around))

    raw_inside = depth[m]
    clamped_frac = float(np.mean(raw_inside >= depth_max - 0.02)) if raw_inside.size else 0.0
    info["clamped_fraction"] = round(clamped_frac, 3)
    info["ring_median"] = round(med_ring, 3)

    if inside.size >= 10:
        med_in = float(np.median(inside))
        info["mask_median"] = round(med_in, 3)
        fire = med_in > med_ring + depth_gap
    else:
        fire = clamped_frac > 0.5

    if not fire:
        return depth, info

    fixed = depth.astype(np.float64, copy=True)
    fixed[m] = med_ring
    info["reflective"] = True

    return fixed, info


def bbox_center(cloud: np.ndarray) -> np.ndarray:
    return 0.5 * (cloud.min(axis=0) + cloud.max(axis=0))


def subsample(cloud: np.ndarray, cap: int, seed: int = 42) -> np.ndarray:
    if cap is None or len(cloud) <= cap:
        return cloud

    rng = np.random.default_rng(seed)
    return cloud[rng.choice(len(cloud), cap, replace=False)]


def compute_cloud_overlap(cloud_a: np.ndarray, cloud_b: np.ndarray,
                          point_threshold: float = 0.5, max_sample: int = 1000,
                          _cache: Optional[dict] = None) -> tuple[float, float]:
    if len(cloud_a) == 0 or len(cloud_b) == 0:
        return 0.0, float("inf")

    rng = np.random.default_rng(42)

    if _cache is not None and "tree" in _cache:
        tree = _cache["tree"]
    else:
        a = cloud_a

        if len(a) > max_sample:
            a = a[rng.choice(len(a), max_sample, replace=False)]

        tree = cKDTree(a)

        if _cache is not None:
            _cache["tree"] = tree

    b = cloud_b

    if len(b) > max_sample:
        b = b[rng.choice(len(b), max_sample, replace=False)]

    dists, _ = tree.query(b, k=1)

    return float(np.mean(dists < point_threshold)), float(dists.min())


def closest_point_xy(cloud: np.ndarray, cloud_xy: Optional[np.ndarray], pos_xy: np.ndarray
                     ) -> tuple[np.ndarray, float]:
    if cloud_xy is None:
        cloud_xy = cloud[:, :2]

    d = cloud_xy - pos_xy[None, :2]
    d2 = d[:, 0] ** 2 + d[:, 1] ** 2
    i = int(np.argmin(d2))

    return cloud[i].copy(), float(np.sqrt(d2[i]))


def group_views_into_goals(views: list[dict], agent_xy, cfg: MemoryNavConfig) -> list[MemoryGoal]:
    """Group per-view predictions into object instances"""
    clusters: list[dict] = []

    for rank, v in enumerate(views):
        cloud = v.get("cloud")

        if cloud is None or len(cloud) == 0:
            continue

        cloud = np.asarray(cloud, dtype=np.float64)
        cen = bbox_center(cloud)
        score = float(v.get("score", 0.0))
        assigned = False

        for cl in clusters:
            overlap, min_dist = compute_cloud_overlap(
                cl["acc_cloud"], cloud, cfg.group_point_threshold, _cache=cl["_tree"])
            near_centroid = (cfg.group_centroid_fallback > 0
                             and np.linalg.norm(cen - cl["center"]) < cfg.group_centroid_fallback)

            if (overlap >= cfg.group_overlap
                    or (cfg.group_proximity > 0 and min_dist < cfg.group_proximity)
                    or near_centroid):
                cl["members"].append(rank)
                cl["acc_cloud"] = subsample(np.concatenate([cl["acc_cloud"], cloud]), 50_000)
                cl["_tree"] = {}
                cl["center"] = bbox_center(cl["acc_cloud"])

                if score > cl["best_score"]:
                    cl["best_score"] = score

                assigned = True
                break

        if not assigned:
            clusters.append({
                "seed": rank, "members": [rank], "best_score": score,
                "acc_cloud": cloud.copy(), "center": cen, "_tree": {},
            })

    goals: list[MemoryGoal] = []

    for cl in clusters:
        seed = views[cl["seed"]]
        fused = subsample(cl["acc_cloud"], CLOUD_CAP)
        goals.append(MemoryGoal(
            cloud=fused,
            center=bbox_center(fused),
            seed_cloud=subsample(np.asarray(seed["cloud"], dtype=np.float64), CLOUD_CAP),
            keyframe_idx=int(seed["keyframe_idx"]),
            pose=np.asarray(seed["pose"], dtype=np.float64),
            confidence=float(cl["best_score"]),
            source_keyframes=[int(views[m]["keyframe_idx"]) for m in cl["members"]],
            vlm_result=seed.get("vlm_result", {}) or {},
            mask_raw=seed.get("mask_raw"),
            seg_vis=seed.get("seg_vis"),
            image=seed.get("image"),
            depth=seed.get("depth"),
        ))

    axy = np.asarray(agent_xy, dtype=np.float64)[:2]
    goals.sort(key=lambda g: g.closest_point(axy)[1])

    for i, g in enumerate(goals):
        g.instance_id = i

    return goals


def hdbscan_filter_cloud(cloud: np.ndarray, min_cluster_size: int = 20, min_samples: int = 5,
                         min_keep_fraction: float = 0.05) -> np.ndarray:
    """drops flying pixels, mask bleed and geometry artefacts."""
    n = len(cloud)

    if n < max(min_cluster_size, 10):
        return cloud

    try:
        from sklearn.cluster import HDBSCAN
    except Exception as e:
        print(f"[goal_nav] HDBSCAN unavailable ({e}); skipping cloud cleaning")
        return cloud

    rng = np.random.default_rng(42)
    cap = 5000
    sub_idx = rng.choice(n, cap, replace=False) if n > cap else None
    sub = cloud[sub_idx] if sub_idx is not None else cloud
    labels = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                     allow_single_cluster=True, copy=True).fit_predict(sub)
    valid = labels[labels >= 0]

    if valid.size == 0:
        return cloud

    uniq, counts = np.unique(valid, return_counts=True)
    keep = labels == uniq[np.argmax(counts)]

    if sub_idx is None:
        kept = cloud[keep]
    else:
        pts = sub[keep]
        tree = cKDTree(pts)
        d_all, _ = tree.query(cloud, k=1)
        d_in, _ = tree.query(pts, k=2)
        radius = float(np.median(d_in[:, 1])) * 2.0
        kept = cloud[d_all <= radius]

    if len(kept) < min_keep_fraction * n:
        return cloud

    return kept


def find_nearby_cameras(point: np.ndarray, poses, K: np.ndarray, image_hw, depths=None,
                        exclude=None, max_distance: float = 3.0, max_views: int = 4,
                        frustum_margin: float = 0.1, depth_tolerance: float = 0.3) -> list:
    if len(poses) == 0 or max_views <= 0:
        return []

    P = np.asarray(poses, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    cam_pos = P[:, :3, 3]
    dists = np.linalg.norm(point[None, :] - cam_pos, axis=1)
    ok = dists < max_distance

    if exclude:
        ex = np.zeros(len(P), dtype=bool)
        ex[list(exclude)] = True
        ok &= ~ex

    idx = np.nonzero(ok)[0]

    if idx.size == 0:
        return []

    R = P[idx, :3, :3]
    p_cam = np.einsum("mji,mj->mi", R, point[None, :] - cam_pos[idx])
    z = p_cam[:, 2]
    front = z > 0.01
    H, W = image_hw
    u = K[0, 0] * p_cam[:, 0] / np.where(front, z, 1.0) + K[0, 2]
    v = K[1, 1] * p_cam[:, 1] / np.where(front, z, 1.0) + K[1, 2]
    inside = (front & (u >= W * frustum_margin) & (u <= W * (1 - frustum_margin))
              & (v >= H * frustum_margin) & (v <= H * (1 - frustum_margin)))
    out = []

    for m in np.nonzero(inside)[0]:
        i = int(idx[m])

        if depths is not None:
            d = np.asarray(depths[i]).squeeze()
            rendered = float(d[int(v[m]), int(u[m])])

            if rendered > 0.0 and rendered < z[m] - depth_tolerance:
                continue

        out.append((i, float(dists[i])))

    out.sort(key=lambda t: t[1])

    return out[:max_views]


def fuse_goal(goal: MemoryGoal, extra_views: list, cfg: MemoryNavConfig) -> dict:
    """Multi-view spatial fusion for one instance."""
    seed = goal.seed_cloud if goal.seed_cloud is not None else goal.cloud
    seed = np.asarray(seed, dtype=np.float64)
    accepted = [seed]
    cache: dict = {}
    recs = []

    for v in extra_views:
        cloud = v.get("cloud")

        if cloud is None or len(cloud) == 0:
            continue

        ov, min_d = compute_cloud_overlap(seed, np.asarray(cloud, dtype=np.float64),
                                          cfg.fusion_point_threshold, _cache=cache)
        ok = ov >= cfg.fusion_overlap
        recs.append({"keyframe_idx": int(v.get("keyframe_idx", -1)), "source": v.get("source", "?"),
                     "overlap": round(float(ov), 3), "min_dist": round(float(min_d), 3),
                     "accepted": bool(ok), "n_points": int(len(cloud))})

        if ok:
            accepted.append(np.asarray(cloud, dtype=np.float64))

    merged = np.concatenate(accepted, axis=0)
    n_raw = int(len(merged))

    if cfg.hdbscan_clean:
        merged = hdbscan_filter_cloud(merged, cfg.hdbscan_min_cluster_size,
                                      cfg.hdbscan_min_samples, HDBSCAN_MIN_KEEP_FRACTION)

    merged = subsample(merged, CLOUD_CAP)
    goal.set_cloud(merged)
    goal.fusion = {
        "n_views": len(accepted),
        "n_seed_points": int(len(seed)),
        "n_points_merged": n_raw,
        "n_points_final": int(len(merged)),
        "hdbscan_kept_fraction": round(len(merged) / n_raw, 3) if n_raw else None,
        "views": recs,
    }

    return goal.fusion


def project_cloud(cloud: np.ndarray, C_T_W: np.ndarray, K: np.ndarray, depth: np.ndarray,
                  cfg: MemoryNavConfig, max_points: Optional[int] = None):
    """Project cloud into the camera"""

    depth = np.asarray(depth).squeeze()
    H, W = depth.shape[:2]
    cap = PROJECT_MAX_POINTS if max_points is None else max_points

    if cap is not None and len(cloud) > cap:
        rng = np.random.default_rng(42)
        cloud_sub = cloud[rng.choice(len(cloud), cap, replace=False)]
    else:
        cloud_sub = cloud

    P = cloud_sub @ C_T_W[:3, :3].T + C_T_W[:3, 3]
    z = P[:, 2]
    front = z > 1e-3

    if not np.any(front):
        return None

    idx = np.nonzero(front)[0]
    P = P[front]
    z = z[front]
    u = K[0, 0] * P[:, 0] / z + K[0, 2]
    v = K[1, 1] * P[:, 1] / z + K[1, 2]
    ui = np.floor(u).astype(np.int64)
    vi = np.floor(v).astype(np.int64)
    inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)

    if not np.any(inb):
        return None

    in_idx = idx[inb]
    rendered = depth[vi[inb], ui[inb]].astype(np.float64)
    zi = z[inb]

    # 0 is an invalid pixel
    measurable = (rendered > cfg.depth_min) & (rendered < cfg.depth_max - 0.02)
    visible = measurable & (np.abs(zi - rendered) < cfg.depth_tolerance)

    return cloud_sub, in_idx, visible


def cloud_visibility(cloud: Optional[np.ndarray], C_T_W: np.ndarray, K: np.ndarray,
                     depth: np.ndarray, cfg: MemoryNavConfig) -> tuple[bool, float, int, int]:
    """is_visible, visible_fraction, n_visible, n_in_view."""
    if cloud is None or len(cloud) == 0:
        return True, 1.0, 0, 0

    res = project_cloud(cloud, C_T_W, K, depth, cfg)

    if res is None:
        return False, 0.0, 0, 0

    _, in_idx, vis = res
    n_in = int(len(in_idx))
    n_vis = int(vis.sum())
    frac = n_vis / n_in if n_in else 0.0

    return frac >= cfg.min_visible_fraction, frac, n_vis, n_in


def visible_closest_point(cloud: np.ndarray, C_T_W: np.ndarray, K: np.ndarray,
                          depth: np.ndarray, pos_xy, cfg: MemoryNavConfig) -> Optional[np.ndarray]:
    """Closest (XY) cloud point that is confirmed visible in the current depth."""
    res = project_cloud(cloud, C_T_W, K, depth, cfg)

    if res is None:
        return None

    cloud_sub, in_idx, vis = res

    if not np.any(vis):
        return None

    pts = cloud_sub[in_idx[vis]]
    pt, _ = closest_point_xy(pts, None, np.asarray(pos_xy, dtype=np.float64)[:2])

    return pt


def visible_point_indices(cloud: Optional[np.ndarray], C_T_W: np.ndarray, K: np.ndarray,
                          depth: np.ndarray, cfg: MemoryNavConfig) -> Optional[np.ndarray]:
    if cloud is None or len(cloud) == 0:
        return None

    res = project_cloud(cloud, C_T_W, K, depth, cfg, max_points=len(cloud))

    if res is None:
        return None

    _, in_idx, vis = res

    if not np.any(vis):
        return None

    return in_idx[vis]


def drive_target_point(goal: MemoryGoal, C_T_W: np.ndarray, K: np.ndarray, depth: np.ndarray,
                       pos_xy, cfg: MemoryNavConfig,
                       confirmed: Optional[np.ndarray] = None) -> np.ndarray:
    
    pos_xy = np.asarray(pos_xy, dtype=np.float64)[:2]

    if cfg.accumulate_visible and confirmed is not None:
        idx = visible_point_indices(goal.cloud, C_T_W, K, depth, cfg)

        if idx is not None:
            confirmed[idx] = True

        if confirmed.any():
            pt, _ = closest_point_xy(goal.cloud[confirmed], None, pos_xy)
            return pt

        return goal.closest_point(pos_xy)[0]

    vis_pt = visible_closest_point(goal.cloud, C_T_W, K, depth, pos_xy, cfg)

    return vis_pt if vis_pt is not None else goal.closest_point(pos_xy)[0]


def camera_forward_xy(W_T_C: np.ndarray) -> np.ndarray:
    f = W_T_C[:2, 2]
    n = np.linalg.norm(f)
    return f / n if n > 1e-9 else np.array([1.0, 0.0])


def bearing_deg(W_T_C: np.ndarray, target_xy) -> float:
    """Bearing from camera to target in degrees, [-180, 180]."""
    fwd = camera_forward_xy(W_T_C)
    d = np.asarray(target_xy, dtype=np.float64)[:2] - W_T_C[:2, 3]

    if np.linalg.norm(d) < 1e-6:
        return 0.0

    ang = np.degrees(np.arctan2(d[1], d[0]) - np.arctan2(fwd[1], fwd[0]))

    return float((ang + 180.0) % 360.0 - 180.0)


def facing_pose(xy, z: float, look_xy) -> np.ndarray:
    """W_T_C for an OpenCV camera standing at (xy, z) 
    and looking horizontally at look_xy in a Z-up world."""
    xy = np.asarray(xy, dtype=np.float64)[:2]
    d = np.asarray(look_xy, dtype=np.float64)[:2] - xy
    n = np.linalg.norm(d)
    f = d / n if n > 1e-9 else np.array([1.0, 0.0])
    T = np.eye(4)
    T[:3, 0] = [f[1], -f[0], 0.0]   # right  = down x forward
    T[:3, 1] = [0.0, 0.0, -1.0]     # down
    T[:3, 2] = [f[0], f[1], 0.0]    # forward
    T[:3, 3] = [xy[0], xy[1], z]

    return T


def _gate_once(agent, goal: MemoryGoal, cfg: MemoryNavConfig):
    C_T_W = agent.get_cam_extrinsic()
    rgb, depth = agent.get_rgbd()
    K = agent.cam_intrinsic.intrinsic_matrix

    collect = getattr(agent, "collect_keyframe", None)

    if callable(collect):
        collect(rgb, depth)

    return cloud_visibility(goal.cloud, C_T_W, K, depth, cfg)


def arrival_gate(agent, goal: MemoryGoal, cfg: MemoryNavConfig, log=print) -> dict:
    """
    1. Test the current frame.
    2. If it fails, turn to face the object centre and test again.
    """
    ok, frac, n_vis, n_in = _gate_once(agent, goal, cfg)
    info = {"visible": bool(ok), "fraction": round(frac, 4), "n_visible": n_vis,
            "n_in_view": n_in, "faced": False}

    if ok:
        return info

    agent.face_xy(goal.center[:2])
    info["faced"] = True
    ok, frac, n_vis, n_in = _gate_once(agent, goal, cfg)
    info.update(visible=bool(ok), fraction=round(frac, 4), n_visible=n_vis, n_in_view=n_in)

    return info


def is_stuck(history: list, window: int, threshold: float) -> bool:
    if len(history) < window:
        return False

    pts = np.asarray(history[-window:], dtype=np.float64)
    disp = np.linalg.norm(pts[1:] - pts[0], axis=1)

    return float(disp.max()) < threshold


def is_oscillating(history: list, window: int, ratio_thresh: float, min_path: float) -> bool:
    """Back-and-forth detector."""
    if min_path <= 0 or window <= 1 or len(history) < window:
        return False

    pts = np.asarray(history[-window:], dtype=np.float64)
    net = float(np.linalg.norm(pts[-1] - pts[0]))
    total = float(np.sum(np.linalg.norm(pts[1:] - pts[:-1], axis=1)))

    if total < min_path:
        return False

    return net / total < ratio_thresh


def opportunistic_instance(others, pos_xy, C_T_W: np.ndarray, K: np.ndarray, depth: np.ndarray,
                           cfg: MemoryNavConfig, step: int):
    """stop early at another instance that passed the memory check."""
    if not others or cfg.opportunistic_radius <= 0:
        return None

    if step % OPPORTUNISTIC_INTERVAL != 0:
        return None

    pos_xy = np.asarray(pos_xy, dtype=np.float64)[:2]
    best = None

    for g in others:
        _, d = g.closest_point(pos_xy)

        if d <= cfg.opportunistic_radius and (best is None or d < best[1]):
            best = (g, d)

    if best is None:
        return None

    g, d = best
    ok, frac, n_vis, n_in = cloud_visibility(g.cloud, C_T_W, K, depth, cfg)

    if not ok:
        return None

    gate = {"visible": True, "fraction": round(frac, 4), "n_visible": n_vis, "n_in_view": n_in,
            "faced": False, "opportunistic": True}

    return g, float(d), gate


def should_retarget(prev_goal_xy: Optional[np.ndarray], new_goal_xy: np.ndarray,
                    agent_xy: np.ndarray, cfg: MemoryNavConfig) -> bool:
    """Hysteresis on goal updates so the policy isn't reset every step."""
    if prev_goal_xy is None:
        return True

    delta = float(np.linalg.norm(new_goal_xy - prev_goal_xy))
    near = float(np.linalg.norm(agent_xy - new_goal_xy)) <= 2.0

    return delta >= GOAL_UPDATE_DELTA or (near and delta >= GOAL_UPDATE_DELTA_NEAR)


def reset_pointnav_state(agent) -> None:
    agent.planner.pointnav_policy.reset()
    agent.planner.is_first_step = True
    agent.planner.forward_failure_heat = 0
    agent.planner.rotation_heat = 0
    agent.planner.close_enough = False
    agent.planner.minimum_rho = float("inf")
    agent.planner.last_goal = None


def record_memory_nav_pose(agent) -> None:
    """Append the current camera pose to navigation_path.npy so memory
    drives show up in the per-task path."""
    try:
        W_T_C = np.linalg.inv(agent.get_cam_extrinsic())
        agent.path_taken.append(W_T_C.copy())
        np.save(agent.path_taken_file, np.array(agent.path_taken, dtype=object),
                allow_pickle=True)
    except Exception as e:
        agent.log("error", agent.logging_file, f"Error saving memory-nav pose: {e}")


def navigate_to_memory_pose(agent, goal_W_T_C: np.ndarray) -> str:
    """Navigate to a goal pose given in internal (W_T_C) coordinates."""
    reset_pointnav_state(agent)

    print(f"[SceneMemory] Navigating to memory pose: {np.round(goal_W_T_C[:3, 3], 3)}")

    for _ in range(agent.max_steps):
        if agent.episode_over:
            break

        C2_T_W = agent.get_cam_extrinsic()
        W_T_C2 = np.linalg.inv(C2_T_W)
        rgb, depth = agent.get_rgbd()
        agent.collect_keyframe(rgb, depth)

        agent.planner.nav_level = W_T_C2[2, 3] - agent.C_T_R[2, 3]

        agent.planner.update_start_goal(W_T_C2, goal_W_T_C)
        path_found = agent.planner.solve(depth=depth)
        action = agent.planner.next_action()

        if action is None or not path_found:
            break

        agent.step(action)
        agent.update_video()

    return "memory_navigation_done"


def navigate_to_memory_goal(agent, goal: MemoryGoal, cfg: MemoryNavConfig, others=None,
                            approach_only=False) -> tuple:
    """Drive to a remembered object instance with the PointNav policy."""

    K = agent.cam_intrinsic.intrinsic_matrix
    reset_pointnav_state(agent)
    info = {"steps": 0, "retargets": 0, "min_dist": None, "stop": None}
    prev_goal_xy = None
    drive_pose = None
    history = []
    min_dist = float("inf")
    overrides = 0

    # Cloud points confirmed visible at any step of this drive.
    confirmed = np.zeros(len(goal.cloud), dtype=bool)
    _log = lambda m: agent.log("info", agent.logging_file, m)

    def _finish(status, gate=None, **extra):
        info.update(extra)
        info["stop"] = status
        info["min_dist"] = round(min_dist, 3) if np.isfinite(min_dist) else None
        info["confirmed_pts"] = int(confirmed.sum())

        if gate is not None:
            info["gate"] = gate

        _log(f"[MemoryNav] {status} after {info['steps']} steps: {info}")

        return status, info

    _log(f"[MemoryNav] goal instance {goal.instance_id} (kf {goal.keyframe_idx}, "
         f"{len(goal.cloud)} pts, center {np.round(goal.center, 2)})")

    approach: list = []
    agent.memory_approach_frames = approach

    for _ in range(cfg.max_nav_steps):
        if agent.episode_over:
            return _finish("episode_over")

        C_T_W = agent.get_cam_extrinsic()
        W_T_C = np.linalg.inv(C_T_W)
        rgb, depth = agent.get_rgbd()
        agent.collect_keyframe(rgb, depth)
        approach.append(rgb)
        del approach[:-agent.n_images]
        cam_xy = W_T_C[:2, 3].copy()
        cp, dist = goal.closest_point(cam_xy)
        min_dist = min(min_dist, dist)
        agent.update_memory_goal_status(
            f"driving: {dist:.2f} m to surface, step {info['steps']}")

        # Arrival
        if dist <= cfg.stop_radius:
            if approach_only:
                return _finish("arrived", arrival_dist=round(dist, 3))

            agent.update_memory_goal_status(f"arrived ({dist:.2f} m): visibility gate")
            gate = arrival_gate(agent, goal, cfg, log=_log)
            agent.update_memory_goal_status(
                f"gate {'PASS' if gate['visible'] else 'FAIL'}: visible {gate['fraction']:.2f}")
            agent.update_video()

            return _finish("arrived_visible" if gate["visible"] else "arrived_not_visible",
                           gate=gate, arrival_dist=round(dist, 3))

        # Opportunistic stop
        opp = opportunistic_instance(others, cam_xy, C_T_W, K, depth, cfg, info["steps"])

        if opp is not None:
            og, od, gate = opp
            agent.update_memory_goal_status(
                f"passed instance {og.instance_id} ({od:.2f} m, in view) — stopping")
            agent.update_video()

            return _finish("opportunistic_stop", gate=gate,
                           opportunistic_instance=int(og.instance_id), arrival_dist=round(od, 3))

        # Dynamic goal
        target_pt = drive_target_point(goal, C_T_W, K, depth, cam_xy, cfg, confirmed)

        if drive_pose is None or should_retarget(prev_goal_xy, target_pt[:2], cam_xy, cfg):
            prev_goal_xy = target_pt[:2].copy()

            # Drive to the surface point
            drive_pose = facing_pose(target_pt[:2], W_T_C[2, 3],
                                     2 * target_pt[:2] - cam_xy)
            info["retargets"] += 1

        agent.planner.nav_level = W_T_C[2, 3] - agent.C_T_R[2, 3]
        agent.planner.update_start_goal(W_T_C, drive_pose)
        path_found = agent.planner.solve(depth=depth)
        action = agent.planner.next_action()

        if not path_found:
            return _finish("stuck", reason="planner_too_hot")

        if action is None:
            if overrides < int(cfg.max_policy_stop_overrides):
                overrides += 1
                info["policy_stop_overrides"] = overrides
                _log(f"[MemoryNav] policy stop {dist:.2f} m from the surface "
                     f"(> stop_radius {cfg.stop_radius}): override "
                     f"{overrides}/{cfg.max_policy_stop_overrides}, pushing forward")
                agent.step("move_forward")
                info["steps"] += 1
                agent.memory_nav_steps += 1
                record_memory_nav_pose(agent)
                agent.update_video()
                reset_pointnav_state(agent)
                drive_pose = None            # re-target from the new pose
                history.append(cam_xy)
                continue

            # Overrides exhausted
            if approach_only:
                return _finish("arrived", arrival_dist=round(dist, 3), policy_stop=True)

            gate = arrival_gate(agent, goal, cfg, log=_log)

            return _finish("arrived_visible" if gate["visible"] else "arrived_not_visible",
                           gate=gate, arrival_dist=round(dist, 3), policy_stop=True)

        agent.step(action)
        info["steps"] += 1
        agent.memory_nav_steps += 1
        record_memory_nav_pose(agent)
        agent.update_video()

        history.append(cam_xy)

        if is_stuck(history, cfg.stuck_window, cfg.stuck_threshold):
            return _finish("stuck", reason="no_displacement")

        if is_oscillating(history, cfg.oscillation_window, cfg.oscillation_ratio,
                          cfg.oscillation_min_path):
            return _finish("stuck", reason="oscillation")

    return _finish("max_steps")
