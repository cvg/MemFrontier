from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import faiss
import numpy as np

from vlm.client import VLMClient
from vlm.utils import (
    score_frontiers_vlm, _call_vlm, best_sam3_mask, target_presence_prompt,
    image_goal_message, _call_vlm_batch, to_single_image_prompt, is_local_vlm,
    parse_probability_response,
    segment_target_object,
    segment_target_objects_batch,
)
from vlm.models import VLMModel
from memory.goal_nav import (  # noqa: E402
    MemoryNavConfig, MemoryGoal, backproject_mask, masked_median_depth,
    reflective_corrected_depth, CLOUD_CAP, REFLECTIVE_RING_PX, REFLECTIVE_DEPTH_GAP,
    group_views_into_goals, find_nearby_cameras, fuse_goal,
)

logger = logging.getLogger(__name__)


class SceneMemory:
    """Incremental keyframe memory with SigLip2 retrieval and VLM verification.

    Args:
        device: torch device string
        translation_threshold: min translation (m) between keyframes
        rotation_threshold_deg: min rotation (deg) between keyframes
        top_k: number of SigLip2 candidates to retrieve
        floor_tolerance: max Y-difference (internal coords) to consider same floor
    """

    def __init__(
        self,
        device: str = "cuda",
        translation_threshold: float = 1.0,
        rotation_threshold_deg: float = 30.0,
        top_k: int = 5,
        floor_tolerance: float = 0.75,
        keyframe_dir: str | None = None,
        keyframe_vlm: "str | VLMModel | None" = "gpt-5.5",
        frontier_vlm: "str | VLMModel | None" = "gpt-5.5",
        vlm_threshold: float = 0.7,
        vlm_workers: int = 8,
        verify_batch: bool = False,
    ):
        self.device = device
        self.verify_batch = bool(verify_batch)

        self.keyframe_vlm = self._parse_vlm(keyframe_vlm)
        self.frontier_vlm = self._parse_vlm(frontier_vlm)

        self.vlm_threshold = float(vlm_threshold)

        self.vlm_workers = max(1, int(vlm_workers))
        self.translation_threshold = translation_threshold
        self.rotation_threshold_deg = rotation_threshold_deg
        self.top_k = top_k
        self.floor_tolerance = floor_tolerance
        self.keyframe_dir = keyframe_dir  # if set, keyframes are written to disk incrementally
        self.save_images = False          # --save-images: write the query debug images

        # Entry storage
        self.images: list[np.ndarray] = []           # RGB uint8
        self.depths: list[np.ndarray] = []            # float depth
        self.poses: list[np.ndarray] = []             # 4x4 W_T_C (camera-in-world)
        self.features: list[np.ndarray] = []          # 1xD SigLIP2 feature vectors
        self.types: list[str] = []                   # "keyframe" or "frontier"
        self.descriptions: list[str] = []            # text description (frontier entries only)
        self.frontier_positions: list[np.ndarray | None] = []  # frontier pos3d
        self.frontier_poses: list[np.ndarray | None] = []  # frontier pose6d
        self.gains: list[float] = []                 # FrontierNet u_gain

        self.frontier_keywords: list[list[str]] = []

        self._pruned_indices: set[int] = set()

        self._index: faiss.IndexFlatIP | None = None
        self._ft_index: faiss.IndexIDMap | None = None
        self._feature_dim: int | None = None

        self._feature_extractor = None
        self._vlm_client = VLMClient("vlm", port=12185)
        _ = self.feature_extractor

        self._all_keyframe_positions: list[np.ndarray] = []
        self._all_keyframe_pose_indices: list[int] = []

        self._frontier_dedup_radius_sq: float = 0.5 ** 2

        self._trans_threshold_sq = translation_threshold ** 2
        self._cos_rot_threshold = np.cos(np.radians(rotation_threshold_deg - 0.5))

    @staticmethod
    def _parse_vlm(value) -> "VLMModel | None":
        """Parse a VLM spec from config: VLMModel, model-id string, or "local"/None
        (None routes through the local vlm_server client)."""
        if value is None or isinstance(value, VLMModel):
            return value

        value = str(value).strip()

        if value.lower() in ("local", "vlm_server", ""):
            return None

        try:
            return VLMModel(value)
        except ValueError:
            valid = ", ".join(m.value for m in VLMModel)
            raise ValueError(
                f"Unknown VLM model '{value}' in scene_memory config. "
                f"Use 'local' or one of: {valid}"
            )

    @classmethod
    def from_config(cls, fn_config: dict, device: str = "cuda",
                    top_k: int | None = None) -> "SceneMemory":
        """Build a SceneMemory from the config."""
        sm_cfg = fn_config.get("scene_memory") or {}
        return cls(
            device=device,
            top_k=top_k if top_k is not None else int(sm_cfg.get("top_k", 10)),
            keyframe_vlm=sm_cfg.get("keyframe_vlm", "gpt-4o"),
            frontier_vlm=sm_cfg.get("frontier_vlm", "gpt-4o"),
            vlm_threshold=float(fn_config.get("termination_threshold", 0.7)),
            verify_batch=bool(sm_cfg.get("verify_batch", False)),
            vlm_workers=int(sm_cfg.get("vlm_workers", 8)),
        )

    @property
    def feature_extractor(self):
        if self._feature_extractor is None:
            print("[SceneMemory] Loading SigLIP2...", flush=True)
            from memory.siglip2 import SigLIP2FeatureExtractor
            self._feature_extractor = SigLIP2FeatureExtractor(device=self.device)
            self._feature_dim = self._feature_extractor.feature_dim
            self._index = faiss.IndexFlatIP(self._feature_dim)
            self._ft_index = faiss.IndexIDMap(faiss.IndexFlatIP(self._feature_dim))
            print(f"[SceneMemory] SigLIP2 loaded (feature_dim={self._feature_dim})", flush=True)

        return self._feature_extractor

    @property
    def num_keyframes(self) -> int:
        """Total number of entries (keyframes + frontiers)."""
        return len(self.images)

    @property
    def num_pure_keyframes(self) -> int:
        return self.types.count("keyframe")

    # Event log
    def log_event(self, event: str, **data) -> None:
        if self.keyframe_dir is None:
            return

        import json as _json
        import time as _time
        entry = {"t": round(_time.time(), 2), "event": event, **data}

        try:
            os.makedirs(self.keyframe_dir, exist_ok=True)

            with open(os.path.join(self.keyframe_dir, "events.jsonl"), "a") as f:
                f.write(_json.dumps(entry, default=self._json_default) + "\n")
        except Exception as e:
            logger.debug(f"[SceneMemory] event log write failed: {e}")

    @staticmethod
    def _json_default(o):
        if isinstance(o, np.ndarray):
            return np.round(o.astype(float), 3).tolist()

        if isinstance(o, (np.floating, np.integer)):
            return round(float(o), 4)

        return str(o)

    def _is_keyframe(self, pose: np.ndarray) -> bool:
        """Accept if pose is a new position OR a new rotation at an existing position."""
        if self.num_pure_keyframes == 0:
            return True

        curr_t = pose[:3, 3]
        curr_R = pose[:3, :3]

        all_pos = np.stack(self._all_keyframe_positions)  # (N, 3)
        dists_sq = np.sum((all_pos - curr_t) ** 2, axis=1)
        nearby_idxs = np.where(dists_sq < self._trans_threshold_sq)[0]

        if len(nearby_idxs) == 0:
            return True

        for idx in nearby_idxs:
            nearby_R = self.poses[self._all_keyframe_pose_indices[idx]][:3, :3]
            trace = np.sum(curr_R * nearby_R)
            cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)

            if cos_angle > self._cos_rot_threshold:
                return False

        return True

    def maybe_add_keyframe(self, rgb: np.ndarray, depth: np.ndarray, pose: np.ndarray) -> bool:
        """Actually adds the keyframe"""
        
        if not self._is_keyframe(pose):
            return False

        feat = self.feature_extractor.extract_image_features([rgb])  # (1, D)

        self.images.append(rgb.copy())
        self.depths.append(depth.copy())
        self.poses.append(pose.copy())
        self.features.append(feat)
        self.types.append("keyframe")
        self.descriptions.append("")
        self.frontier_positions.append(None)
        self.frontier_poses.append(None)
        self.gains.append(0.0)
        self.frontier_keywords.append([])

        self._index.add(feat.astype(np.float32))

        self._all_keyframe_positions.append(pose[:3, 3].copy())
        self._all_keyframe_pose_indices.append(len(self.poses) - 1)

        idx = self.num_keyframes - 1
        logger.info(f"[SceneMemory] Added keyframe #{idx} (pos={np.round(pose[:3, 3], 2)})")

        if self.keyframe_dir is not None:
            self._write_entry(idx)

        return True

    def add_frontier(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        pose: np.ndarray,
        description: str,
        frontier_pos3d: np.ndarray | None = None,
        frontier_pose6d: np.ndarray | None = None,
        u_gain: float = 0.0,
        keywords: list[str] | None = None,
    ) -> int:
        """Add a frontier to scene memory"""

        # Deduplicate against already-storedfrontier
        if frontier_pos3d is not None:
            pos = np.asarray(frontier_pos3d, dtype=float)

            for i, fp in enumerate(self.frontier_positions):
                if fp is None or i in self._pruned_indices or self.types[i] != "frontier":
                    continue

                if np.sum((fp - pos) ** 2) < self._frontier_dedup_radius_sq:
                    logger.debug(
                        f"[SceneMemory] Skipping duplicate frontier at {np.round(pos, 2)}"
                    )
                    return -1

        embed_text = description.removeprefix("unexplored ").strip()
        feat = self.feature_extractor.extract_text_features(embed_text)

        # Encode each keyword separately so we can max-pool at query time.
        kw_list = [k.strip().lower() for k in (keywords or []) if k and k.strip()]
        kw_unique: list[str] = []
        _seen = {embed_text.lower()}

        for k in kw_list:
            if k not in _seen:
                _seen.add(k)
                kw_unique.append(k)

        kw_feats = None

        if kw_unique:
            kw_feats = np.vstack([
                self.feature_extractor.extract_text_features(k) for k in kw_unique
            ])

        idx = len(self.images)
        self.images.append(rgb.copy())
        self.depths.append(depth.copy())
        self.poses.append(pose.copy())
        self.features.append(feat)
        self.types.append("frontier")
        self.descriptions.append(description)
        self.frontier_positions.append(
            np.asarray(frontier_pos3d, dtype=float).copy() if frontier_pos3d is not None else None
        )
        self.frontier_poses.append(
            np.asarray(frontier_pose6d, dtype=float).copy() if frontier_pose6d is not None else None
        )
        self.gains.append(float(u_gain))
        self.frontier_keywords.append(kw_unique)
        self._index.add(feat.astype(np.float32))
        self._ft_index_add(idx, feat, kw_feats)

        logger.info(
            f"[SceneMemory] Added frontier #{idx} "
            f"(pos={np.round(pose[:3, 3], 2)}): {description[:60]}"
            + (f"  kws={kw_unique}" if kw_unique else "")
        )

        self.log_event(
            "add_frontier", sm_idx=idx, pos3d=frontier_pos3d,
            gain=float(u_gain), description=description[:80], keywords=kw_unique,
        )

        if self.keyframe_dir is not None:
            self._write_entry(idx)

        return idx

    def find_frontier_entry(self, frontier_pos3d) -> int | None:
        """Index of the stored frontier entry at this position."""
        if frontier_pos3d is None:
            return None

        pos = np.asarray(frontier_pos3d, dtype=float)
        best, best_d = None, self._frontier_dedup_radius_sq

        for i, fp in enumerate(self.frontier_positions):
            if fp is None or i in self._pruned_indices or self.types[i] != "frontier":
                continue

            d = float(np.sum((fp - pos) ** 2))

            if d < best_d:
                best, best_d = i, d

        return best

    def update_frontier_geometry(
        self, sm_idx: int, pos3d, pose6d, gain: float,
        merged_from: list | None = None,
    ) -> None:
        """Overwrite a frontier entry's geometry after a ft_manager merge."""
        old_pos = self.frontier_positions[sm_idx]
        new_pos = np.asarray(pos3d, dtype=float).copy()
        drift = (float(np.linalg.norm(new_pos - old_pos))
                 if old_pos is not None else None)
        self.frontier_positions[sm_idx] = new_pos
        self.frontier_poses[sm_idx] = (
            np.asarray(pose6d, dtype=float).copy() if pose6d is not None else None
        )
        self.gains[sm_idx] = float(gain)

        if drift is not None and drift > 0.05:
            print(f"[SceneMemory] Frontier sm_{sm_idx} moved {drift:.2f}m by merge: "
                  f"{np.round(old_pos, 2)} -> {np.round(new_pos, 2)}")

        self.log_event(
            "frontier_geometry_update", sm_idx=sm_idx, drift_m=drift,
            old_pos3d=old_pos, new_pos3d=new_pos, gain=float(gain),
            merged_from=merged_from,
        )

    def prune_entries(self, sm_idxs: list[int], reason: str) -> None:
        """Soft delete SM entries."""
        newly = [i for i in sm_idxs if i not in self._pruned_indices]
        self._pruned_indices.update(newly)

        if newly:
            self.log_event("prune_entries", sm_idxs=newly, reason=reason)

    def _entry_paths(self, idx: int) -> tuple[str, str, str]:
        """Return (subfolder, img_path, dep_path) for a given entry index."""
        if self.types[idx] == "keyframe":
            sub = "keyframes"
            prefix = "kf"
        else:
            sub = "frontiers"
            prefix = "ft"

        img_dir = os.path.join(self.keyframe_dir, sub, "images")
        dep_dir = os.path.join(self.keyframe_dir, sub, "depth")
        img_path = os.path.join(img_dir, f"{prefix}_{idx:04d}.jpg")
        dep_path = os.path.join(dep_dir, f"{prefix}_{idx:04d}.npy")

        return sub, img_path, dep_path

    def _write_entry(self, idx: int):
        """Write a single memory entry to its subfolder."""
        sub, img_path, dep_path = self._entry_paths(idx)
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        os.makedirs(os.path.dirname(dep_path), exist_ok=True)
        cv2.imwrite(img_path, cv2.cvtColor(self.images[idx], cv2.COLOR_RGB2BGR))
        np.save(dep_path, self.depths[idx])

        if self.types[idx] == "frontier":
            txt_path = img_path.replace(".jpg", ".txt")
            fp = self.frontier_positions[idx]
            ft_pose = self.frontier_poses[idx]

            with open(txt_path, "w") as f:
                f.write(f"idx: {idx}\n")
                f.write(f"description: {self.descriptions[idx]}\n")
                f.write(f"frontier_pos3d: {fp.tolist() if fp is not None else None}\n")
                f.write(f"frontier_pose6d:\n{ft_pose if ft_pose is not None else None}\n")
                f.write(f"pose_W_T_C:\n{self.poses[idx]}\n")

        self._write_manifests(only=self.types[idx])

    def _write_manifests(self, only: str | None = None):
        import json as _json
        os.makedirs(self.keyframe_dir, exist_ok=True)

        kf_meta, ft_meta = [], []

        for i in range(len(self.images)):
            if i in self._pruned_indices:
                continue

            _, img_path, dep_path = self._entry_paths(i)
            entry = {
                "idx": i,
                "image": os.path.relpath(img_path, self.keyframe_dir),
                "depth": os.path.relpath(dep_path, self.keyframe_dir),
                "pose_W_T_C": self.poses[i].tolist(),
                "description": self.descriptions[i],
            }

            if self.types[i] == "keyframe":
                kf_meta.append(entry)
            else:
                if self.frontier_positions[i] is not None:
                    entry["frontier_pos3d"] = self.frontier_positions[i].tolist()

                if self.frontier_poses[i] is not None:
                    entry["frontier_pose6d"] = self.frontier_poses[i].tolist()

                ft_meta.append(entry)

        if only != "frontier":
            with open(os.path.join(self.keyframe_dir, "keyframes.json"), "w") as f:
                _json.dump({"num_keyframes": len(kf_meta), "keyframes": kf_meta}, f, indent=2)

        if only != "keyframe":
            with open(os.path.join(self.keyframe_dir, "frontiers.json"), "w") as f:
                _json.dump({"num_frontiers": len(ft_meta), "frontiers": ft_meta}, f, indent=2)

    def save_keyframes(self, save_dir: str):
        """save keyframes to a directory."""
        if self.keyframe_dir is not None:
            # Already written incrementally — nothing to do
            return

        self.keyframe_dir = os.path.join(save_dir, "memory")

        for idx in range(len(self.images)):
            if idx not in self._pruned_indices:
                self._write_entry(idx)

        n_kf = self.types.count("keyframe")
        n_ft = self.types.count("frontier") - len(self._pruned_indices)
        print(f"[SceneMemory] Saved {n_kf} keyframes + {n_ft} frontiers to {self.keyframe_dir}")

    def clear(self):
        """Clear all stored entries and reset the index."""
        self.images.clear()
        self.depths.clear()
        self.poses.clear()
        self.features.clear()
        self.types.clear()
        self.descriptions.clear()
        self.frontier_positions.clear()
        self.frontier_poses.clear()
        self.gains.clear()
        self.frontier_keywords.clear()
        self._pruned_indices.clear()

        if self._index is not None:
            self._index.reset()

        if self._ft_index is not None:
            self._ft_index.reset()

        self._all_keyframe_positions.clear()
        self._all_keyframe_pose_indices.clear()

    def _ft_index_add(self, idx: int, desc_feat: np.ndarray,
                      kw_feats: np.ndarray | None) -> None:
        """Put a frontier entry's description + keyword vectors into FAISS."""
        vecs = [np.asarray(desc_feat, dtype=np.float32).reshape(1, -1)]

        if kw_feats is not None and np.asarray(kw_feats).size > 0:
            vecs.append(np.asarray(kw_feats, dtype=np.float32).reshape(-1, vecs[0].shape[1]))

        vecs = np.ascontiguousarray(np.vstack(vecs))
        self._ft_index.add_with_ids(vecs, np.full(len(vecs), idx, dtype=np.int64))

    def frontier_query_scores(self, query_feat: np.ndarray,
                              allowed: set[int]) -> dict[int, float]:
        """Cosine similarity of every frontier entry"""
        scores = {i: -1.0 for i in allowed}

        if self._ft_index is None or self._ft_index.ntotal == 0 or not allowed:
            return scores

        q = np.ascontiguousarray(np.asarray(query_feat, dtype=np.float32).reshape(1, -1))
        sims, ids = self._ft_index.search(q, self._ft_index.ntotal)

        for sim, idx in zip(sims[0].tolist(), ids[0].tolist()):
            if idx in scores and sim > scores[idx]:
                scores[idx] = float(sim)

        return scores

    def query_siglip(
        self,
        target: str | None = None,
        top_k: int | None = None,
        floor_y: float | None = None,
        query_image: np.ndarray | None = None,
    ) -> tuple[list[int], list[float], list[float]]:
        """Query the memory with a target using SigLip2."""
        if self.num_keyframes == 0:
            return [], [], []

        if query_image is not None:
            query_feat = self.feature_extractor.extract_image_features([query_image])
        else:
            query_feat = self.feature_extractor.extract_text_features(target)
        k = min(top_k or self.top_k, self.num_keyframes)

        allowed = {
            i for i, pose in enumerate(self.poses)
            if self.types[i] == "keyframe"
            and i not in self._pruned_indices
            and (floor_y is None or abs(pose[2, 3] - floor_y) <= self.floor_tolerance)
        }

        if not allowed:
            return [], [], []

        k = min(k, len(allowed))

        # cosine search
        if self._index.ntotal != len(self.features):
            self._index.reset()
            self._index.add(np.vstack(self.features).astype(np.float32))

        sims, ids = self._index.search(query_feat.astype(np.float32), self._index.ntotal)
        indices, raw_scores_top = [], []

        for sim, idx in zip(sims[0].tolist(), ids[0].tolist()):
            if idx in allowed:
                indices.append(int(idx))
                raw_scores_top.append(float(sim))

                if len(indices) >= k:
                    break

        # image queries keep the raw cosine
        if query_image is None and hasattr(self.feature_extractor, 'similarity_to_probability'):
            scores = self.feature_extractor.similarity_to_probability(
                np.array(raw_scores_top)
            ).tolist()
        else:
            scores = raw_scores_top

        return indices, scores, raw_scores_top

    def _vlm_request(self, parts: list) -> dict:
        if self.keyframe_vlm is not None:
            return {"response": _call_vlm(self.keyframe_vlm, parts)}

        grid, text = to_single_image_prompt(parts)
        return self._vlm_client.send_request(image=grid, prompt=text)

    def _parse_vlm_response(self, raw: str) -> dict:
        return parse_probability_response(raw, self.vlm_threshold)

    def _image_goal_request(self, keyframe_idx: int, goal_image: np.ndarray,
                            save_dir: str | None = None, rank: int | None = None) -> list:
        """The image-goal check message."""
        kf_img = self.images[keyframe_idx]
        parts = image_goal_message(goal_image, kf_img, with_visibility=True,
                                 right_desc="a keyframe from the robot's memory",
                                 right_name="the keyframe")

        if self.save_images and save_dir is not None:
            h_kf, w_kf = kf_img.shape[:2]
            h_g, w_g = goal_image.shape[:2]
            goal_resized = (cv2.resize(goal_image, (int(w_g * h_kf / h_g), h_kf))
                            if h_g != h_kf else goal_image)
            _rank_tag = f"rank{rank}_" if rank is not None else ""
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"memory_image_pair_{_rank_tag}kf{keyframe_idx}.png"),
                        cv2.cvtColor(np.concatenate([goal_resized, kf_img], axis=1),
                                     cv2.COLOR_RGB2BGR))

        return parts

    def verify_with_vlm(
        self,
        keyframe_idx: int,
        target: str,
        is_description: bool = False,
        goal_image: np.ndarray | None = None,
        object_category: str | None = None,
        save_dir: str | None = None,
        rank: int | None = None,
    ) -> dict:
        """Ask the keyframe VLM whether the target is visible in a stored keyframe."""
        if goal_image is not None:
            parts = self._image_goal_request(keyframe_idx, goal_image, save_dir, rank)
        else:
            prompt = target_presence_prompt(target, is_description=is_description, with_visibility=True)
            parts = [prompt, self.images[keyframe_idx]]

        response = self._vlm_request(parts)

        return self._parse_vlm_response(response.get("response", ""))

    def _verify_candidates(
        self,
        indices: list,
        target: str,
        is_description: bool = False,
        goal_image: np.ndarray | None = None,
        object_category: str | None = None,
        save_dir: str | None = None,
    ) -> list:

        def _one(item):
            rank, kf_idx = item
            return self.verify_with_vlm(
                kf_idx, target, is_description=is_description, goal_image=goal_image,
                object_category=object_category, save_dir=save_dir, rank=rank)

        items = list(enumerate(indices))

        if not is_local_vlm(self.keyframe_vlm):
            return self._map_vlm(_one, items)

        try:
            if goal_image is not None:
                parts_list = [self._image_goal_request(kf, goal_image, save_dir, rank)
                              for rank, kf in items]
            else:
                prompt = target_presence_prompt(target, is_description=is_description,
                                                with_visibility=True)
                parts_list = [[prompt, self.images[kf]] for _, kf in items]

            raws = _call_vlm_batch(self.keyframe_vlm, parts_list)
        except Exception as e:
            print(f"[SceneMemory] batched keyframe verification failed ({e}); verifying one by one")
            return self._map_vlm(_one, items)

        return [r if isinstance(r, Exception) else self._parse_vlm_response(r) for r in raws]

    def _map_vlm(self, fn, items: list) -> list:
        def _safe(item):
            try:
                return fn(item)
            except Exception as e:
                return e

        n = min(self.vlm_workers, len(items))

        if n <= 1:
            return [_safe(it) for it in items]

        with ThreadPoolExecutor(max_workers=n) as pool:
            return list(pool.map(_safe, items))

    @staticmethod
    def _view_rank_key(r: dict) -> tuple:
        """Sort key (descending) for VLM-passed candidates."""
        conf = float(r.get("vlm_confidence") or 0.0)
        vis = r.get("vlm_visibility")
        return (vis if vis is not None else conf, conf)

    def _retrieve_and_verify(
        self,
        target: str,
        agent_floor_y: float,
        is_description: bool = False,
        goal_image: np.ndarray | None = None,
        object_category: str | None = None,
        save_dir: str | None = None,
    ):
        """SigLIP2 top-k and VLM verification of every candidate."""
        if self.num_pure_keyframes == 0:
            print("[SceneMemory] No keyframes stored yet.")
            return None

        # SigLIP2 coarse retrieval
        indices, scores, raw_scores = self.query_siglip(
            target, floor_y=agent_floor_y, query_image=goal_image,
        )

        if not indices:
            return None

        print(f"[SceneMemory] SigLip2 top-{len(indices)} for '{target}' "
              f"(floor Y={agent_floor_y:.2f}): cosine={[f'{s:.3f}' for s in raw_scores]}")

        # VLM verification
        outcomes = self._verify_candidates(
            indices, target, is_description=is_description, goal_image=goal_image,
            object_category=object_category, save_dir=save_dir)

        vlm_results: list[dict] = []

        for rank, (kf_idx, sig_score, vlm_res) in enumerate(zip(indices, scores, outcomes)):
            if isinstance(vlm_res, Exception):
                print(f"[SceneMemory]   #{rank} kf={kf_idx} VLM error: {vlm_res}")
                vlm_res = {"response": f"Error: {vlm_res}", "confidence": 0.0,
                           "detected": False, "visibility": None}

            entry = {
                "rank": rank,
                "keyframe_idx": int(kf_idx),
                "siglip_score": float(sig_score),
                "vlm_detected": vlm_res["detected"],
                "vlm_confidence": vlm_res["confidence"],
                "vlm_visibility": vlm_res.get("visibility"),
                "vlm_response": vlm_res["response"],
            }
            vlm_results.append(entry)
            status = "yes" if vlm_res["detected"] else "no"
            _vis = vlm_res.get("visibility")
            print(f"[SceneMemory]   #{rank} kf={kf_idx} sig={sig_score:.3f} "
                  f"vlm={vlm_res['confidence']:.1f} vis={'-' if _vis is None else f'{_vis:.1f}'} {status}")

        detected = [r for r in vlm_results if r["vlm_detected"]]
        detected.sort(key=self._view_rank_key, reverse=True)

        return indices, scores, raw_scores, vlm_results, detected

    # Goal localisation
    def localize_goals(
        self,
        candidates: list[dict],
        target: str,
        cam_intrinsic: np.ndarray,
        agent_xy,
        nav_cfg: MemoryNavConfig,
        is_description: bool = False,
        segmentation_model: str = "sam3",
        object_category: str | None = None,
        save_dir: str | None = None,
    ) -> tuple[list[MemoryGoal], list[dict]]:
        """Turn candidate keyframes into 3D object-instance goals."""
        K = np.asarray(cam_intrinsic, dtype=np.float64)
        sam3_prompt = object_category if object_category else target
        views: list[dict] = []
        view_log: list[dict] = []
        self._last_query_agent_xy = np.asarray(agent_xy, dtype=float)[:2]

        # SAM3 on every candidate
        segs = self._segment_keyframes(
            [c["keyframe_idx"] for c in candidates], target, nav_cfg, is_description,
            segmentation_model, sam3_prompt)

        for cand in candidates:
            kf_idx = int(cand["keyframe_idx"])
            view, status, extra = self._localize_view(
                kf_idx, target, K, nav_cfg, is_description, segmentation_model, sam3_prompt,
                seg=segs.get(kf_idx))
            cand["sam3_mask"] = extra.get("has_mask", False)
            entry = {"keyframe_idx": kf_idx, "rank": cand.get("rank"), "status": status, **extra}
            view_log.append(entry)

            if view is None:
                continue

            score = cand.get("vlm_confidence")

            if score is None:
                score = cand.get("siglip_score", 0.0)

            view["score"] = float(score or 0.0)
            view["vlm_result"] = {
                "detected": cand.get("vlm_detected"),
                "confidence": cand.get("vlm_confidence"),
                "visibility": cand.get("vlm_visibility"),
                "response": cand.get("vlm_response"),
            }
            views.append(view)

        goals = group_views_into_goals(views, agent_xy, nav_cfg)

        if goals and nav_cfg.fusion_enabled:
            processed = {int(c["keyframe_idx"]) for c in candidates}
            self._fuse_goals(goals, views, processed, target, K, nav_cfg, is_description,
                             segmentation_model, sam3_prompt, view_log)

        if goals:
            axy = np.asarray(agent_xy, dtype=float)[:2]
            desc = ", ".join(
                f"inst{g.instance_id}(kf{g.keyframe_idx}, {len(g.source_keyframes)} views, "
                f"{g.closest_point(axy)[1]:.1f} m)" for g in goals)
            print(f"[SceneMemory] {len(views)} view(s) -> {len(goals)} instance(s), nearest first: {desc}")

        if self.save_images and save_dir is not None and goals:
            self._save_goal_visualizations(goals, target, save_dir)

        return goals, view_log

    def _segment_keyframes(self, kf_idxs, target, nav_cfg, is_description,
                           segmentation_model, sam3_prompt) -> dict:
        """SAM3 on several stored keyframes in ONE server request (the server
        batches the GPU forward `nav_cfg.sam3_batch_size` images at a time).
        Returns {keyframe_idx: (masks, seg_vis)} -- or the exception for every
        keyframe when the request itself failed -- for `_localize_view(seg=...)`."""
        kf_idxs = list(dict.fromkeys(int(k) for k in kf_idxs))

        if not kf_idxs:
            return {}

        try:
            segs = segment_target_objects_batch(
                [self.images[k] for k in kf_idxs],
                target_object=target if is_description else sam3_prompt,
                segmentation_model=segmentation_model,
                is_description=is_description,
                object_category=sam3_prompt,
                sam3_confidence_threshold=nav_cfg.sam3_confidence_threshold,
                batch_size=nav_cfg.sam3_batch_size,
            )
        except Exception as seg_e:
            print(f"[SceneMemory]   SAM3 batch error on {len(kf_idxs)} keyframe(s): {seg_e}")
            return {k: seg_e for k in kf_idxs}

        return dict(zip(kf_idxs, segs))

    def _localize_view(self, kf_idx, target, K, nav_cfg, is_description,
                       segmentation_model, sam3_prompt, seg=None):
        """backprojection from mask."""
        kf_image = self.images[kf_idx]
        kf_depth = self.depths[kf_idx]
        kf_pose = self.poses[kf_idx]
        extra = {"has_mask": False}

        if seg is None:
            try:
                seg = segment_target_object(
                    rgb_composition=kf_image,
                    n_images=1,
                    target_object=target if is_description else sam3_prompt,
                    is_description=is_description,
                    segmentation_model=segmentation_model,
                    object_category=sam3_prompt,
                    full_image=True,
                    sam3_confidence_threshold=nav_cfg.sam3_confidence_threshold,
                )
            except Exception as seg_e:
                seg = seg_e

        if isinstance(seg, Exception):
            print(f"[SceneMemory]   SAM3 error on kf={kf_idx}: {seg}")
            return None, f"sam3_error: {seg}", extra

        has_mask = seg is not None and len(seg) == 2 and len(seg[0]) > 0
        extra["has_mask"] = bool(has_mask)

        if not has_mask:
            print(f"[SceneMemory]   kf={kf_idx} — SAM3 returned no mask")
            return None, "no_mask", extra

        masks, seg_vis = seg

        # argmax over SAM3 scores
        best = best_sam3_mask(masks)
        extra["n_masks"] = int(len(masks))
        extra["sam3_score"] = (round(float(best["score"]), 3)
                               if best.get("score") is not None else None)
        mask_arr = np.array(best["mask"], dtype=np.uint8)
        dh, dw = kf_depth.shape[:2]

        if mask_arr.shape != (dh, dw):
            mask_arr = cv2.resize(mask_arr, (dw, dh), interpolation=cv2.INTER_NEAREST)

        kf_depth, refl = reflective_corrected_depth(
            mask_arr, kf_depth, REFLECTIVE_RING_PX, REFLECTIVE_DEPTH_GAP,
            nav_cfg.depth_min, nav_cfg.depth_max)

        if refl.get("reflective"):
            extra["reflective"] = refl
            print(f"[SceneMemory]   kf={kf_idx} — reflective mask: depth {refl['mask_median']} m "
                  f"inside vs {refl['ring_median']} m around, using the ring depth")

        med = masked_median_depth(mask_arr, kf_depth, nav_cfg.depth_min, nav_cfg.depth_max)
        extra["median_depth"] = round(med, 2) if med is not None else None

        if med is None:
            print(f"[SceneMemory]   kf={kf_idx} — mask has no valid depth, dropping")
            return None, "no_valid_depth", extra

        if med > nav_cfg.max_mask_median_depth:
            print(f"[SceneMemory]   kf={kf_idx} — mask median depth {med:.1f} m > "
                  f"{nav_cfg.max_mask_median_depth:.1f} m, dropping (too far)")
            return None, "too_far", extra

        cloud = backproject_mask(mask_arr, kf_depth, K, kf_pose,
                                 nav_cfg.depth_min, nav_cfg.depth_max, cap=CLOUD_CAP)

        if cloud is None:
            return None, "empty_cloud", extra

        extra["n_points"] = int(len(cloud))
        print(f"[SceneMemory]   kf={kf_idx} — SAM3 mask OK (score {extra['sam3_score']}, "
              f"best of {extra['n_masks']}), median depth {med:.1f} m, {len(cloud)} pts")
        view = {
            "keyframe_idx": kf_idx, "cloud": cloud, "pose": kf_pose, "score": 0.0,
            "vlm_result": {}, "mask_raw": mask_arr, "seg_vis": seg_vis,
            "image": kf_image, "depth": kf_depth,
        }

        return view, "ok", extra

    def _fuse_goals(self, goals, views, processed, target, K, nav_cfg, is_description,
                    segmentation_model, sam3_prompt, view_log):
        """Multi-view spatial fusion."""
        views_by_kf = {int(v["keyframe_idx"]): v for v in views}
        kf_indices = [i for i, t in enumerate(self.types)
                      if t == "keyframe" and i not in self._pruned_indices]

        if not kf_indices:
            return

        poses = [self.poses[i] for i in kf_indices]
        depths = [self.depths[i] for i in kf_indices]
        image_hw = self.depths[kf_indices[0]].shape[:2]
        pos_of = {kf: p for p, kf in enumerate(kf_indices)}
        exclude = {pos_of[kf] for kf in processed if kf in pos_of}
        budget = int(nav_cfg.fusion_max_neighbors_total)

        # pick every instance's neighbour 
        plan: list[tuple[list, list]] = []
        pending: list[int] = []

        for g in goals:
            members = [views_by_kf[k] for k in g.source_keyframes[1:] if k in views_by_kf]
            slots = max(0, nav_cfg.fusion_max_views - 1 - len(members))
            nearby = []

            if slots > 0 and budget > 0:
                nearby = find_nearby_cameras(
                    g.center, poses, K, image_hw, depths=depths, exclude=exclude,
                    max_distance=nav_cfg.fusion_max_distance, max_views=min(slots, budget),
                    frustum_margin=nav_cfg.fusion_frustum_margin,
                    depth_tolerance=nav_cfg.depth_tolerance)

                for pos, _dist in nearby:
                    kf = kf_indices[pos]

                    if kf not in pending:
                        pending.append(kf)
                        budget -= 1

            plan.append((members, nearby))

        segs = self._segment_keyframes(pending, target, nav_cfg, is_description,
                                       segmentation_model, sam3_prompt)
        neighbor_cache: dict = {}

        for g, (members, nearby) in zip(goals, plan):
            extra = [dict(v, source="member") for v in members]
            n_nb_found = len(nearby)

            for pos, dist in nearby:
                kf = kf_indices[pos]

                if kf not in neighbor_cache:
                    v, status, ex = self._localize_view(
                        kf, target, K, nav_cfg, is_description, segmentation_model, sam3_prompt,
                        seg=segs.get(kf))
                    neighbor_cache[kf] = v
                    view_log.append({"keyframe_idx": kf, "role": "neighbor",
                                     "for_instance": g.instance_id, "dist": round(dist, 2),
                                     "status": status, **ex})

                v = neighbor_cache[kf]

                if v is not None:
                    extra.append(dict(v, source="neighbor"))

            info = fuse_goal(g, extra, nav_cfg)
            info["n_members"] = len(members)
            info["n_neighbors_found"] = n_nb_found
            n_acc = sum(1 for r in info["views"] if r["accepted"])
            print(f"[SceneMemory]   fusion inst{g.instance_id}: seed kf{g.keyframe_idx} + "
                  f"{n_acc}/{len(info['views'])} views accepted ({len(members)} members, "
                  f"{n_nb_found} neighbours), {info['n_points_merged']} -> {info['n_points_final']} pts "
                  f"after HDBSCAN, centre {np.round(g.center, 2)}")

        # Re-order nearest-first with the fused clouds
        agent_xy = getattr(self, "_last_query_agent_xy", None)

        if agent_xy is not None:
            goals.sort(key=lambda g: g.closest_point(agent_xy)[1])

            for i, g in enumerate(goals):
                g.instance_id = i

    def query_goal_candidates(
        self,
        target: str,
        agent_floor_y: float,
        agent_xy,
        cam_intrinsic: np.ndarray,
        nav_cfg: MemoryNavConfig,
        save_dir: str | None = None,
        is_description: bool = False,
        goal_image: np.ndarray | None = None,
        segmentation_model: str = "sam3",
        object_category: str | None = None,
        require_vlm: bool = True,
        top_k: int | None = None,
    ) -> tuple[list[MemoryGoal], dict]:
        """Full memory query, nearest first."""
        info = {
            "used": False,
            "num_keyframes": self.num_keyframes,
            "top1_siglip_score": None,
            "vlm_candidates": None,
            "n_vlm_detected": None,
            "views": [],
            "n_instances": 0,
            "instances": [],
            "require_vlm": require_vlm,
        }

        if self.num_pure_keyframes == 0:
            print("[SceneMemory] No keyframes stored yet.")
            return [], info

        self._cam_K = np.asarray(cam_intrinsic, dtype=np.float64)

        if require_vlm:
            retrieved = self._retrieve_and_verify(
                target, agent_floor_y, is_description=is_description,
                goal_image=goal_image, object_category=object_category,
                save_dir=save_dir,
            )

            if retrieved is None:
                return [], info

            indices, scores, raw_scores, vlm_results, detected = retrieved
            candidates = detected
            info["n_vlm_detected"] = len(detected)
        else:
            indices, scores, raw_scores = self.query_siglip(
                target, floor_y=agent_floor_y, query_image=goal_image, top_k=top_k,
            )

            if not indices:
                return [], info

            print(f"[SceneMemory] SigLip2 top-{len(indices)} for '{target}' (no VLM filter): "
                  f"cosine={[f'{s:.3f}' for s in raw_scores]}")
            vlm_results = [
                {"rank": r, "keyframe_idx": int(k), "siglip_score": float(sc),
                 "vlm_detected": None, "vlm_confidence": 0.0, "vlm_visibility": None,
                 "vlm_response": None}
                for r, (k, sc) in enumerate(zip(indices, scores))
            ]
            candidates = list(vlm_results)

        info["top1_siglip_score"] = float(scores[0])

        goals, view_log = self.localize_goals(
            candidates, target, cam_intrinsic, agent_xy, nav_cfg,
            is_description=is_description, segmentation_model=segmentation_model,
            object_category=object_category, save_dir=save_dir,
        )
        axy = np.asarray(agent_xy, dtype=float)[:2]
        info["views"] = view_log
        info["n_instances"] = len(goals)
        info["used"] = bool(goals)
        info["vlm_candidates"] = [dict(c) for c in vlm_results]
        info["instances"] = [
            dict(g.summary(), start_dist=round(g.closest_point(axy)[1], 3)) for g in goals
        ]

        if save_dir is not None:
            import json as _json
            os.makedirs(save_dir, exist_ok=True)
            winner = {"keyframe_idx": goals[0].keyframe_idx} if goals else None

            try:
                self._save_candidates_visualization(
                    vlm_results, indices, scores, winner, target, save_dir)
            except Exception as e:
                print(f"[SceneMemory] candidates viz failed: {e}")

            record = {
                "target": target,
                "agent_floor_y": float(agent_floor_y),
                "agent_xy": [float(v) for v in axy],
                "num_keyframes_in_memory": self.num_keyframes,
                "require_vlm": require_vlm,
                "top_k_siglip": [
                    {"rank": r, "keyframe_idx": int(k), "siglip_score": float(sc)}
                    for r, (k, sc) in enumerate(zip(indices, scores))
                ],
                "vlm_candidates": info["vlm_candidates"],
                "views": view_log,
                "instances": info["instances"],
                "goal_nav_cfg": nav_cfg.to_dict(),
                "used": bool(goals),
            }

            with open(os.path.join(save_dir, f"memory_query_{target.replace(' ', '_')}.json"), "w") as f:
                _json.dump(record, f, indent=2, default=self._json_default)

        _kf_vlm = self.keyframe_vlm.value if self.keyframe_vlm is not None else "local"
        self.log_event(
            "query_goal_candidates", target=target, vlm=_kf_vlm, hit=bool(goals),
            require_vlm=require_vlm, n_instances=len(goals),
            winner_kf=int(goals[0].keyframe_idx) if goals else None,
            instances=info["instances"],
            candidates=[
                {k: r.get(k) for k in ("rank", "keyframe_idx", "siglip_score",
                                       "vlm_detected", "vlm_confidence", "vlm_visibility",
                                       "sam3_mask")}
                for r in vlm_results
            ],
        )

        if not goals:
            print(f"[SceneMemory] No localisable instance for '{target}'")

        return goals, info

    def query_frontier_entries(
        self,
        target: str,
        top_k: int | None = None,
        vlm_prob_threshold: float = 0.0,
        save_dir: str | None = None,
        is_description: bool = False,
        visited_positions=None,
        visited_radius: float = 0.5,
        goal_image: np.ndarray | None = None,
    ) -> list[dict]:
        """Score frontier SM entries for a query, VLM-verify top-k"""
        import json as _json
        top_k = top_k if top_k is not None else self.top_k

        ft_valid = [
            i for i, t in enumerate(self.types)
            if t == "frontier" and i not in self._pruned_indices
        ]

        # Skip frontiers the robot has since stood at
        n_explored = 0

        if visited_positions is not None and len(visited_positions) and ft_valid:
            vp = np.asarray(visited_positions, dtype=float)[:, :2]
            keep = []

            for i in ft_valid:
                fp = self.frontier_positions[i]

                if fp is not None and np.min(np.sum((vp - np.asarray(fp, dtype=float)[:2]) ** 2, axis=1)) < visited_radius ** 2:
                    n_explored += 1
                    continue

                keep.append(i)

            ft_valid = keep

        if not ft_valid:
            print(f"[SceneMemory] Frontier query '{target}': no unexplored frontier entries "
                  f"({n_explored} explored).")
            return []

        # SigLIP similarity against the stored description / keyword text
        if goal_image is not None:
            query_mode = "image"
            qfeat = self.feature_extractor.extract_image_features([goal_image])  # (1, D)
        else:
            query_mode = "text"
            qfeat = self.feature_extractor.extract_text_features(target)

        ft_scores = self.frontier_query_scores(qfeat, set(ft_valid))
        per_idx = [(i, ft_scores[i], self.descriptions[i].removeprefix("unexplored ").strip())
                   for i in ft_valid]
        per_idx.sort(key=lambda x: -x[1])

        gains = np.array([self.gains[i] for i, _, _ in per_idx], dtype=np.float32)
        sims  = np.array([s             for _, s, _ in per_idx], dtype=np.float32)

        if np.max(gains) < 1e-3:
            norm_gains = np.ones(len(ft_valid), dtype=np.float32)
        else:
            positive = gains[gains > 1e-3]
            median_g = float(np.median(positive))
            norm_gains = gains / (gains + median_g + 1e-6)

        TEXT_LOW  = float(sims.min()) * 0.95

        if query_mode == "text":
            TEXT_LOW = max(TEXT_LOW, 0.45)

        TEXT_HIGH = max(float(sims.max()), TEXT_LOW + 0.01)
        norm_sims = np.clip((sims - TEXT_LOW) / (TEXT_HIGH - TEXT_LOW), 0.0, 1.0) ** 2
        combined = norm_sims
        order    = np.argsort(-combined)

        print(f"[SceneMemory] Frontier query '{target}' ({query_mode}→text): "
              f"{len(ft_valid)} candidates ({n_explored} explored, skipped)")

        for rank, j in enumerate(order, 1):
            sm_idx, sim, text = per_idx[j]
            print(f"  {rank:2d}. sm_{sm_idx} combined={combined[j]:.3f} "
                  f"sim={sim:.3f} gain={gains[j]:.2f} norm_gain={norm_gains[j]:.3f}"
                  f" | {text[:55]}")

        # VLM-verify the top-k
        top_js = [int(j) for j in order[:top_k]]
        outcomes = score_frontiers_vlm(
            [self.images[per_idx[j][0]] for j in top_js], target, self.frontier_vlm,
            is_description=is_description,
            goal_image=goal_image,
            workers=self.vlm_workers,
        )
        vlm_scores: dict[int, tuple[float, str]] = {}

        for j, out in zip(top_js, outcomes):
            sm_idx = per_idx[j][0]

            if isinstance(out, Exception):
                prob, reason = 0.0, f"error: {out}"
                print(f"  VLM sm_{sm_idx}: error {out}")
            else:
                prob, reason = out
                print(f"  VLM sm_{sm_idx}: prob={prob:.2f} | {reason[:60]}")

            vlm_scores[sm_idx] = (prob, reason)

        # Re-rank by vlm_prob × norm_gain, filter by threshold
        top_rescored = sorted(
            [(per_idx[j][0], j) for j in top_js],
            key=lambda x: -(vlm_scores.get(x[0], (0.0, ""))[0] * norm_gains[x[1]])
        )

        results = []

        for sm_idx, j in top_rescored:
            prob, reason = vlm_scores.get(sm_idx, (0.0, ""))

            if prob < vlm_prob_threshold:
                continue

            ft_pose6d = self.frontier_poses[sm_idx]
            ft_pos3d  = self.frontier_positions[sm_idx]
            cam_pose  = self.poses[sm_idx]

            # Derive view_direction
            if ft_pose6d is not None:
                view_direction = np.asarray(ft_pose6d, dtype=float)[:3, 2].copy()
            elif ft_pos3d is not None:
                diff = np.asarray(ft_pos3d, dtype=float) - cam_pose[:3, 3]
                n = np.linalg.norm(diff)
                view_direction = diff / n if n > 1e-8 else np.array([1.0, 0.0, 0.0])
            else:
                view_direction = cam_pose[:3, 2].copy()

            results.append({
                "sm_idx":           sm_idx,
                "frontier_pos3d":   ft_pos3d,
                "frontier_pose6d":  ft_pose6d,
                "view_direction":   view_direction,
                "image":            self.images[sm_idx],
                "vlm_prob":         prob,
                "vlm_reason":       reason,
                "description":      self.descriptions[sm_idx],
                "keywords":         list(self.frontier_keywords[sm_idx]),
                "sim":              float(per_idx[j][1]),
                "best_match_text":  per_idx[j][2],
                "gain":             float(self.gains[sm_idx]),
                "norm_gain":        float(norm_gains[j]),
                "combined":         float(prob * norm_gains[j]),
            })

        print(f"[SceneMemory] Frontier query: {len(results)}/{len(top_js)} passed "
              f"threshold={vlm_prob_threshold}")

        self.log_event(
            "query_frontier_entries",
            target=target,
            query_mode=query_mode,
            vlm=self.frontier_vlm.value if self.frontier_vlm is not None else "local",
            n_candidates=len(ft_valid),
            n_passed=len(results),
            candidates=[
                {
                    "sm_idx": per_idx[j][0],
                    "sim": float(per_idx[j][1]),
                    "gain": float(gains[j]),
                    "norm_gain": float(norm_gains[j]),
                    "combined_text": float(combined[j]),
                    "vlm_prob": vlm_scores.get(per_idx[j][0], (None, ""))[0],
                    "vlm_reason": vlm_scores.get(per_idx[j][0], (None, ""))[1][:80],
                    "pos3d": self.frontier_positions[per_idx[j][0]],
                    "description": self.descriptions[per_idx[j][0]][:80],
                }
                for j in top_js
            ],
        )

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)

            # JSON summary
            with open(os.path.join(save_dir,
                      f"frontier_query_{target.replace(' ', '_')}.json"), "w") as f:
                _json.dump({
                    "target":      target,
                    "query_mode":  query_mode,
                    "num_passed":  len(results),
                    "candidates": [
                        {k: v for k, v in r.items() if k not in ("image", "frontier_pos3d",
                                                                   "frontier_pose6d",
                                                                   "view_direction")}
                        for r in results
                    ],
                }, f, indent=2)

            # Reranking grid
            pre_vlm = [
                (per_idx[j][0], j, float(combined[j]),
                 float(sims[j]), float(gains[j]), per_idx[j][2])
                for j in order[:top_k]
            ]

            post_vlm = [
                (sm_idx, j,
                 vlm_scores.get(sm_idx, (0.0, ""))[0] * norm_gains[j],
                 vlm_scores.get(sm_idx, (0.0, ""))[0],
                 float(gains[j]), per_idx[j][2])
                for sm_idx, j in top_rescored
                if sm_idx in vlm_scores
            ]

            try:
                if self.save_images:
                    self._save_frontier_query_viz(
                        target=target,
                        pre_vlm_top5=pre_vlm,
                        vlm_scores=vlm_scores,
                        post_vlm_top5=post_vlm,
                        save_dir=save_dir,
                    )
            except Exception as _ve:
                print(f"[SceneMemory] Frontier query viz failed (non-fatal): {_ve}")

        return results

    def _save_goal_visualizations(self, goals: list[MemoryGoal], target: str, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        tn = target.replace(" ", "_")

        for g in goals:
            tag = f"{tn}_inst{g.instance_id}_kf{g.keyframe_idx}"

            try:
                if g.seg_vis is not None:
                    cv2.imwrite(os.path.join(save_dir, f"memory_sam3_{tag}.png"),
                                cv2.cvtColor(np.array(g.seg_vis), cv2.COLOR_RGBA2BGR))

                if g.mask_raw is not None and g.image is not None \
                        and g.mask_raw.shape == g.image.shape[:2]:
                    overlay = g.image.copy()
                    overlay[g.mask_raw > 0] = [0, 255, 0]
                    blended = cv2.addWeighted(g.image, 0.5, overlay, 0.5, 0)
                    cv2.imwrite(os.path.join(save_dir, f"memory_mask_{tag}.png"),
                                cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
            except Exception as e:
                print(f"[SceneMemory] goal viz failed for inst{g.instance_id}: {e}")

    def _save_candidates_visualization(
        self,
        vlm_results: list[dict],
        indices: list[int],
        scores: list[float],
        winner: dict | None,
        target: str,
        save_dir: str,
    ):
        """Save a clean grid of all top-k candidates and a separate VLM text file."""
        os.makedirs(save_dir, exist_ok=True)
        target_name = target.replace(" ", "_")
        winner_kf = winner["keyframe_idx"] if winner is not None else -1
        h, w = 240, 320
        cells = []

        for cand in vlm_results:
            rank = cand["rank"]
            kf_idx = cand["keyframe_idx"]
            sig = cand["siglip_score"]
            vlm_det = cand["vlm_detected"]
            vlm_conf = cand["vlm_confidence"]
            vlm_vis = cand.get("vlm_visibility")
            vis_txt = f" vis={vlm_vis:.1f}" if vlm_vis is not None else ""
            sam3 = cand.get("sam3_mask")

            img = cv2.resize(self.images[kf_idx], (w, h))
            cell = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            if kf_idx != winner_kf:
                cell = (cell * 0.6).astype(np.uint8)

            cv2.putText(cell, f"#{rank} kf={kf_idx} sig={sig:.3f}",
                        (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)

            if vlm_det:
                vlm_color = (0, 230, 0)
                vlm_label = f"VLM: yes  conf={vlm_conf:.2f}{vis_txt}"
            else:
                vlm_color = (0, 0, 220)
                vlm_label = f"VLM: no   conf={vlm_conf:.2f}{vis_txt}"

            cv2.putText(cell, vlm_label,
                        (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, vlm_color, 1)

            if kf_idx == winner_kf:
                cv2.putText(cell, "WINNER",
                            (4, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            elif sam3 is True:
                cv2.putText(cell, "SAM3: mask",
                            (4, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 0), 1)
            elif sam3 is False:
                cv2.putText(cell, "SAM3: no mask",
                            (4, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 80, 200), 1)
            else:
                cv2.putText(cell, "SAM3: --",
                            (4, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1)

            cells.append(cell)

        cols = min(5, len(cells))
        rows = (len(cells) + cols - 1) // cols

        while len(cells) < rows * cols:
            cells.append(np.zeros((h, w, 3), dtype=np.uint8))

        grid = np.vstack([
            np.hstack(cells[r * cols:(r + 1) * cols])
            for r in range(rows)
        ])

        if self.save_images:
            grid_path = os.path.join(save_dir, f"memory_candidates_{target_name}.png")
            cv2.imwrite(grid_path, grid)
            print(f"[SceneMemory] Saved candidates grid to {grid_path}")

        txt_path = os.path.join(save_dir, f"memory_vlm_{target_name}.txt")

        with open(txt_path, "w") as _tf:
            _tf.write(f"target: {target}\n")
            _tf.write(f"winner_keyframe: {winner_kf}\n\n")

            for cand in vlm_results:
                _tf.write(f"--- rank={cand['rank']} kf={cand['keyframe_idx']} "
                          f"sig={cand['siglip_score']:.4f} ---\n")
                _tf.write(f"vlm_detected: {cand['vlm_detected']}\n")
                _tf.write(f"vlm_confidence: {cand['vlm_confidence']:.4f}\n")

                if cand.get("vlm_visibility") is not None:
                    _tf.write(f"vlm_visibility: {cand['vlm_visibility']:.2f}\n")

                _tf.write(f"vlm_response: {cand.get('vlm_response', '')}\n")
                sam3_val = cand.get("sam3_mask")

                if sam3_val is not None:
                    _tf.write(f"sam3_mask: {sam3_val}\n")

                _tf.write("\n")

    def _save_frontier_query_viz(
        self,
        target: str,
        pre_vlm_top5: list,
        vlm_scores: dict,
        post_vlm_top5: list,
        save_dir: str,
    ) -> None:
        """Save the frontier reranking grid: pre-VLM ranking on the top row,
        post-VLM ranking below."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        safe_q = "".join(c if c.isalnum() or c in "-_" else "_" for c in target)
        BLUE = "#5B9BD5"
        GOLD = "#E8A020"

        n = max(len(pre_vlm_top5), len(post_vlm_top5))

        if n == 0:
            return

        IMG_H, IMG_W = 3.0, 3.8
        LABEL_H = 1.4
        fig_w = IMG_W * n + 0.5
        fig_h = (IMG_H + LABEL_H) * 2 + 1.2

        fig, axes = plt.subplots(
            4, n,
            figsize=(fig_w, fig_h),
            gridspec_kw={"height_ratios": [IMG_H, LABEL_H, IMG_H, LABEL_H],
                         "hspace": 0.06, "wspace": 0.04},
        )
        fig.suptitle(f'Frontier Reranking  |  query: "{target}"',
                     fontsize=14, fontweight="bold")

        if n == 1:
            axes = axes[:, np.newaxis]

        axes[0, 0].set_ylabel("Before VLM\n(sim²×norm_gain)", fontsize=9,
                               color=BLUE, fontweight="bold", labelpad=5)
        axes[2, 0].set_ylabel("After VLM\n(vlm×norm_gain)", fontsize=9,
                               color=GOLD, fontweight="bold", labelpad=5)

        def _fill_row(row_img, row_lbl, entries, color, is_post):
            for col, (sm_idx, _j, score, extra, gain, desc) in enumerate(entries):
                ax_img = axes[row_img, col]
                ax_lbl = axes[row_lbl, col]
                ax_img.imshow(self.images[sm_idx])
                ax_img.set_title(f"#{col+1}  sm_{sm_idx}", fontsize=9,
                                 color=color, fontweight="bold", pad=3)

                for spine in ax_img.spines.values():
                    spine.set_edgecolor(color)
                    spine.set_linewidth(2.5)

                ax_img.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
                ax_lbl.axis("off")
                short_desc = desc if len(desc) <= 42 else desc[:39] + "…"
                ax_lbl.text(0.5, 0.98, short_desc, ha="center", va="top",
                            fontsize=7, fontstyle="italic", color="#444",
                            transform=ax_lbl.transAxes)

                if is_post:
                    score_str = f"final={score:.3f}  vlm={extra:.2f}  gain={gain:.2f}"
                    _, reason = vlm_scores.get(sm_idx, (0.0, ""))
                    ax_lbl.text(0.5, 0.56, score_str, ha="center", va="top",
                                fontsize=7.5, family="monospace", color="#111",
                                transform=ax_lbl.transAxes)

                    if reason:
                        short_r = reason if len(reason) <= 60 else reason[:57] + "…"
                        ax_lbl.text(0.5, 0.30, short_r, ha="center", va="top",
                                    fontsize=6, color="#555", fontstyle="italic",
                                    transform=ax_lbl.transAxes)
                else:
                    score_str = f"combined={score:.3f}  sim={extra:.3f}  gain={gain:.2f}"
                    ax_lbl.text(0.5, 0.56, score_str, ha="center", va="top",
                                fontsize=7.5, family="monospace", color="#111",
                                transform=ax_lbl.transAxes)

            for col in range(len(entries), n):
                axes[row_img, col].axis("off")
                axes[row_lbl, col].axis("off")

        _fill_row(0, 1, pre_vlm_top5, BLUE, is_post=False)
        _fill_row(2, 3, post_vlm_top5, GOLD, is_post=True)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        out_path = os.path.join(save_dir, f"frontier_reranking_{safe_q}.png")
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"[SceneMemory] Frontier reranking viz → {out_path}")
