import threading
from pathlib import Path

import numpy as np
import trimesh
import viser
from PIL import Image as PILImage

from utils.config_utils import DATA_PATH

HM3D_VAL = Path(DATA_PATH) / "scene_datasets/hm3d/val"


def scene_glb(scene_id: str) -> Path:
    matches = sorted(HM3D_VAL.glob(f"*-{scene_id}/{scene_id}.glb"))
    if not matches:
        raise FileNotFoundError(f"No GLB found for scene '{scene_id}' in {HM3D_VAL}")
    return matches[0]


def _rgb_to_uint8(values: np.ndarray) -> np.ndarray:
    rgb = np.asarray(values)
    if rgb.ndim == 1:
        rgb = rgb[None, :]
    rgb = rgb[:, :3].astype(np.float32)
    if rgb.size and rgb.max() <= 1.0:
        rgb *= 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _material_color(mesh: trimesh.Trimesh):
    material = getattr(mesh.visual, "material", None)
    if material is None:
        return None

    for attr in ("main_color", "baseColorFactor"):
        color = getattr(material, attr, None)
        if color is not None:
            return _rgb_to_uint8(color)[0]
    return None


def _mesh_arrays_with_colors(mesh: trimesh.Trimesh):
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    default_color = _material_color(mesh)

    try:
        vertex_colors = np.asarray(mesh.visual.to_color().vertex_colors)
        if len(vertex_colors) == len(verts):
            colors = _rgb_to_uint8(vertex_colors)
            if colors.max() > 0 or default_color is None:
                return verts, faces, colors
    except Exception:
        pass

    face_colors = getattr(mesh.visual, "face_colors", None)
    if face_colors is not None and len(face_colors) == len(faces):
        face_colors = _rgb_to_uint8(face_colors)
        if face_colors.max() > 0:
            expanded_verts = verts[faces].reshape(-1, 3)
            expanded_faces = np.arange(len(faces) * 3, dtype=np.uint32).reshape(-1, 3)
            expanded_colors = np.repeat(face_colors, 3, axis=0)
            return expanded_verts, expanded_faces, expanded_colors

    if default_color is None:
        default_color = np.array([180, 180, 180], dtype=np.uint8)
    colors = np.repeat(default_color[None, :], len(verts), axis=0)
    return verts, faces, colors


def _iter_scene_meshes(scene: trimesh.Scene):
    nodes = list(getattr(scene.graph, "nodes_geometry", []))
    if nodes:
        for node_name in nodes:
            transform, geometry_name = scene.graph.get(frame_to=node_name)
            geometry = scene.geometry.get(geometry_name)
            if geometry is None or not hasattr(geometry, "faces"):
                continue
            mesh = geometry.copy()
            mesh.apply_transform(transform)
            yield mesh
        return

    for geometry in scene.geometry.values():
        if hasattr(geometry, "faces"):
            yield geometry


def load_mesh(path: str):
    print(f"Loading mesh from {path} …")
    scene = trimesh.load(path, force="scene")
    meshes = list(_iter_scene_meshes(scene))
    if not meshes:
        raise RuntimeError("No meshes found in GLB")

    verts_parts = []
    faces_parts = []
    colors_parts = []
    vertex_offset = 0
    for mesh in meshes:
        verts, faces, colors = _mesh_arrays_with_colors(mesh)
        verts_parts.append(verts)
        faces_parts.append(faces + vertex_offset)
        colors_parts.append(colors)
        vertex_offset += len(verts)

    verts = np.concatenate(verts_parts, axis=0)
    faces = np.concatenate(faces_parts, axis=0)
    colors = np.concatenate(colors_parts, axis=0)

    print(f"  {len(verts):,} vertices  {len(faces):,} faces  {len(meshes):,} sub-meshes")
    print(f"  loaded {len(np.unique(colors.reshape(-1, 3), axis=0)):,} unique RGB colors")
    return verts, faces, colors


def thumbnail(img: np.ndarray, w: int = 160, h: int = 120) -> np.ndarray:
    return np.asarray(PILImage.fromarray(img).resize((w, h), PILImage.LANCZOS))


def rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a wxyz quaternion."""
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(R.astype(np.float64)).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)


def direction_to_wxyz(direction: np.ndarray) -> np.ndarray:
    """Look-at quaternion: camera forward=direction, up=world-Y."""
    from scipy.spatial.transform import Rotation
    forward = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(forward)
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    forward /= norm
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, forward)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-8:
        # forward is parallel to world-up — fall back to world-X as up
        right = np.cross(np.array([1.0, 0.0, 0.0]), forward)
        right_norm = np.linalg.norm(right)
    right /= right_norm
    up = np.cross(forward, right)
    R = np.stack([right, up, forward], axis=1)  # columns: right, up, forward
    xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)


def frontier_wxyz(frontier) -> np.ndarray:
    pose = getattr(frontier, "pose6d", None)
    if pose is not None:
        pose = np.asarray(pose, dtype=np.float32)
        if pose.shape == (4, 4):
            return rotmat_to_wxyz(pose[:3, :3])
    vd = getattr(frontier, "view_direction", None)
    if vd is not None:
        return direction_to_wxyz(np.asarray(vd, dtype=np.float32))
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


FOG_RADIUS = 2.2  # metres revealed around the agent
MESH_CHUNK_SIZE = 2.5  # metres; the mesh is split so only chunks near the agent are redrawn


def _remove_quietly(handle) -> None:
    try:
        handle.remove()
    except Exception:
        pass


def add_scene_mesh(server: viser.ViserServer, args, scene: str, start_position: np.ndarray):
    verts_raw, faces, colors = load_mesh(str(scene_glb(scene)))
    verts = np.asarray(verts_raw, dtype=np.float32)
    face_centers = verts[faces].mean(axis=1)
    chunk_size = MESH_CHUNK_SIZE
    chunk_keys = np.floor(face_centers[:, :2] / chunk_size).astype(np.int32)
    chunks = []

    for chunk_idx, key in enumerate(sorted({tuple(k) for k in chunk_keys})):
        face_indices = np.where(np.all(chunk_keys == key, axis=1))[0]
        chunk_faces_global = faces[face_indices]
        used_vertices = np.unique(chunk_faces_global.reshape(-1))
        remap = np.full(len(verts), -1, dtype=np.int64)
        remap[used_vertices] = np.arange(len(used_vertices))
        chunk_faces = remap[chunk_faces_global].astype(np.uint32)
        chunk_verts = verts[used_vertices]
        chunk_colors = colors[used_vertices].copy()
        chunk_min = chunk_verts[:, :2].min(axis=0)
        chunk_max = chunk_verts[:, :2].max(axis=0)
        chunks.append(
            {
                "idx": chunk_idx,
                "key": key,
                "verts": chunk_verts,
                "faces": chunk_faces,
                "colors": chunk_colors,
                "fog_colors": (chunk_colors * 0.25).clip(0, 80).astype(np.uint8),
                "explored": np.zeros(len(chunk_verts), dtype=bool),
                "handle": None,
                "rev": 0,
                "min": chunk_min,
                "max": chunk_max,
            }
        )

    print(f"  split mesh into {len(chunks):,} chunks (chunk_size={chunk_size:.2f}m)")

    def redraw_chunk(chunk):
        shown_colors = chunk["colors"] if args.no_fog else np.where(
            chunk["explored"][:, None], chunk["colors"], chunk["fog_colors"]
        )
        mesh = trimesh.Trimesh(
            vertices=chunk["verts"],
            faces=chunk["faces"],
            process=False,
        )
        mesh.visual.vertex_colors = shown_colors
        # The client shows nothing while it parses a replaced mesh, which flickers. So the recoloured
        # chunk goes in under a new name and the old one is removed once the new one is up.
        old = chunk["handle"]
        chunk["rev"] += 1
        chunk["handle"] = server.scene.add_mesh_trimesh(
            f"/scene/hm3d/chunk_{chunk['idx']:04d}/{chunk['rev']}",
            mesh,
        )
        if old is not None:
            threading.Timer(0.5, _remove_quietly, args=(old,)).start()

    def reveal(points: list[np.ndarray], force: bool = False):
        if args.no_fog:
            return
        if not points:
            return
        r2 = FOG_RADIUS ** 2
        radius = FOG_RADIUS
        changed_chunks = set()
        for point in points:
            point = np.asarray(point, dtype=np.float32)
            point_xy = point[:2]
            for i, chunk in enumerate(chunks):
                if np.any(point_xy < chunk["min"] - radius) or np.any(point_xy > chunk["max"] + radius):
                    continue
                before = int(chunk["explored"].sum())
                d2 = np.sum((chunk["verts"][:, :2] - point_xy) ** 2, axis=1)
                chunk["explored"][:] = chunk["explored"] | (d2 <= r2)
                if force or int(chunk["explored"].sum()) != before:
                    changed_chunks.add(i)
        for i in changed_chunks:
            redraw_chunk(chunks[i])

    start_point = np.asarray(start_position, dtype=np.float32)
    if args.no_fog:
        for chunk in chunks:
            chunk["explored"][:] = True
    else:
        reveal([start_point], force=False)
    for chunk in chunks:
        redraw_chunk(chunk)

    def reset_fog(point: np.ndarray):
        """Fog everything again except around `point`."""
        if args.no_fog:
            return
        for chunk in chunks:
            chunk["explored"][:] = False
        reveal([point])
        for chunk in chunks:
            redraw_chunk(chunk)

    def remove():
        """Take the mesh out of the viewer (before another scene is loaded)."""
        for chunk in chunks:
            if chunk["handle"] is not None:
                chunk["handle"].remove()
                chunk["handle"] = None

    reveal.reset = reset_fog
    reveal.remove = remove
    return reveal
