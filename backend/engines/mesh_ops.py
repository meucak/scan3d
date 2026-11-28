"""Vectorized 3D mesh geometry, metrology, smoothing, and watertight repair."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import itertools
import math
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


@dataclass
class MeshData:
    """In-memory triangle mesh in right-handed Z-up millimeters."""

    vertices: np.ndarray  # (N, 3) float32, mm
    faces: np.ndarray     # (M, 3) int32, CCW outward winding
    colors: Optional[np.ndarray] = None  # (N, 3) uint8 RGB
    camera_poses: List[Dict] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    def copy(self) -> "MeshData":
        return MeshData(
            vertices=self.vertices.astype(np.float32, copy=True),
            faces=self.faces.astype(np.int32, copy=True),
            colors=None if self.colors is None else self.colors.astype(np.uint8, copy=True),
            camera_poses=list(self.camera_poses),
            metadata=dict(self.metadata),
        )


def compute_face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute unit face normals for (M, 3) faces."""
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(cross, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    return (cross / safe).astype(np.float32)


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals."""
    n_verts = len(vertices)
    if n_verts == 0 or len(faces) == 0:
        return np.zeros((n_verts, 3), dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    weighted = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(normals, faces[:, 0], weighted)
    np.add.at(normals, faces[:, 1], weighted)
    np.add.at(normals, faces[:, 2], weighted)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    normals = normals / safe
    zero_mask = (lengths[:, 0] <= 1e-12)
    if np.any(zero_mask):
        normals[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return normals.astype(np.float32)


def remove_degenerate_and_unused(mesh: MeshData) -> MeshData:
    """Drop zero-area/duplicate-index triangles and compact unreferenced vertices."""
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    if len(f) == 0 or len(v) == 0:
        return MeshData(v, f, mesh.colors, mesh.camera_poses, mesh.metadata)

    # Reject faces with repeated vertex indices (never drop valid triangles by area, which tears holes in closed meshes)
    valid = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    f = f[valid]
    if len(f) == 0:
        return MeshData(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), None, mesh.camera_poses, mesh.metadata)

    # Compact referenced vertices
    used, inv = np.unique(f.ravel(), return_inverse=True)
    new_v = v[used]
    new_f = inv.reshape(-1, 3).astype(np.int32)
    new_c = None if mesh.colors is None else mesh.colors[used].astype(np.uint8)
    return MeshData(new_v, new_f, new_c, mesh.camera_poses, mesh.metadata)


def edge_topology_stats(vertices: np.ndarray, faces: np.ndarray) -> Tuple[int, int, float]:
    """Return (boundary_edges, non_manifold_edges, signed_volume_mm3)."""
    if len(faces) == 0 or len(vertices) == 0:
        return 0, 0, 0.0

    # Undirected edges packed into int64 keys for O(M log M) check
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
    lo = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    hi = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    keys = (lo << 32) | hi
    _, counts = np.unique(keys, return_counts=True)
    boundary = int(np.sum(counts == 1))
    non_manifold = int(np.sum(counts > 2))

    # Signed volume via divergence theorem (shifted to centroid for numerical stability)
    center = vertices.mean(axis=0, dtype=np.float64)
    v0 = vertices[faces[:, 0]].astype(np.float64) - center
    v1 = vertices[faces[:, 1]].astype(np.float64) - center
    v2 = vertices[faces[:, 2]].astype(np.float64) - center
    vol6 = np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))
    return boundary, non_manifold, float(vol6 / 6.0)


def ensure_outward_winding(mesh: MeshData) -> MeshData:
    """Flip triangles if signed volume is negative so face normals point outward."""
    if len(mesh.faces) == 0:
        return mesh
    _, _, vol = edge_topology_stats(mesh.vertices, mesh.faces)
    if vol < 0.0:
        mesh = mesh.copy()
        mesh.faces = mesh.faces[:, [0, 2, 1]]
    return mesh


def keep_largest_component(mesh: MeshData) -> MeshData:
    """Keep only the largest connected mesh component (by face count)."""
    n_verts = len(mesh.vertices)
    if n_verts == 0 or len(mesh.faces) < 4:
        return mesh

    rows = np.concatenate([mesh.faces[:, 0], mesh.faces[:, 1], mesh.faces[:, 2]])
    cols = np.concatenate([mesh.faces[:, 1], mesh.faces[:, 2], mesh.faces[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = sparse.coo_matrix((data, (rows, cols)), shape=(n_verts, n_verts))
    adj = adj + adj.T
    n_comp, labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return mesh

    face_comp = labels[mesh.faces[:, 0]]
    counts = np.bincount(face_comp, minlength=n_comp)
    best = int(np.argmax(counts))
    kept_faces = mesh.faces[face_comp == best]
    out = MeshData(mesh.vertices, kept_faces, mesh.colors, mesh.camera_poses, mesh.metadata)
    return remove_degenerate_and_unused(out)


def taubin_smooth(
    mesh: MeshData,
    iterations: int = 6,
    lam: float = 0.48,
    mu: float = -0.52,
    preserve_z_floor: bool = False,
) -> MeshData:
    """Volume-preserving Taubin (lambda/mu) Laplacian smoothing."""
    if iterations <= 0 or len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        return mesh

    n = len(mesh.vertices)
    f = mesh.faces
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    data = np.ones(len(rows), dtype=np.float32)
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    weight_mat = sparse.diags(inv_deg) @ adj

    v = mesh.vertices.astype(np.float64, copy=True)
    floor_mask = None
    floor_z = float(v[:, 2].min()) if preserve_z_floor else 0.0
    if preserve_z_floor:
        floor_mask = (v[:, 2] <= floor_z + 1e-3)

    for _ in range(iterations):
        avg = weight_mat @ v
        v = v + lam * (avg - v)
        avg = weight_mat @ v
        v = v + mu * (avg - v)
        if floor_mask is not None:
            v[floor_mask, 2] = floor_z

    out = mesh.copy()
    out.vertices = v.astype(np.float32)
    return out


def close_open_boundary_loops(mesh: MeshData) -> MeshData:
    """Trace directed open boundary edges and cap each loop with a centroid fan."""
    if len(mesh.faces) == 0:
        return mesh

    # Directed half-edges (u -> v)
    f = mesh.faces
    u = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    w = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    lo = np.minimum(u, w).astype(np.int64)
    hi = np.maximum(u, w).astype(np.int64)
    keys = (lo << 32) | hi
    uniq, idx, counts = np.unique(keys, return_index=True, return_counts=True)
    boundary_idx = idx[counts == 1]
    if len(boundary_idx) == 0:
        return mesh

    # Map boundary directed edges: each boundary half-edge u->w belongs to one face.
    # To cap consistently, reverse orientation (w -> u) around the hole!
    next_map: Dict[int, List[int]] = {}
    for bi in boundary_idx:
        a = int(u[bi])
        b = int(w[bi])
        # Hole boundary runs b -> a
        next_map.setdefault(b, []).append(a)

    visited_edges = set()
    new_verts = list(mesh.vertices)
    new_colors = None if mesh.colors is None else list(mesh.colors)
    new_faces = list(mesh.faces)

    for start_node, nbrs in list(next_map.items()):
        for nxt in nbrs:
            if (start_node, nxt) in visited_edges:
                continue
            loop = [start_node]
            cur = start_node
            target = nxt
            steps = 0
            closed = False
            while steps < 20000:
                visited_edges.add((cur, target))
                if target == start_node:
                    closed = True
                    break
                loop.append(target)
                cur = target
                cands = next_map.get(cur, [])
                chosen = None
                for c in cands:
                    if (cur, c) not in visited_edges:
                        chosen = c
                        break
                if chosen is None:
                    break
                target = chosen
                steps += 1

            if closed and len(loop) >= 3:
                pts = mesh.vertices[np.array(loop, dtype=np.int32)]
                centroid = pts.mean(axis=0).astype(np.float32)
                c_idx = len(new_verts)
                new_verts.append(centroid)
                if new_colors is not None:
                    c_col = mesh.colors[np.array(loop, dtype=np.int32)].mean(axis=0).astype(np.uint8)
                    new_colors.append(c_col)
                n_loop = len(loop)
                for i in range(n_loop):
                    a = loop[i]
                    b = loop[(i + 1) % n_loop]
                    new_faces.append(np.array([a, b, c_idx], dtype=np.int32))

    out = MeshData(
        vertices=np.asarray(new_verts, dtype=np.float32),
        faces=np.asarray(new_faces, dtype=np.int32),
        colors=None if new_colors is None else np.asarray(new_colors, dtype=np.uint8),
        camera_poses=list(mesh.camera_poses),
        metadata=dict(mesh.metadata),
    )
    return remove_degenerate_and_unused(out)


def center_and_seat_on_bed(mesh: MeshData) -> MeshData:
    """Center X/Y around 0 and place bottom at Z = 0."""
    if len(mesh.vertices) == 0:
        return mesh
    out = mesh.copy()
    vmin = out.vertices.min(axis=0)
    vmax = out.vertices.max(axis=0)
    cx = 0.5 * (vmin[0] + vmax[0])
    cy = 0.5 * (vmin[1] + vmax[1])
    out.vertices[:, 0] -= cx
    out.vertices[:, 1] -= cy
    out.vertices[:, 2] -= vmin[2]
    return out


def rescale_mesh(
    mesh: MeshData,
    target_max_mm: Optional[float] = None,
    scale_factor: Optional[float] = None,
) -> MeshData:
    """Uniformly rescale mesh in mm and re-seat on Z = 0."""
    if len(mesh.vertices) == 0:
        return mesh
    out = mesh.copy()
    if scale_factor is not None and scale_factor > 1e-6:
        s = float(scale_factor)
    elif target_max_mm is not None and target_max_mm > 1e-3:
        ext = out.vertices.max(axis=0) - out.vertices.min(axis=0)
        cur_max = float(np.max(ext))
        s = float(target_max_mm) / max(cur_max, 1e-6)
    else:
        return center_and_seat_on_bed(out)
    out.vertices *= s
    return center_and_seat_on_bed(out)


def trim_base_plane(mesh: MeshData, cut_height_mm: float) -> MeshData:
    """Clip geometry below cut_height_mm and cap the bottom cleanly at Z=0."""
    if cut_height_mm <= 0.0 or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return center_and_seat_on_bed(mesh)

    v = mesh.vertices.astype(np.float32, copy=True)
    f = mesh.faces.astype(np.int32, copy=True)
    c = None if mesh.colors is None else mesh.colors.astype(np.uint8, copy=True)
    z0 = float(v[:, 2].min()) + float(cut_height_mm)

    above = v[:, 2] >= z0
    if np.all(above) or not np.any(above):
        return center_and_seat_on_bed(mesh)

    # Exact triangle-plane clipping for straddling triangles
    new_verts = list(v)
    new_colors = None if c is None else list(c)
    new_faces: List[np.ndarray] = []
    edge_cache: Dict[Tuple[int, int], int] = {}

    def interp_vert(i_a: int, i_b: int) -> int:
        key = (i_a, i_b) if i_a < i_b else (i_b, i_a)
        if key in edge_cache:
            return edge_cache[key]
        za = float(v[i_a, 2])
        zb = float(v[i_b, 2])
        t = (z0 - za) / max(zb - za, 1e-9) if abs(zb - za) > 1e-9 else 0.5
        t = float(np.clip(t, 0.0, 1.0))
        pt = (1.0 - t) * v[i_a] + t * v[i_b]
        pt[2] = z0
        idx = len(new_verts)
        new_verts.append(pt.astype(np.float32))
        if new_colors is not None:
            col = np.clip((1.0 - t) * c[i_a].astype(np.float32) + t * c[i_b].astype(np.float32), 0, 255).astype(np.uint8)
            new_colors.append(col)
        edge_cache[key] = idx
        return idx

    for tri in f:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        a0, a1, a2 = bool(above[i0]), bool(above[i1]), bool(above[i2])
        cnt = int(a0) + int(a1) + int(a2)
        if cnt == 3:
            new_faces.append(tri)
        elif cnt == 0:
            continue
        elif cnt == 1:
            # Rotate so first vertex is the single one above
            if a1:
                i0, i1, i2 = i1, i2, i0
            elif a2:
                i0, i1, i2 = i2, i0, i1
            p01 = interp_vert(i0, i1)
            p02 = interp_vert(i0, i2)
            new_faces.append(np.array([i0, p01, p02], dtype=np.int32))
        else:
            # 2 vertices above; rotate so i2 is the one below
            if not a0:
                i0, i1, i2 = i1, i2, i0
            elif not a1:
                i0, i1, i2 = i2, i0, i1
            p02 = interp_vert(i0, i2)
            p12 = interp_vert(i1, i2)
            new_faces.append(np.array([i0, i1, p12], dtype=np.int32))
            new_faces.append(np.array([i0, p12, p02], dtype=np.int32))

    clipped = MeshData(
        vertices=np.asarray(new_verts, dtype=np.float32),
        faces=np.asarray(new_faces, dtype=np.int32),
        colors=None if new_colors is None else np.asarray(new_colors, dtype=np.uint8),
        camera_poses=list(mesh.camera_poses),
        metadata=dict(mesh.metadata),
    )
    clipped = remove_degenerate_and_unused(clipped)
    clipped = close_open_boundary_loops(clipped)
    clipped = ensure_outward_winding(clipped)
    return center_and_seat_on_bed(clipped)


def decimate_vertex_clustering(mesh: MeshData, max_faces: int = 80000) -> MeshData:
    """Fast uniform voxel vertex-clustering decimation when mesh exceeds face budget."""
    if len(mesh.faces) <= max_faces or len(mesh.vertices) < 100:
        return mesh

    v = mesh.vertices
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-4)
    # Estimate grid step from target face ratio
    ratio = math.sqrt(len(mesh.faces) / max(float(max_faces), 100.0))
    # Estimate average edge length
    sample_f = mesh.faces[: min(len(mesh.faces), 4000)]
    avg_edge = float(np.mean(np.linalg.norm(v[sample_f[:, 1]] - v[sample_f[:, 0]], axis=1)))
    cell = max(avg_edge * ratio * 1.15, float(np.max(span)) / 380.0)

    q = np.floor((v - vmin) / cell).astype(np.int64)
    # Pack 3D cell coordinates into a single int64 key
    qmax = np.maximum(q.max(axis=0) + 1, 1)
    keys = q[:, 0] + qmax[0] * (q[:, 1] + qmax[1] * q[:, 2])
    uniq, inv = np.unique(keys, return_inverse=True)
    n_out = len(uniq)

    counts = np.bincount(inv, minlength=n_out).astype(np.float64)[:, None]
    new_v = np.zeros((n_out, 3), dtype=np.float64)
    np.add.at(new_v, inv, v)
    new_v = (new_v / np.maximum(counts, 1.0)).astype(np.float32)

    new_c = None
    if mesh.colors is not None:
        acc_c = np.zeros((n_out, 3), dtype=np.float64)
        np.add.at(acc_c, inv, mesh.colors.astype(np.float64))
        new_c = np.clip(np.round(acc_c / np.maximum(counts, 1.0)), 0, 255).astype(np.uint8)

    new_f = inv[mesh.faces].astype(np.int32)
    out = MeshData(new_v, new_f, new_c, mesh.camera_poses, mesh.metadata)
    out = remove_degenerate_and_unused(out)
    out = ensure_outward_winding(out)
    return out


def analyze_mesh(mesh: MeshData) -> Dict:
    """Compute comprehensive 3D printability and metrology diagnostics."""
    v = mesh.vertices
    f = mesh.faces
    if len(v) == 0 or len(f) == 0:
        return {
            "vertices": 0,
            "faces": 0,
            "bbox_mm": [0.0, 0.0, 0.0],
            "volume_cm3": 0.0,
            "surface_area_cm2": 0.0,
            "watertight": False,
            "manifold": False,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "est_pla_grams": 0.0,
            "has_colors": False,
        }

    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    dims = (vmax - vmin).astype(np.float64)

    e1 = v[f[:, 1]].astype(np.float64) - v[f[:, 0]].astype(np.float64)
    e2 = v[f[:, 2]].astype(np.float64) - v[f[:, 0]].astype(np.float64)
    area_mm2 = 0.5 * float(np.sum(np.linalg.norm(np.cross(e1, e2), axis=1)))
    area_cm2 = area_mm2 / 100.0

    boundary, non_manifold, signed_vol_mm3 = edge_topology_stats(v, f)
    vol_cm3 = abs(signed_vol_mm3) / 1000.0

    # Realistic 3D-print filament weight estimate (PLA 1.24 g/cm3, 1.2mm shell + 18% infill)
    shell_vol_cm3 = min(vol_cm3, (area_mm2 * 1.2) / 1000.0)
    inner_vol_cm3 = max(0.0, vol_cm3 - shell_vol_cm3)
    est_pla_g = (shell_vol_cm3 + 0.18 * inner_vol_cm3) * 1.24

    return {
        "vertices": int(len(v)),
        "faces": int(len(f)),
        "bbox_mm": [round(float(dims[0]), 2), round(float(dims[1]), 2), round(float(dims[2]), 2)],
        "volume_cm3": round(float(vol_cm3), 2),
        "surface_area_cm2": round(float(area_cm2), 2),
        "watertight": bool(boundary == 0 and non_manifold == 0 and vol_cm3 > 0.0),
        "manifold": bool(non_manifold == 0),
        "boundary_edges": int(boundary),
        "non_manifold_edges": int(non_manifold),
        "est_pla_grams": round(float(est_pla_g), 1),
        "has_colors": bool(mesh.colors is not None and len(mesh.colors) == len(v)),
    }


def qem_simplify_mesh(mesh: MeshData, target_faces: int = 85000) -> MeshData:
    """
    Edge-preserving C++ Quadric Error Metric (Garland-Heckbert) simplification via fast_simplification.
    Preserves crisp geometric edges while transferring exact RGB vertex colors via KDTree!
    """
    if len(mesh.faces) <= target_faces or len(mesh.vertices) < 100:
        return mesh
    try:
        import fast_simplification
        from scipy.spatial import cKDTree

        ratio = max(0.05, min(0.95, 1.0 - float(target_faces) / float(len(mesh.faces))))
        v_out, f_out = fast_simplification.simplify(
            mesh.vertices.astype(np.float32),
            mesh.faces.astype(np.int32),
            target_reduction=ratio,
            agg=7,
        )
        v_out = np.asarray(v_out, dtype=np.float32)
        f_out = np.asarray(f_out, dtype=np.int32)

        c_out = None
        if mesh.colors is not None and len(mesh.colors) == len(mesh.vertices) and len(v_out) > 0:
            tree = cKDTree(mesh.vertices)
            _, nn = tree.query(v_out, k=1)
            c_out = mesh.colors[nn].astype(np.uint8)

        out = MeshData(v_out, f_out, c_out, mesh.camera_poses, mesh.metadata)
        out = remove_degenerate_and_unused(out)
        out = ensure_outward_winding(out)
        return out
    except Exception:
        return decimate_vertex_clustering(mesh, max_faces=target_faces)


def load_external_mesh(
    filepath: str,
    target_max_mm: float = 100.0,
    max_faces: int = 95000,
    y_up_to_z_up: bool = True,
    keep_main_component: bool = True,
    close_holes: bool = True,
) -> Tuple[MeshData, Optional[bytes]]:
    """
    Load a GLB / OBJ / PLY / STL produced by SOTA engines (Hi3DGen, Hunyuan3D, TRELLIS, OpenMVS),
    bake high-resolution UV texture maps onto vertex RGB colors, preserve original textured GLB,
    simplify with C++ QEM if huge, close open holes, seat on Z=0, and scale cleanly in mm!
    """
    import trimesh

    loaded = trimesh.load(filepath, process=False)
    orig_glb_bytes: Optional[bytes] = None
    if str(filepath).lower().endswith(".glb"):
        try:
            with open(filepath, "rb") as fh:
                orig_glb_bytes = fh.read()
        except Exception:
            orig_glb_bytes = None

    if isinstance(loaded, trimesh.Scene):
        # Dump all scene sub-meshes with exact world transforms applied
        geoms = loaded.dump(concatenate=False)
        if not geoms:
            raise ValueError("Yüklenen 3D sahnede geometri bulunamadı.")
        # Bake UV textures on each sub-mesh BEFORE concatenating!
        baked = []
        for g in geoms:
            if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
                continue
            try:
                if hasattr(g.visual, "to_color"):
                    g.visual = g.visual.to_color()
            except Exception:
                pass
            baked.append(g)
        if not baked:
            raise ValueError("Geçerli 3D mesh bulunamadı.")
        tm = trimesh.util.concatenate(baked) if len(baked) > 1 else baked[0]
        if orig_glb_bytes is None:
            try:
                orig_glb_bytes = loaded.export(file_type="glb")
            except Exception:
                orig_glb_bytes = None
    else:
        tm = loaded
        if orig_glb_bytes is None:
            try:
                orig_glb_bytes = tm.export(file_type="glb")
            except Exception:
                orig_glb_bytes = None
        try:
            if hasattr(tm.visual, "to_color"):
                tm.visual = tm.visual.to_color()
        except Exception:
            pass

    verts = np.asarray(tm.vertices, dtype=np.float32)
    faces = np.asarray(tm.faces, dtype=np.int32)
    if len(verts) < 4 or len(faces) < 4:
        raise ValueError("3D mesh çok küçük veya boş.")

    colors = None
    if hasattr(tm.visual, "vertex_colors") and tm.visual.vertex_colors is not None:
        vc = np.asarray(tm.visual.vertex_colors)
        if len(vc) == len(verts):
            if vc.dtype.kind == "f":
                vc = np.clip(np.round(vc * 255.0), 0, 255).astype(np.uint8)
            colors = vc[:, :3].astype(np.uint8)

    if y_up_to_z_up:
        # glTF Y-up -> 3D Printing Z-up: (x, y, z)_gltf -> (x, -z, y)_zup
        v_z = np.empty_like(verts)
        v_z[:, 0] = verts[:, 0]
        v_z[:, 1] = -verts[:, 2]
        v_z[:, 2] = verts[:, 1]
        verts = v_z

    mesh = MeshData(vertices=verts, faces=faces, colors=colors)
    mesh = remove_degenerate_and_unused(mesh)
    if keep_main_component:
        mesh = keep_largest_component(mesh)
    if len(mesh.faces) > max_faces:
        mesh = qem_simplify_mesh(mesh, target_faces=max_faces)
    if close_holes:
        mesh = close_open_boundary_loops(mesh)
    mesh = ensure_outward_winding(mesh)
    mesh = rescale_mesh(mesh, target_max_mm=target_max_mm)
    mesh = center_and_seat_on_bed(mesh)
    return mesh, orig_glb_bytes


def _all_24_cube_rotations() -> List[np.ndarray]:
    """Generate all 24 proper (det = +1) right-handed cardinal-axis permutation matrices."""
    rots: List[np.ndarray] = []
    eye = np.eye(3, dtype=np.float64)
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            M = np.vstack([signs[i] * eye[perm[i]] for i in range(3)])
            if np.linalg.det(M) > 0.5:
                rots.append(M)
    return rots


_CUBE_ROTS_24 = _all_24_cube_rotations()


def auto_level_mesh(
    mesh: MeshData,
    max_correction_deg: float = 55.0,
    force: bool = False,
) -> Tuple[MeshData, Dict[str, Any]]:
    """
    Straighten tilted 3D scans (e.g. handheld angled phone photos) without flipping the object onto its side!
    Finds the dominant orthogonal planar frame via area-weighted surface-normal clustering (falling back
    to area-weighted PCA for purely organic shapes), snaps to the nearest of the 24 proper cardinal-axis
    orientations (minimum geodesic rotation angle), and re-seats cleanly onto Z = 0.
    """
    v = mesh.vertices.astype(np.float64)
    f = mesh.faces
    if len(v) < 8 or len(f) < 4:
        return center_and_seat_on_bed(mesh), {"applied": False, "correction_deg": 0.0, "method": "none"}

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_areas = np.linalg.norm(cross, axis=1)
    total_area = float(np.sum(dbl_areas))
    if total_area < 1e-9:
        return center_and_seat_on_bed(mesh), {"applied": False, "correction_deg": 0.0, "method": "none"}

    valid = dbl_areas > 1e-12
    fn = cross[valid] / dbl_areas[valid, None]
    w = dbl_areas[valid] / total_area

    # Fold antipodal normals into a canonical hemisphere so parallel opposing faces (front/back, top/bottom) reinforce!
    flip = (fn[:, 2] < -1e-6) | ((np.abs(fn[:, 2]) <= 1e-6) & ((fn[:, 1] < -1e-6) | ((np.abs(fn[:, 1]) <= 1e-6) & (fn[:, 0] < 0))))
    fn_hemi = np.where(flip[:, None], -fn, fn)

    # Spherical histogram over (theta in [0, pi/2], phi in [-pi, pi]) with 18x36 bins (~10 deg resolution)
    az = np.arctan2(fn_hemi[:, 1], fn_hemi[:, 0])
    el = np.arccos(np.clip(fn_hemi[:, 2], 0.0, 1.0))
    b_el = np.clip((el / (0.5 * math.pi) * 18).astype(int), 0, 17)
    b_az = np.clip(((az + math.pi) / (2.0 * math.pi) * 36).astype(int), 0, 35)
    bin_idx = b_el * 36 + b_az
    hist = np.bincount(bin_idx, weights=w, minlength=18 * 36)

    def _cluster_axis(mask_pool: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        if not np.any(mask_pool):
            return None, 0.0
        h_sub = np.bincount(bin_idx[mask_pool], weights=w[mask_pool], minlength=18 * 36)
        best_b = int(np.argmax(h_sub))
        if h_sub[best_b] <= 1e-5:
            return None, 0.0
        seed_m = mask_pool & (bin_idx == best_b)
        seed_v = np.sum(fn_hemi[seed_m] * w[seed_m, None], axis=0)
        sn = float(np.linalg.norm(seed_v))
        if sn < 1e-9:
            return None, 0.0
        seed_v /= sn
        # Refine using all triangles within 14 deg of the seed normal (antipode-aware)
        dots = fn @ seed_v
        near = mask_pool & (np.abs(dots) >= math.cos(math.radians(14.0)))
        support = float(np.sum(w[near]))
        if support <= 1e-5:
            return seed_v, 0.0
        aligned = np.where(dots[near, None] >= 0.0, fn[near], -fn[near])
        avg = np.sum(aligned * w[near, None], axis=0)
        an = float(np.linalg.norm(avg))
        return (avg / an if an > 1e-9 else seed_v), support

    n1, sup1 = _cluster_axis(np.ones(len(fn), dtype=bool))
    n2, sup2 = (None, 0.0)
    if n1 is not None:
        orth_pool = np.abs(fn @ n1) < 0.25  # Within ~14.5 deg of perpendicular to n1
        n2, sup2 = _cluster_axis(orth_pool)

    method = "planar_normals"
    if n1 is not None and n2 is not None and (sup1 + sup2) >= 0.10:
        # Gram-Schmidt orthogonal frame from dominant planar faces (CAD / box / multimeter / bracket)
        u1 = n1 / np.linalg.norm(n1)
        u2 = n2 - float(np.dot(n2, u1)) * u1
        u2_norm = float(np.linalg.norm(u2))
        if u2_norm > 1e-6:
            u2 /= u2_norm
            u3 = np.cross(u1, u2)
            B = np.column_stack([u1, u2, u3])
        else:
            B = None
    else:
        B = None

    if B is None:
        # Organic / curved object fallback: area-weighted face-centroid PCA
        method = "pca"
        tri_centers = (v0[valid] + v1[valid] + v2[valid]) / 3.0
        mean_c = np.sum(tri_centers * w[:, None], axis=0)
        diff = tri_centers - mean_c
        cov = (diff * w[:, None]).T @ diff
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        B = eigvecs[:, order]
        if np.linalg.det(B) < 0:
            B[:, 2] *= -1.0

    # Pick the proper rotation R = P @ B.T closest to Identity (minimum rotation angle!)
    best_R = np.eye(3, dtype=np.float64)
    best_trace = -10.0
    for P in _CUBE_ROTS_24:
        R = P @ B.T
        tr = float(np.trace(R))
        if tr > best_trace:
            best_trace = tr
            best_R = R

    cos_ang = float(np.clip(0.5 * (best_trace - 1.0), -1.0, 1.0))
    angle_deg = math.degrees(math.acos(cos_ang))

    min_deg = 0.2 if force else 0.45
    if angle_deg < min_deg or (not force and angle_deg > max_correction_deg):
        return center_and_seat_on_bed(mesh), {
            "applied": False,
            "correction_deg": round(angle_deg, 2),
            "method": method,
        }

    out = mesh.copy()
    center = v.mean(axis=0)
    out.vertices = ((v - center) @ best_R.T + center).astype(np.float32)
    out = center_and_seat_on_bed(out)
    return out, {
        "applied": True,
        "correction_deg": round(angle_deg, 2),
        "method": method,
    }


def lay_flat_on_normal(mesh: MeshData, face_normal: Sequence[float]) -> MeshData:
    """Rotate mesh so the selected outward surface normal points straight down (-Z) onto the print bed."""
    if len(mesh.vertices) == 0:
        return mesh
    n = np.asarray(face_normal, dtype=np.float64).reshape(3)
    ln = float(np.linalg.norm(n))
    if ln < 1e-9:
        return center_and_seat_on_bed(mesh)
    n /= ln
    target = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    c = float(np.dot(n, target))

    if c >= 0.999999:
        return center_and_seat_on_bed(mesh)
    if c <= -0.999999:
        # 180 deg flip around X axis
        R = np.diag([1.0, -1.0, -1.0])
    else:
        axis = np.cross(n, target)
        s = float(np.linalg.norm(axis))
        k = axis / s
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
        R = np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)

    out = mesh.copy()
    v = out.vertices.astype(np.float64)
    center = v.mean(axis=0)
    out.vertices = ((v - center) @ R.T + center).astype(np.float32)
    return center_and_seat_on_bed(out)


def rotate_mesh_euler(
    mesh: MeshData,
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
) -> MeshData:
    """Apply precision extrinsic XYZ Euler rotation (degrees) around mesh center and re-seat on Z=0."""
    if len(mesh.vertices) == 0 or (abs(rx_deg) < 1e-4 and abs(ry_deg) < 1e-4 and abs(rz_deg) < 1e-4):
        return center_and_seat_on_bed(mesh)
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0.0], [math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ Ry @ Rx

    out = mesh.copy()
    v = out.vertices.astype(np.float64)
    center = v.mean(axis=0)
    out.vertices = ((v - center) @ R.T + center).astype(np.float32)
    return center_and_seat_on_bed(out)


def _voxel_remesh_watertight(mesh: MeshData, pitch_res: int = 128) -> MeshData:
    """Guaranteed-manifold, guaranteed-watertight voxel remesh fallback preserving RGB colors via KDTree."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    import trimesh

    v = mesh.vertices.astype(np.float64)
    f = mesh.faces.astype(np.int32)
    ext = v.max(axis=0) - v.min(axis=0)
    max_span = float(np.max(ext))
    if max_span < 1e-5:
        return mesh
    pitch = max_span / float(pitch_res)

    tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
    vg = tm.voxelized(pitch=pitch)
    mat = vg.matrix.astype(bool)
    # Pad by 2 empty voxels on all faces so Marching Cubes ALWAYS produces a 100% closed watertight manifold!
    padded = np.pad(mat, 2, mode="constant", constant_values=False)
    filled = ndimage.binary_fill_holes(padded)
    # Slight Gaussian field smoothing removes stair-stepping while keeping edges crisp
    sdf = ndimage.gaussian_filter(filled.astype(np.float32), sigma=0.65)
    mc_v, mc_f, _, _ = marching_cubes(sdf, level=0.5)
    # Convert padded grid coordinates back to world millimeters
    origin = vg.translation - 2.0 * pitch
    new_v = (mc_v * pitch + origin).astype(np.float32)
    new_f = mc_f.astype(np.int32)

    new_c = None
    if mesh.colors is not None and len(mesh.colors) == len(mesh.vertices) and len(new_v) > 0:
        tree = cKDTree(mesh.vertices)
        _, nn = tree.query(new_v, k=1)
        new_c = mesh.colors[nn].astype(np.uint8)

    out = MeshData(new_v, new_f, new_c, mesh.camera_poses, mesh.metadata)
    out = remove_degenerate_and_unused(out)
    out = keep_largest_component(out)
    out = ensure_outward_winding(out)
    if len(out.faces) > 85000:
        out = qem_simplify_mesh(out, target_faces=75000)
    return center_and_seat_on_bed(out)


def repair_non_manifold_and_watertight(mesh: MeshData, allow_voxel_fallback: bool = True) -> MeshData:
    """
    Industrial 3D-print topology repair:
      1. Drop duplicate/degenerate faces & keep main component
      2. Iteratively prune non-manifold fin/flap triangles (edges shared by >2 faces)
      3. Cap all open boundary loops & fix winding
      4. If heavy self-intersections/cables still leave non-manifold/open edges, voxel-remesh to 100% watertight manifold!
    """
    if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        return mesh

    cur = remove_degenerate_and_unused(mesh)
    # Deduplicate identical triangles (order-invariant vertex triple)
    f_sorted = np.sort(cur.faces, axis=1)
    _, uniq_idx = np.unique(f_sorted, axis=0, return_index=True)
    if len(uniq_idx) < len(cur.faces):
        cur = MeshData(cur.vertices, cur.faces[np.sort(uniq_idx)], cur.colors, cur.camera_poses, cur.metadata)
        cur = remove_degenerate_and_unused(cur)

    cur = keep_largest_component(cur)

    # Iteratively prune non-manifold fin/flap triangles (prefers dropping triangles that also have open edges or tiny area)
    for _ in range(8):
        f = cur.faces
        if len(f) < 4:
            break
        m = len(f)
        e01 = f[:, [0, 1]]
        e12 = f[:, [1, 2]]
        e20 = f[:, [2, 0]]
        all_e = np.vstack([e01, e12, e20])
        lo = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
        hi = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
        keys = (lo << 32) | hi
        uniq_k, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
        nm_edge_mask = counts > 2
        if not np.any(nm_edge_mask):
            break

        edge_cnts_per_he = counts[inv].reshape(3, m)
        # Count how many open edges & non-manifold edges each face touches
        face_open = np.sum(edge_cnts_per_he == 1, axis=0)
        face_nm = np.sum(edge_cnts_per_he > 2, axis=0)
        v = cur.vertices
        areas = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)

        # First priority: drop flap/fin faces that have both a non-manifold edge AND >=1 free boundary edge
        drop = (face_nm > 0) & (face_open > 0)
        if not np.any(drop):
            # Otherwise drop the smallest-area triangle on each non-manifold edge
            drop = np.zeros(m, dtype=bool)
            nm_keys = np.where(nm_edge_mask)[0]
            # Group half-edges by key for non-manifold keys only
            he_face = np.tile(np.arange(m, dtype=np.int32), 3)
            he_is_nm = nm_edge_mask[inv]
            nm_inv = inv[he_is_nm]
            nm_faces = he_face[he_is_nm]
            order = np.argsort(nm_inv)
            nm_inv = nm_inv[order]
            nm_faces = nm_faces[order]
            splits = np.flatnonzero(np.diff(nm_inv)) + 1
            groups = np.split(nm_faces, splits)
            for grp in groups:
                uniq_g = np.unique(grp)
                if len(uniq_g) > 2:
                    # Drop excess smallest-area faces on this edge
                    g_ord = uniq_g[np.argsort(areas[uniq_g])]
                    for fi in g_ord[: len(uniq_g) - 2]:
                        drop[fi] = True

        if not np.any(drop) or int(np.sum(~drop)) < 4:
            break
        cur = MeshData(cur.vertices, f[~drop], cur.colors, cur.camera_poses, cur.metadata)
        cur = remove_degenerate_and_unused(cur)
        cur = keep_largest_component(cur)

    cur = close_open_boundary_loops(cur)
    cur = ensure_outward_winding(cur)
    boundary, non_manifold, _ = edge_topology_stats(cur.vertices, cur.faces)

    if (boundary > 0 or non_manifold > 0) and allow_voxel_fallback:
        try:
            remeshed = _voxel_remesh_watertight(cur, pitch_res=120)
            b2, nm2, _ = edge_topology_stats(remeshed.vertices, remeshed.faces)
            if b2 == 0 and nm2 == 0 and len(remeshed.faces) >= 100:
                return remeshed
        except Exception:
            pass

    return center_and_seat_on_bed(cur)


def mesh_colors_are_flat(mesh: MeshData, std_thresh: float = 4.5) -> bool:
    """Return True if mesh lacks vertex colors or is uniform flat gray (e.g. shape-only Hi3DGen/fallback)."""
    if mesh.colors is None or len(mesh.colors) != len(mesh.vertices) or len(mesh.colors) == 0:
        return True
    return float(np.std(mesh.colors.astype(np.float32))) < std_thresh


def project_colors_from_frames(
    mesh: MeshData,
    frames: Sequence[Any],
    isolated_views: Optional[Sequence[Tuple[np.ndarray, Optional[np.ndarray]]]] = None,
) -> MeshData:
    """
    Zero-GPU Multi-View Orthographic Color Projection with Z-Buffer Self-Occlusion Culling!
    Transfers vivid real-world RGB colors from 1..4 phone photos (Front -Y, Back +Y, Left -X, Right +X)
    onto shape-only / untextured meshes (e.g. Hi3DGen or Hunyuan /shape_generation fallback).
    """
    from scipy.spatial import cKDTree

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0 or not frames:
        return mesh

    v = mesh.vertices.astype(np.float64)
    vn = compute_vertex_normals(mesh.vertices, mesh.faces).astype(np.float64)

    # Canonical orthogonal views matching Scan3D's 1..4 photo order: Front(-Y), Back(+Y), Left(-X), Right(+X)
    # Each tuple: (view_dir_toward_camera, cam_right_axis, cam_up_axis)
    cam_basis = [
        (np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),   # Front
        (np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),   # Back
        (np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),  # Left
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),    # Right
    ]

    views: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
    if isolated_views:
        for rgb, alpha in isolated_views[:4]:
            views.append((rgb, alpha))
    else:
        for fr in frames[:4]:
            views.append((fr.rgb, None))

    n_verts = len(v)
    acc_rgb = np.zeros((n_verts, 3), dtype=np.float64)
    acc_w = np.zeros(n_verts, dtype=np.float64)
    zgrid_res = 160

    for idx, (rgb, alpha) in enumerate(views):
        if idx >= len(cam_basis):
            break
        view_dir, cam_r, cam_u = cam_basis[idx]
        img_h, img_w = rgb.shape[:2]

        # Crop image coordinates tightly to segmented foreground bbox when alpha mask is available
        if alpha is not None and alpha.shape[:2] == (img_h, img_w):
            ys, xs = np.where(alpha > 0.35)
            if len(ys) >= 32:
                y0, y1 = int(ys.min()), int(ys.max())
                x0, x1 = int(xs.min()), int(xs.max())
            else:
                x0, y0, x1, y1 = 0, 0, img_w - 1, img_h - 1
        else:
            x0, y0, x1, y1 = 0, 0, img_w - 1, img_h - 1

        u_coord = v @ cam_r
        v_coord = v @ cam_u
        z_cam = v @ view_dir  # Higher = closer to camera

        u_min, u_max = float(u_coord.min()), float(u_coord.max())
        v_min, v_max = float(v_coord.min()), float(v_coord.max())
        u_span = max(u_max - u_min, 1e-6)
        v_span = max(v_max - v_min, 1e-6)
        z_span = max(float(z_cam.max() - z_cam.min()), 1e-6)

        un = np.clip((u_coord - u_min) / u_span, 0.0, 1.0)
        vn_img = np.clip(1.0 - (v_coord - v_min) / v_span, 0.0, 1.0)

        # Fast vectorized Z-buffer occlusion check on 160x160 orthographic grid
        gx = np.clip((un * (zgrid_res - 1)).astype(np.int32), 0, zgrid_res - 1)
        gy = np.clip((vn_img * (zgrid_res - 1)).astype(np.int32), 0, zgrid_res - 1)
        zbuf = np.full((zgrid_res, zgrid_res), -1e18, dtype=np.float64)
        np.maximum.at(zbuf, (gy, gx), z_cam)

        ndotv = vn @ view_dir
        visible = (ndotv > 0.08) & (z_cam >= zbuf[gy, gx] - 0.06 * z_span)
        if not np.any(visible):
            continue

        px = np.clip(np.round(x0 + un[visible] * max(1, x1 - x0)).astype(np.int32), 0, img_w - 1)
        py = np.clip(np.round(y0 + vn_img[visible] * max(1, y1 - y0)).astype(np.int32), 0, img_h - 1)
        sampled_rgb = rgb[py, px].astype(np.float64)
        w_vis = np.power(np.clip(ndotv[visible], 0.0, 1.0), 2.2)
        if alpha is not None and alpha.shape[:2] == (img_h, img_w):
            a_s = np.clip(alpha[py, px].astype(np.float64), 0.0, 1.0)
            w_vis = w_vis * np.where(a_s > 0.25, a_s, 0.0)

        vis_idx = np.flatnonzero(visible)
        acc_rgb[vis_idx] += sampled_rgb * w_vis[:, None]
        acc_w[vis_idx] += w_vis

    painted = acc_w > 1e-4
    if not np.any(painted):
        return mesh

    final_rgb = np.zeros((n_verts, 3), dtype=np.float64)
    final_rgb[painted] = acc_rgb[painted] / acc_w[painted, None]

    if not np.all(painted):
        # Smoothly propagate colors to unseen undersides/crevices from nearest visible vertices
        unpainted = ~painted
        tree = cKDTree(v[painted])
        k_nn = min(4, int(np.sum(painted)))
        dists, nn = tree.query(v[unpainted], k=k_nn)
        painted_cols = final_rgb[painted]
        if k_nn == 1:
            final_rgb[unpainted] = painted_cols[nn]
        else:
            inv_d = 1.0 / np.maximum(dists, 1e-4)
            w_nn = inv_d / np.sum(inv_d, axis=1, keepdims=True)
            final_rgb[unpainted] = np.sum(painted_cols[nn] * w_nn[:, :, None], axis=1)

    out = mesh.copy()
    out.colors = np.clip(np.round(final_rgb), 0, 255).astype(np.uint8)
    return out
