"""Vectorized 3D mesh geometry, metrology, smoothing, and watertight repair."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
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
