"""TDD tests for industrial mesh leveling, lay-flat, Euler rotate, manifold repair, view color projection & HF pool."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engines.image_utils import DecodedFrame
from backend.engines.mesh_ops import MeshData, analyze_mesh


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _make_box_mesh(sx: float = 80.0, sy: float = 40.0, sz: float = 160.0) -> MeshData:
    """Create a watertight subdivided rectangular box (simulating a Fluke multimeter)."""
    import trimesh

    b = trimesh.creation.box(extents=(sx, sy, sz))
    # Subdivide a couple of times so color projection & normal clustering work on rich triangles
    b = b.subdivide().subdivide()
    verts = np.asarray(b.vertices, dtype=np.float32)
    faces = np.asarray(b.faces, dtype=np.int32)
    colors = np.full((len(verts), 3), 102, dtype=np.uint8)
    return MeshData(vertices=verts, faces=faces, colors=colors)


def _rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return (Rz @ Ry @ Rx).astype(np.float64)


def test_auto_level_straightens_tilted_multimeter() -> None:
    from backend.engines.mesh_ops import auto_level_mesh

    box = _make_box_mesh(80.0, 40.0, 160.0)
    R_tilt = _rot_xyz(22.0, -16.0, 11.0)
    tilted = box.copy()
    tilted.vertices = (tilted.vertices.astype(np.float64) @ R_tilt.T).astype(np.float32)

    leveled, info = auto_level_mesh(tilted)
    _assert(info.get("applied") is True, f"Expected auto_level to apply, got {info}")
    _assert(info.get("correction_deg", 0.0) > 15.0, f"Expected >15 deg correction, got {info}")

    # Check resulting bounding box closely matches original axis-aligned extents (80 x 40 x 160 mm)!
    ext = sorted((leveled.vertices.max(axis=0) - leveled.vertices.min(axis=0)).tolist())
    _assert(abs(ext[0] - 40.0) < 2.0 and abs(ext[1] - 80.0) < 2.0 and abs(ext[2] - 160.0) < 2.0, f"Tilted after auto_level! ext={ext}")
    _assert(abs(float(leveled.vertices[:, 2].min())) < 1e-3, "Mesh not seated on Z=0")
    print(f"[PASS] auto_level_mesh fixed 22°/-16°/11° tilt -> extents={[round(x, 1) for x in ext]}, corr={info['correction_deg']:.1f}°")


def test_lay_flat_and_rotate_euler() -> None:
    from backend.engines.mesh_ops import lay_flat_on_normal, rotate_mesh_euler

    box = _make_box_mesh(80.0, 40.0, 160.0)
    # Lay the +X side (80mm axis) flat on Z=0 -> height along Z should become 80mm!
    laid = lay_flat_on_normal(box, [1.0, 0.0, 0.0])
    z_span = float(laid.vertices[:, 2].max() - laid.vertices[:, 2].min())
    _assert(abs(z_span - 80.0) < 0.5, f"Expected Z span 80mm after lay_flat on +X, got {z_span:.2f}")
    _assert(abs(float(laid.vertices[:, 2].min())) < 1e-3, "Not seated on Z=0 after lay_flat")

    # Rotate original 90 deg around X -> 40mm Y becomes Z=40mm
    rot = rotate_mesh_euler(box, rx_deg=90.0, ry_deg=0.0, rz_deg=0.0)
    z_rot = float(rot.vertices[:, 2].max() - rot.vertices[:, 2].min())
    _assert(abs(z_rot - 40.0) < 0.5, f"Expected Z span 40mm after 90° X rotate, got {z_rot:.2f}")
    print("[PASS] lay_flat_on_normal & rotate_mesh_euler exact")


def test_repair_non_manifold_and_watertight() -> None:
    from backend.engines.mesh_ops import repair_non_manifold_and_watertight

    box = _make_box_mesh(60.0, 40.0, 100.0)
    # Inject a non-manifold fin triangle sharing an existing edge AND delete 2 faces to create a hole!
    v = box.vertices.copy()
    f = box.faces.copy()
    c = box.colors.copy()
    extra_v = np.array([[0.0, 0.0, 90.0]], dtype=np.float32)
    extra_c = np.array([[102, 102, 102]], dtype=np.uint8)
    new_v_idx = len(v)
    v = np.vstack([v, extra_v])
    c = np.vstack([c, extra_c])
    # Fin triangle sharing edge (f[0, 0], f[0, 1]) -> creates non-manifold edge (count=3)!
    fin = np.array([[int(f[0, 0]), int(f[0, 1]), new_v_idx]], dtype=np.int32)
    # Delete 1 face to create a hole as well
    f_broken = np.vstack([f[:-1], fin])
    broken = MeshData(vertices=v, faces=f_broken, colors=c)
    st_before = analyze_mesh(broken)
    _assert(not st_before["watertight"] and st_before["non_manifold_edges"] >= 1, f"Test mesh should be broken: {st_before}")

    fixed = repair_non_manifold_and_watertight(broken)
    st_after = analyze_mesh(fixed)
    _assert(st_after["non_manifold_edges"] == 0, f"Non-manifold edges remain: {st_after}")
    _assert(st_after["watertight"], f"Mesh not watertight after repair: {st_after}")
    print(f"[PASS] repair_non_manifold_and_watertight: non_manifold {st_before['non_manifold_edges']}->0, watertight=True")


def test_project_colors_from_frames_restores_color() -> None:
    from backend.engines.mesh_ops import project_colors_from_frames

    box = _make_box_mesh(80.0, 40.0, 140.0)  # Starts flat gray [102,102,102]
    # 4 orthogonal solid-colored views: Front=Yellow, Back=Red, Left=Green, Right=Blue
    palette_rgb = [
        (240, 190, 20),  # Front (-Y)
        (210, 40, 40),   # Back (+Y)
        (40, 190, 60),   # Left (-X)
        (35, 110, 230),  # Right (+X)
    ]
    frames = []
    for r, g, b in palette_rgb:
        rgb = np.full((256, 256, 3), (r, g, b), dtype=np.uint8)
        bgr = rgb[:, :, ::-1].copy()
        frames.append(DecodedFrame(bgr=bgr, rgb=rgb, width=256, height=256, focal_px=256.0, sharpness=80.0))

    colored = project_colors_from_frames(box, frames)
    _assert(colored.colors is not None, "Projected colors missing")
    std_val = float(colored.colors.std())
    _assert(std_val > 25.0, f"Projected colors still flat! std={std_val:.2f}")

    # Vertices on front (-Y) face should be distinctly yellowish (R > 180, G > 140, B < 90)
    front_mask = colored.vertices[:, 1] < (colored.vertices[:, 1].min() + 1.0)
    front_rgb = colored.colors[front_mask].mean(axis=0)
    _assert(front_rgb[0] > 180 and front_rgb[1] > 140 and front_rgb[2] < 90, f"Front face not yellow: {front_rgb}")
    print(f"[PASS] project_colors_from_frames restored vivid multi-view colors (std={std_val:.1f}, front={front_rgb.round(0)})")


def test_cloud_pool_pbr_priority_and_triposg() -> None:
    from backend.engines import cloud_ai_engine as cae

    _assert("triposg" in cae.PROVIDERS, "VAST-AI/TripoSG missing from PROVIDERS")
    _assert(hasattr(cae, "get_cloud_providers_status"), "get_cloud_providers_status() missing")

    # Anonymous (no HF token): MUST prioritize low-quota battle-tested crisp models (Hi3DGen 60s / Hunyuan2mv 40s-90s)!
    order_sv_anon = cae.resolve_provider_order("auto", n_frames=1, has_token=False)
    _assert(order_sv_anon[0] == "hi3dgen" and order_sv_anon[1] == "hunyuan2mv", f"Anon 1-view order wrong: {order_sv_anon}")
    order_mv_anon = cae.resolve_provider_order("auto", n_frames=4, has_token=False)
    _assert(order_mv_anon[0] == "hunyuan2mv", f"Anon 4-view MUST try Hunyuan3D-2mv first: {order_mv_anon}")

    # With HF token: prioritize heavy PBR SOTA models (TRELLIS.2 / Hunyuan3D-2.1 / Hunyuan3D-2mv)
    order_sv_tok = cae.resolve_provider_order("auto", n_frames=1, has_token=True)
    _assert(order_sv_tok[0] in ("trellis2", "hunyuan21"), f"Token 1-view should prioritize PBR: {order_sv_tok}")
    order_mv_tok = cae.resolve_provider_order("auto", n_frames=4, has_token=True)
    _assert(order_mv_tok[0] in ("hunyuan2mv", "hunyuan21", "trellis"), f"Token 4-view order wrong: {order_mv_tok}")

    # Dual-profile 'hq_geometry' MUST strictly pick exact morning crisp geometry champions (Hunyuan3D-2mv / Hi3DGen)
    order_hq_mv = cae.resolve_provider_order("hq_geometry", n_frames=4, has_token=False)
    _assert(order_hq_mv == ["hunyuan2mv", "hi3dgen"], f"hq_geometry 4-view wrong: {order_hq_mv}")
    order_hq_sv = cae.resolve_provider_order("hq_geometry", n_frames=1, has_token=True)
    _assert(order_hq_sv == ["hi3dgen", "hunyuan2mv"], f"hq_geometry 1-view wrong: {order_hq_sv}")

    # Quota-aware failover: a 180s ZeroGPU rejection MUST NOT abort before trying lighter 40s/60s Spaces!
    _assert(
        cae._should_abort_on_quota_error("ZeroGPU quota exceeded: need 180s, 75s left", current_duration=180, remaining_durations=[40, 60]) is False,
        "180s quota rejection should fall through to lighter 40s/60s Spaces!",
    )
    _assert(
        cae._should_abort_on_quota_error("ZeroGPU quota exceeded: 0s left", current_duration=40, remaining_durations=[120, 180]) is True,
        "40s quota rejection should fast-fail when only heavier Spaces remain!",
    )
    print(f"[PASS] Quota-aware HF pool verified (anon_1v={order_sv_anon[:3]}, anon_4v={order_mv_anon[:3]}, tok_1v={order_sv_tok[:3]})")


if __name__ == "__main__":
    test_auto_level_straightens_tilted_multimeter()
    test_lay_flat_and_rotate_euler()
    test_repair_non_manifold_and_watertight()
    test_project_colors_from_frames_restores_color()
    test_cloud_pool_pbr_priority_and_triposg()
    print("\nALL INDUSTRIAL GEOMETRY, COLOR & HF POOL TESTS PASSED!")
