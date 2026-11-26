"""Comprehensive scientific ground-truth verification suite for Scan3D engines and exporters."""
from __future__ import annotations

import io
import json
import math
import struct
import time
import xml.etree.ElementTree as ET
import zipfile
import cv2
import numpy as np

from backend.engines.depth_engine import DepthEstimator, reconstruct_instant_depth
from backend.engines.exporters import (
    export_3mf,
    export_glb,
    export_obj,
    export_ply_binary,
    export_preview_bin,
    export_stl_binary,
)
from backend.engines.image_utils import DecodedFrame, decode_image_bytes, estimate_intrinsics
from backend.engines.mesh_ops import (
    MeshData,
    analyze_mesh,
    decimate_vertex_clustering,
    rescale_mesh,
    taubin_smooth,
    trim_base_plane,
)
from backend.engines.photogrammetry_engine import reconstruct_freehand_orbit
from backend.engines.turntable_engine import (
    ARUCO_DICT_ID,
    MAT_CORNERS_3D,
    MAT_MARKER_SIZE_MM,
    detect_mat_pose,
    generate_calibration_mat_svg,
    reconstruct_turntable,
)


def _render_mat_texture(px_per_mm: float = 5.0, half_mm: float = 105.0) -> tuple[np.ndarray, float, float]:
    """Render clean high-res top-down image of SCAN3D_MAT_V1 on plane Z=0."""
    size = int(round(2 * half_mm * px_per_mm))
    img = np.full((size, size, 3), 246, dtype=np.uint8)
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    m_px = int(round(MAT_MARKER_SIZE_MM * px_per_mm))

    for mid, pts3d in MAT_CORNERS_3D.items():
        marker = cv2.aruco.generateImageMarker(aruco_dict, mid, m_px)
        # World (X right, Y up) -> texture (u = (X + half_mm)*s, v = (half_mm - Y)*s)
        x0 = int(round((float(pts3d[0, 0]) + half_mm) * px_per_mm))
        y0 = int(round((half_mm - float(pts3d[0, 1])) * px_per_mm))
        img[y0 : y0 + m_px, x0 : x0 + m_px] = np.stack([marker, marker, marker], axis=2)

    return img, px_per_mm, half_mm


def _render_synthetic_turntable_view(
    mat_img: np.ndarray,
    px_per_mm: float,
    half_mm: float,
    az_deg: float,
    el_deg: float,
    cam_dist_mm: float = 310.0,
    cyl_radius_mm: float = 25.0,
    cyl_height_mm: float = 42.0,
    img_w: int = 640,
    img_h: int = 480,
) -> tuple[DecodedFrame, np.ndarray]:
    """
    Physically exact pinhole render of the SCAN3D_MAT_V1 calibration mat +
    a 50mm diameter x 42mm tall colored 3D cylinder sitting at (0, 0, Z in [0..42]).
    """
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    cam_pos = np.array([
        cam_dist_mm * math.cos(el) * math.cos(az),
        cam_dist_mm * math.cos(el) * math.sin(az),
        cam_dist_mm * math.sin(el),
    ], dtype=np.float64)
    target = np.array([0.0, 0.0, cyl_height_mm * 0.4], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    z_axis = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    t = -(R @ cam_pos)
    K = estimate_intrinsics(img_w, img_h)

    # Warp Z=0 mat plane onto camera image via exact homography
    # Texture pixel (tx, ty) -> world X = tx/s - half_mm, Y = half_mm - ty/s
    M_tex_to_world = np.array([
        [1.0 / px_per_mm, 0.0, -half_mm],
        [0.0, -1.0 / px_per_mm, half_mm],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    H_world_to_img = K @ np.column_stack([R[:, 0], R[:, 1], t])
    H_tex_to_img = H_world_to_img @ M_tex_to_world
    bgr = cv2.warpPerspective(
        mat_img,
        H_tex_to_img,
        (img_w, img_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(228, 230, 232),
    )

    # Ray-cast exact 3D cylinder (x^2 + y^2 <= R^2, 0 <= z <= H) into camera image
    uu, vv = np.meshgrid(np.arange(img_w, dtype=np.float64), np.arange(img_h, dtype=np.float64))
    ray_cam = np.stack([
        (uu - K[0, 2]) / K[0, 0],
        (vv - K[1, 2]) / K[1, 1],
        np.ones_like(uu),
    ], axis=-1)
    # Transform ray direction to world coords: d_w = R^T @ ray_cam
    d_w = np.einsum("ij,hwj->hwi", R.T, ray_cam)
    d_w /= np.linalg.norm(d_w, axis=-1, keepdims=True)
    ox, oy, oz = cam_pos

    # Side wall intersection: (ox + s*dx)^2 + (oy + s*dy)^2 = r^2
    dx, dy, dz = d_w[:, :, 0], d_w[:, :, 1], d_w[:, :, 2]
    A = dx * dx + dy * dy
    B = 2.0 * (ox * dx + oy * dy)
    C = ox * ox + oy * oy - cyl_radius_mm * cyl_radius_mm
    disc = B * B - 4.0 * A * C
    hit_s = np.full((img_h, img_w), np.inf, dtype=np.float64)
    hit_type = np.zeros((img_h, img_w), dtype=np.uint8)  # 1=side, 2=top

    valid_side = (disc >= 0.0) & (A > 1e-12)
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    s1 = (-B - sqrt_d) / np.where(A > 1e-12, 2.0 * A, 1.0)
    z1 = oz + s1 * dz
    side_ok = valid_side & (s1 > 10.0) & (z1 >= 0.0) & (z1 <= cyl_height_mm)
    hit_s = np.where(side_ok, s1, hit_s)
    hit_type = np.where(side_ok, 1, hit_type)

    # Top cap intersection: z = cyl_height_mm
    s_top = (cyl_height_mm - oz) / np.where(np.abs(dz) > 1e-12, dz, 1.0)
    xt = ox + s_top * dx
    yt = oy + s_top * dy
    top_ok = (np.abs(dz) > 1e-12) & (s_top > 10.0) & (xt * xt + yt * yt <= cyl_radius_mm * cyl_radius_mm) & (s_top < hit_s)
    hit_s = np.where(top_ok, s_top, hit_s)
    hit_type = np.where(top_ok, 2, hit_type)

    # Shade cylinder with realistic Lambertian lighting + distinctive terracotta/orange color
    safe_s = np.where(hit_type > 0, hit_s, 0.0)
    hx = ox + safe_s * dx
    hy = oy + safe_s * dy
    hz = oz + safe_s * dz
    light_dir = np.array([0.45, 0.35, 0.82])
    light_dir /= np.linalg.norm(light_dir)

    side_mask = hit_type == 1
    if np.any(side_mask):
        nx = hx[side_mask] / cyl_radius_mm
        ny = hy[side_mask] / cyl_radius_mm
        ndotl = np.clip(nx * light_dir[0] + ny * light_dir[1], 0.0, 1.0)
        shade = 0.38 + 0.62 * ndotl
        # Subtle vertical stripe texture so SIFT also has rich visual features
        ang_s = np.arctan2(hy[side_mask], hx[side_mask])
        stripe = 0.85 + 0.15 * np.sin(ang_s * 12.0 + hz[side_mask] * 0.25)
        col_b = np.clip(48.0 * shade * stripe, 0, 255).astype(np.uint8)
        col_g = np.clip(95.0 * shade * stripe, 0, 255).astype(np.uint8)
        col_r = np.clip(215.0 * shade * stripe, 0, 255).astype(np.uint8)
        bgr[side_mask] = np.stack([col_b, col_g, col_r], axis=1)

    top_mask = hit_type == 2
    if np.any(top_mask):
        bgr[top_mask] = np.array([75, 130, 232], dtype=np.uint8)

    ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    frame = decode_image_bytes(jpg.tobytes(), max_side=800, angle_deg=az_deg)
    return frame, cam_pos


def test_calibration_mat_svg():
    svg = generate_calibration_mat_svg()
    assert svg.startswith("<?xml")
    assert 'width="210.0mm" height="297.0mm"' in svg
    assert 'id="aruco-0"' in svg and 'id="aruco-11"' in svg
    print("[PASS] Calibration mat SVG generated (12 ArUco 4x4 markers, A4 1:1 mm)")


def test_turntable_ground_truth_metric():
    t0 = time.perf_counter()
    mat_img, ppm, half_mm = _render_mat_texture()
    frames = []
    gt_positions = []
    for i in range(16):
        az = i * (360.0 / 16.0)
        el = 14.0 if (i % 2 == 0) else 34.0
        fr, cam_gt = _render_synthetic_turntable_view(
            mat_img, ppm, half_mm, az_deg=az, el_deg=el, cyl_radius_mm=25.0, cyl_height_mm=42.0
        )
        frames.append(fr)
        gt_positions.append(cam_gt)

    # Verify single-frame pose accuracy against ground truth camera center
    pose_errs = []
    for fr, gt in zip(frames, gt_positions):
        vw = detect_mat_pose(fr)
        assert vw is not None, "Failed to detect ArUco mat pose on synthetic frame"
        err_mm = float(np.linalg.norm(vw.cam_pos - gt))
        pose_errs.append(err_mm)
    max_pose_err = max(pose_errs)
    assert max_pose_err < 3.0, f"Pose error too high: {max_pose_err:.2f} mm"

    mesh = reconstruct_turntable(frames, quality="balanced", smooth_iters=5)
    dt = time.perf_counter() - t0
    stats = analyze_mesh(mesh)
    w, d, h = stats["bbox_mm"]
    print(
        f"[PASS] Turntable Metric Ground Truth ({dt:.2f}s): pose_err_max={max_pose_err:.2f}mm, "
        f"true=50x50x42mm -> recon={w:.1f}x{d:.1f}x{h:.1f}mm, faces={stats['faces']}, "
        f"watertight={stats['watertight']}, vol={stats['volume_cm3']}cm3"
    )
    assert stats["watertight"], f"Turntable mesh not watertight: boundary={stats['boundary_edges']}"
    assert stats["manifold"], f"Turntable mesh non-manifold: {stats['non_manifold_edges']}"
    assert abs(w - 50.0) < 4.0 and abs(d - 50.0) < 4.0 and abs(h - 42.0) < 4.0, f"Metric bbox off: {stats['bbox_mm']}"
    assert stats["has_colors"]
    return mesh


def test_instant_depth_onnx():
    est = DepthEstimator.get_instance()
    assert est.available, "Depth Anything V2 Small ONNX model missing!"

    # Render a realistic shaded object on a desk background
    mat_img, ppm, half_mm = _render_mat_texture()
    frame, _ = _render_synthetic_turntable_view(
        mat_img, ppm, half_mm, az_deg=25.0, el_deg=26.0, cyl_radius_mm=30.0, cyl_height_mm=50.0
    )

    for solid_mode in ("flat_back", "symmetric_3d"):
        t0 = time.perf_counter()
        mesh = reconstruct_instant_depth(
            [frame],
            quality="fast",
            target_size_mm=100.0,
            depth_scale_mm=28.0,
            base_thickness_mm=4.0,
            mask_mode="auto",
            solid_mode=solid_mode,
            smooth_iters=4,
        )
        dt = time.perf_counter() - t0
        stats = analyze_mesh(mesh)
        print(
            f"[PASS] Instant Depth V2 ({solid_mode}, {dt:.2f}s, infer={mesh.metadata['infer_ms']}ms): "
            f"bbox={stats['bbox_mm']}mm, faces={stats['faces']}, watertight={stats['watertight']}, manifold={stats['manifold']}"
        )
        assert stats["watertight"], f"Instant depth ({solid_mode}) not watertight: boundary={stats['boundary_edges']}"
        assert stats["manifold"], f"Instant depth ({solid_mode}) non-manifold: {stats['non_manifold_edges']}"
        assert stats["faces"] > 500
        assert stats["has_colors"]
        assert abs(max(stats["bbox_mm"][:2]) - 100.0) < 6.0


def test_freehand_orbit_photogrammetry():
    t0 = time.perf_counter()
    mat_img, ppm, half_mm = _render_mat_texture()
    frames = []
    for i in range(10):
        az = i * 36.0
        fr, _ = _render_synthetic_turntable_view(
            mat_img, ppm, half_mm, az_deg=az, el_deg=26.0, cyl_radius_mm=26.0, cyl_height_mm=44.0
        )
        frames.append(fr)

    mesh = reconstruct_freehand_orbit(frames, quality="fast", target_size_mm=90.0, smooth_iters=4)
    dt = time.perf_counter() - t0
    stats = analyze_mesh(mesh)
    print(
        f"[PASS] 360° Freehand Orbit ({mesh.metadata['engine']}, {dt:.2f}s): "
        f"sfm_cams={mesh.metadata['sfm_registered']}/{len(frames)}, landmarks={mesh.metadata['sfm_landmarks']}, "
        f"bbox={stats['bbox_mm']}mm, faces={stats['faces']}, watertight={stats['watertight']}"
    )
    assert stats["watertight"], f"Orbit mesh not watertight: boundary={stats['boundary_edges']}"
    assert stats["faces"] > 400
    assert abs(max(stats["bbox_mm"]) - 90.0) < 3.0


def test_mesh_edits_and_all_exporters(mesh: MeshData):
    # Test caliper rescale
    scaled = rescale_mesh(mesh, target_max_mm=120.0)
    s_stats = analyze_mesh(scaled)
    assert abs(max(s_stats["bbox_mm"]) - 120.0) < 0.2

    # Test base trim plane
    trimmed = trim_base_plane(scaled, cut_height_mm=6.0)
    t_stats = analyze_mesh(trimmed)
    assert t_stats["watertight"], f"Trimmed mesh not watertight: boundary={t_stats['boundary_edges']}"
    assert t_stats["bbox_mm"][2] < s_stats["bbox_mm"][2] - 4.0

    # Test decimation
    dec = decimate_vertex_clustering(trimmed, max_faces=4000)
    d_stats = analyze_mesh(dec)
    assert d_stats["faces"] <= 6500 and d_stats["faces"] > 200

    # Test all 6 binary/text exporters and parse them back!
    stl_bytes = export_stl_binary(dec)
    assert len(stl_bytes) == 84 + 50 * len(dec.faces)
    assert not stl_bytes[:5] == b"solid"
    n_stl = struct.unpack("<I", stl_bytes[80:84])[0]
    assert n_stl == len(dec.faces)

    tmf_bytes = export_3mf(dec, title="TestScan")
    with zipfile.ZipFile(io.BytesIO(tmf_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"}.issubset(names)
        root = ET.fromstring(zf.read("3D/3dmodel.model"))
        assert root.attrib.get("unit") == "millimeter"
        verts_xml = root.findall(".//{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}vertex")
        tris_xml = root.findall(".//{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}triangle")
        assert len(verts_xml) == len(dec.vertices)
        assert len(tris_xml) == len(dec.faces)

    obj_bytes = export_obj(dec, name="TestScan")
    obj_text = obj_bytes.decode("utf-8")
    assert obj_text.count("\nv ") == len(dec.vertices)
    assert obj_text.count("\nf ") == len(dec.faces)

    ply_bytes = export_ply_binary(dec)
    assert ply_bytes.startswith(b"ply\nformat binary_little_endian 1.0")
    assert f"element vertex {len(dec.vertices)}".encode() in ply_bytes
    assert f"element face {len(dec.faces)}".encode() in ply_bytes

    glb_bytes = export_glb(dec, name="TestScan")
    magic, ver, total_len = struct.unpack("<4sII", glb_bytes[:12])
    assert magic == b"glTF" and ver == 2 and total_len == len(glb_bytes)
    j_len, j_type = struct.unpack("<II", glb_bytes[12:20])
    assert j_type == 0x4E4F534A
    gltf_doc = json.loads(glb_bytes[20 : 20 + j_len].decode("utf-8"))
    assert gltf_doc["accessors"][0]["count"] == len(dec.vertices)

    sc3d_bytes = export_preview_bin(dec)
    s_magic, nv, nf, flags = struct.unpack("<4sIII", sc3d_bytes[:16])
    assert s_magic == b"SC3D" and nv == len(dec.vertices) and nf == len(dec.faces) and flags == 1

    print(
        f"[PASS] Edits & All 6 Exporters verified: STL={len(stl_bytes)//1024}KB, "
        f"3MF={len(tmf_bytes)//1024}KB, OBJ={len(obj_bytes)//1024}KB, "
        f"PLY={len(ply_bytes)//1024}KB, GLB={len(glb_bytes)//1024}KB, SC3D={len(sc3d_bytes)//1024}KB"
    )


if __name__ == "__main__":
    test_calibration_mat_svg()
    mesh = test_turntable_ground_truth_metric()
    test_instant_depth_onnx()
    test_freehand_orbit_photogrammetry()
    test_mesh_edits_and_all_exporters(mesh)
    print("\nALL GROUND-TRUTH ENGINE & EXPORTER TESTS PASSED!")
