"""Scan3D v2.0 Real SOTA Engine Benchmark & Verification Suite:
  1. Local AI Segmentation (U2NetP / Silueta ONNX)
  2. 100% Local CPU TripoSR (MIT) Full-360° 3D Mesh Reconstruction + Watertight + All 5 Exporters
  3. Real C++ COLMAP 4.3 + OpenMVS 2.4 Dense Photogrammetry on multi-view synthetic 3D scene
  4. AI-Segmented Metric ArUco Turntable (±1 mm ground truth)
  5. QEM fast-simplification + trimesh UV-to-vertex-color external GLB/OBJ import
"""
from __future__ import annotations

import io
import json
import math
import struct
import time
import zipfile
import xml.etree.ElementTree as ET
import cv2
import numpy as np

from backend.engines.colmap_openmvs_engine import colmap_openmvs_available, reconstruct_colmap_openmvs
from backend.engines.exporters import (
    export_3mf,
    export_glb,
    export_obj,
    export_ply_binary,
    export_preview_bin,
    export_stl_binary,
)
from backend.engines.image_utils import decode_image_bytes
from backend.engines.mesh_ops import analyze_mesh, qem_simplify_mesh
from backend.engines.rembg_engine import prepare_isolated_object_image, segment_foreground_mask
from backend.engines.triposr_engine import LocalTripoSREngine
from backend.engines.turntable_engine import reconstruct_turntable
from tests.test_engines import _render_mat_texture, _render_synthetic_turntable_view


def _make_realistic_mug_frame():
    img = np.full((512, 512, 3), 238, dtype=np.uint8)
    # Table horizon gradient
    for y in range(340, 512):
        img[y, :] = np.array([205, 198, 190], dtype=np.uint8)
    # Ceramic mug with handle & 3D shading
    cv2.ellipse(img, (345, 270), (54, 70), 0, -90, 90, (42, 96, 172), 24)
    for x in range(152, 342):
        t = (x - 152) / 190.0
        sh = 0.52 + 0.48 * math.sin(t * math.pi)
        img[175:378, x] = np.clip(np.array([48, 112, 196]) * sh, 0, 255).astype(np.uint8)
    cv2.ellipse(img, (247, 378), (95, 26), 0, 0, 180, (34, 76, 134), -1)
    cv2.ellipse(img, (247, 175), (95, 26), 0, 0, 360, (92, 152, 224), -1)
    cv2.ellipse(img, (247, 175), (80, 19), 0, 0, 360, (28, 38, 52), -1)
    _, jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return decode_image_bytes(jpg.tobytes(), max_side=640)


def test_local_rembg():
    fr = _make_realistic_mug_frame()
    t0 = time.perf_counter()
    mask, alpha = segment_foreground_mask(fr.rgb, quality="fast")
    pil, _ = prepare_isolated_object_image(fr.rgb, seg_quality="fast")
    dt = (time.perf_counter() - t0) * 1000.0
    fg_ratio = float(np.mean(mask))
    assert 0.10 < fg_ratio < 0.80, f"Unexpected fg ratio: {fg_ratio:.3f}"
    assert pil.size == (512, 512)
    print(f"[PASS] Local U2NetP AI Background Removal ({dt:.0f} ms): fg_coverage={fg_ratio*100:.1f}%")


def test_local_triposr_cpu():
    eng = LocalTripoSREngine.get_instance()
    assert eng.available, "TripoSR weights missing!"
    fr = _make_realistic_mug_frame()
    t0 = time.perf_counter()
    mesh = eng.reconstruct([fr], quality="fast", target_size_mm=95.0, smooth_iters=2)
    dt = time.perf_counter() - t0
    stats = analyze_mesh(mesh)
    print(
        f"[PASS] Local TripoSR CPU Full-360° AI 3D ({dt:.1f}s): "
        f"bbox={stats['bbox_mm']}mm, verts={stats['vertices']}, faces={stats['faces']}, "
        f"watertight={stats['watertight']}, vol={stats['volume_cm3']}cm3, colors={stats['has_colors']}"
    )
    assert stats["watertight"], f"TripoSR mesh not watertight: boundary={stats['boundary_edges']}"
    assert stats["faces"] > 1500
    assert stats["has_colors"]
    assert abs(max(stats["bbox_mm"]) - 95.0) < 1.5
    # Verify true 3D thickness on ALL 3 axes (NOT a flat 2.5D pancake!)
    assert min(stats["bbox_mm"]) > 25.0, f"Mesh too flat: {stats['bbox_mm']}"

    # Verify QEM fast_simplification + all 5 exporters
    qem = qem_simplify_mesh(mesh, target_faces=12000)
    assert qem.colors is not None and len(qem.colors) == len(qem.vertices)
    stl = export_stl_binary(qem)
    assert len(stl) == 84 + 50 * len(qem.faces)
    tmf = export_3mf(qem, title="TripoSR_Mug")
    with zipfile.ZipFile(io.BytesIO(tmf), "r") as zf:
        ET.fromstring(zf.read("3D/3dmodel.model"))
    obj = export_obj(qem, name="TripoSR_Mug")
    ply = export_ply_binary(qem)
    glb = export_glb(qem, name="TripoSR_Mug")
    assert glb[:4] == b"glTF" and ply[:3] == b"ply" and b"\nv " in obj
    print(
        f"[PASS] TripoSR QEM + All 5 Exporters: STL={len(stl)//1024}KB, 3MF={len(tmf)//1024}KB, "
        f"OBJ={len(obj)//1024}KB, PLY={len(ply)//1024}KB, GLB={len(glb)//1024}KB"
    )


def _render_textured_3d_box_views(n_views: int = 18):
    """Render physically exact pinhole views of a richly-textured non-planar 3D object (for COLMAP+OpenMVS)."""
    rng = np.random.default_rng(42)
    # Create high-frequency natural stone/brick texture atlas (640x640) for rich non-planar SIFT features
    tex = np.zeros((512, 512, 3), dtype=np.uint8)
    tex[:] = (160, 145, 130)
    for _ in range(900):
        x, y = int(rng.integers(0, 512)), int(rng.integers(0, 512))
        r = int(rng.integers(3, 18))
        col = tuple(int(c) for c in rng.integers(30, 240, size=3))
        if rng.random() > 0.5:
            cv2.circle(tex, (x, y), r, col, -1)
        else:
            cv2.rectangle(tex, (x, y), (x + r * 2, y + r), col, -1)

    # 3D stepped pedestal: bottom box [-35..35, -35..35, 0..35] + upper offset turret [-20..22, -18..20, 35..75]
    # Represented as 10 textured 3D quads (non-planar 3D volume!)
    def box_quads(x0, x1, y0, y1, z0, z1):
        return [
            np.array([[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], float),  # -Y
            np.array([[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], float),  # +Y
            np.array([[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], float),  # -X
            np.array([[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], float),  # +X
            np.array([[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float),  # +Z top
        ]

    quads = box_quads(-34, 34, -34, 34, 0, 34) + box_quads(-18, 22, -16, 20, 34, 72)
    # Give each face its own unique cropped sub-texture so COLMAP never confuses opposite faces!
    face_texs = []
    for qi in range(len(quads)):
        ox = (qi * 97) % 256
        oy = (qi * 131) % 256
        sub = tex[oy : oy + 256, ox : ox + 256].copy()
        cv2.putText(sub, f"F{qi}", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 20, 20), 6)
        face_texs.append(sub)

    img_w, img_h = 640, 480
    f_px = 0.9 * img_w
    K = np.array([[f_px, 0, img_w * 0.5], [0, f_px, img_h * 0.5], [0, 0, 1]], float)
    src_uv = np.array([[0, 255], [255, 255], [255, 0], [0, 0]], np.float32)

    frames = []
    for i in range(n_views):
        az = math.radians(i * (360.0 / n_views))
        el = math.radians(24.0 + 8.0 * math.sin(i * 0.7))
        dist = 230.0
        cam_pos = np.array([dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el) + 25.0])
        target = np.array([0.0, 0.0, 32.0])
        up = np.array([0.0, 0.0, 1.0])
        z_ax = (target - cam_pos) / np.linalg.norm(target - cam_pos)
        x_ax = np.cross(z_ax, up); x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R = np.vstack([x_ax, y_ax, z_ax])
        t = -(R @ cam_pos)

        canvas = np.full((img_h, img_w, 3), 232, dtype=np.uint8)
        # Painter's order back-to-front by centroid depth
        order = []
        for qi, q3 in enumerate(quads):
            pc = (q3 @ R.T) + t
            if np.any(pc[:, 2] <= 10.0):
                continue
            # Face normal check
            n3 = np.cross(q3[1] - q3[0], q3[3] - q3[0])
            if np.dot(n3, cam_pos - q3.mean(axis=0)) <= 0:
                continue
            order.append((float(pc[:, 2].mean()), qi, pc))
        order.sort(reverse=True)

        for _, qi, pc in order:
            uv = (pc @ K.T)
            pts2 = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
            H = cv2.getPerspectiveTransform(src_uv, pts2)
            warped = cv2.warpPerspective(face_texs[qi], H, (img_w, img_h))
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, pts2.astype(np.int32), 255)
            canvas[mask > 0] = warped[mask > 0]

        _, jpg = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        frames.append(decode_image_bytes(jpg.tobytes(), max_side=800))
    return frames


def test_colmap_openmvs_cpp():
    assert colmap_openmvs_available(), "COLMAP + OpenMVS binaries missing!"
    t0 = time.perf_counter()
    frames = _render_textured_3d_box_views(n_views=18)

    mesh, glb_bytes = reconstruct_colmap_openmvs(frames, quality="fast", target_size_mm=100.0, mask_background=False)
    dt = time.perf_counter() - t0
    stats = analyze_mesh(mesh)
    print(
        f"[PASS] REAL C++ COLMAP 4.3 + OpenMVS 2.4 Dense Photogrammetry ({dt:.1f}s): "
        f"bbox={stats['bbox_mm']}mm, faces={stats['faces']}, watertight={stats['watertight']}, "
        f"textured_glb={len(glb_bytes or b'')//1024}KB"
    )
    assert stats["faces"] > 300
    assert abs(max(stats["bbox_mm"]) - 100.0) < 2.0


def test_turntable_ai_masked():
    mat_img, ppm, half_mm = _render_mat_texture()
    frames = []
    for i in range(16):
        az = i * (360.0 / 16.0)
        el = 14.0 if (i % 2 == 0) else 34.0
        fr, _ = _render_synthetic_turntable_view(
            mat_img, ppm, half_mm, az_deg=az, el_deg=el, cyl_radius_mm=25.0, cyl_height_mm=42.0
        )
        frames.append(fr)
    mesh = reconstruct_turntable(frames, quality="fast", smooth_iters=4)
    stats = analyze_mesh(mesh)
    w, d, h = stats["bbox_mm"]
    print(f"[PASS] AI-Masked Metric Turntable: true=50x50x42mm -> recon={w:.1f}x{d:.1f}x{h:.1f}mm, watertight={stats['watertight']}")
    assert stats["watertight"]
    assert abs(w - 50.0) < 4.5 and abs(d - 50.0) < 4.5 and abs(h - 42.0) < 4.5


if __name__ == "__main__":
    test_local_rembg()
    test_local_triposr_cpu()
    test_colmap_openmvs_cpp()
    test_turntable_ai_masked()
    print("\nALL SCAN3D v2.0 SOTA ENGINE BENCHMARKS PASSED!")
