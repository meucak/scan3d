"""Engine 3: Metric ArUco Calibration Mat (True mm) + Coarse-to-Fine Visual Hull & Photo-Carving."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

from .image_utils import DecodedFrame, estimate_intrinsics
from .mesh_ops import (
    MeshData,
    center_and_seat_on_bed,
    ensure_outward_winding,
    keep_largest_component,
    remove_degenerate_and_unused,
    taubin_smooth,
)

# Standardized Calibration Mat Constants (SCAN3D_MAT_V1 — fits A4 210x297mm)
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50
MAT_NUM_MARKERS = 12
MAT_RING_RADIUS_MM = 78.0
MAT_MARKER_SIZE_MM = 22.0
SCAN_ZONE_RADIUS_MM = 58.0
SCAN_ZONE_MAX_Z_MM = 128.0


def build_mat_marker_corners_3d() -> Dict[int, np.ndarray]:
    """
    Exact 3D coordinates (mm) of the 4 corners of each ArUco marker (IDs 0..11) on plane Z=0.
    OpenCV ArUco corner order: top-left, top-right, bottom-right, bottom-left in marker image coords.
    On our mat, each marker is oriented axis-aligned (+X right, +Y up on mat -> image +y goes -Y).
    """
    half = 0.5 * MAT_MARKER_SIZE_MM
    corners_map: Dict[int, np.ndarray] = {}
    for mid in range(MAT_NUM_MARKERS):
        theta = 2.0 * math.pi * mid / MAT_NUM_MARKERS
        cx = MAT_RING_RADIUS_MM * math.cos(theta)
        cy = MAT_RING_RADIUS_MM * math.sin(theta)
        # Marker image TL=(-half, +half), TR=(+half, +half), BR=(+half, -half), BL=(-half, -half)
        corners_map[mid] = np.array([
            [cx - half, cy + half, 0.0],
            [cx + half, cy + half, 0.0],
            [cx + half, cy - half, 0.0],
            [cx - half, cy - half, 0.0],
        ], dtype=np.float64)
    return corners_map


MAT_CORNERS_3D = build_mat_marker_corners_3d()


def generate_calibration_mat_svg() -> str:
    """Generate exact millimeter-accurate A4 (210x297 mm) printable SVG calibration mat."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    page_w, page_h = 210.0, 297.0
    cx0, cy0 = page_w * 0.5, page_h * 0.5  # Center of A4 sheet

    svg_parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{page_w}mm" height="{page_h}mm" '
        f'viewBox="0 0 {page_w} {page_h}">',
        '<rect x="0" y="0" width="210" height="297" fill="#FFFFFF"/>',
        # Outer calibration frame
        f'<rect x="10" y="10" width="190" height="277" fill="none" stroke="#1A1D21" stroke-width="0.4" rx="2"/>',
        # Title & instructions
        '<text x="105" y="23" font-family="sans-serif" font-size="6.2" font-weight="700" '
        'text-anchor="middle" fill="#141517">SCAN3D METRİK KALİBRASYON MATI — V1 (1:1 ÖLÇEK A4)</text>',
        '<text x="105" y="30" font-family="sans-serif" font-size="3.4" text-anchor="middle" fill="#4A4F57">'
        'Yazdırırken %100 / Gerçek Boyut (Actual Size) seçin • Nesneyi orta daireye yerleştirin</text>',
        # Scan zone guide circle (subtle light gray so it does not confuse silhouette segmentation!)
        f'<circle cx="{cx0:.2f}" cy="{cy0:.2f}" r="{SCAN_ZONE_RADIUS_MM:.2f}" '
        'fill="#FFFFFF" stroke="#D2D5DC" stroke-width="0.35" stroke-dasharray="2.5,2.5"/>',
        # Tiny center crosshair (very light gray)
        f'<line x1="{cx0 - 4:.2f}" y1="{cy0:.2f}" x2="{cx0 + 4:.2f}" y2="{cy0:.2f}" stroke="#C8CCD4" stroke-width="0.25"/>',
        f'<line x1="{cx0:.2f}" y1="{cy0 - 4:.2f}" x2="{cx0:.2f}" y2="{cy0 + 4:.2f}" stroke="#C8CCD4" stroke-width="0.25"/>',
    ]

    # Render each 4x4 ArUco marker (6x6 cells including 1-cell black border)
    cells = 6
    cell_mm = MAT_MARKER_SIZE_MM / cells
    for mid, pts3d in MAT_CORNERS_3D.items():
        # World (X right, Y up) -> SVG (cx0 + X, cy0 - Y)
        x_tl = cx0 + float(pts3d[0, 0])
        y_tl = cy0 - float(pts3d[0, 1])
        img = cv2.aruco.generateImageMarker(aruco_dict, mid, cells)
        svg_parts.append(f'<g id="aruco-{mid}">')
        svg_parts.append(f'<rect x="{x_tl:.3f}" y="{y_tl:.3f}" width="{MAT_MARKER_SIZE_MM:.3f}" '
                         f'height="{MAT_MARKER_SIZE_MM:.3f}" fill="#FFFFFF"/>')
        for r in range(cells):
            for c in range(cells):
                if img[r, c] < 128:
                    rx = x_tl + c * cell_mm
                    ry = y_tl + r * cell_mm
                    svg_parts.append(
                        f'<rect x="{rx:.3f}" y="{ry:.3f}" width="{cell_mm + 0.02:.3f}" '
                        f'height="{cell_mm + 0.02:.3f}" fill="#000000"/>'
                    )
        svg_parts.append('</g>')

    # 100mm verification ruler at bottom
    ry0 = 268.0
    rx0 = 55.0
    svg_parts.append(f'<line x1="{rx0}" y1="{ry0}" x2="{rx0 + 100}" y2="{ry0}" stroke="#141517" stroke-width="0.45"/>')
    for mm in range(0, 101, 5):
        tick = 4.0 if mm % 10 == 0 else 2.2
        svg_parts.append(
            f'<line x1="{rx0 + mm}" y1="{ry0 - tick}" x2="{rx0 + mm}" y2="{ry0}" stroke="#141517" stroke-width="0.35"/>'
        )
        if mm % 20 == 0:
            svg_parts.append(
                f'<text x="{rx0 + mm}" y="{ry0 + 4.5}" font-family="monospace" font-size="3.1" '
                f'text-anchor="middle" fill="#141517">{mm}</text>'
            )
    svg_parts.append(
        f'<text x="105" y="{ry0 + 10.5}" font-family="sans-serif" font-size="3.1" text-anchor="middle" fill="#4A4F57">'
        'Ölçek Doğrulama Cetveli: 0 — 100 mm (R=78 mm • 12× ArUco 4×4)</text>'
    )
    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


@dataclass
class CalibratedView:
    frame: DecodedFrame
    K: np.ndarray            # (3, 3) float64
    R: np.ndarray            # (3, 3) float64 world -> cam
    t: np.ndarray            # (3,) float64 world -> cam
    cam_pos: np.ndarray      # (3,) float64 camera center in world mm
    azimuth_deg: float
    elevation_deg: float
    markers_found: int
    reproj_err_px: float
    mask: Optional[np.ndarray] = None  # (H, W) bool foreground silhouette


def detect_mat_pose(frame: DecodedFrame, K: Optional[np.ndarray] = None) -> Optional[CalibratedView]:
    """Detect SCAN3D_MAT_V1 ArUco ring and solve exact 6-DoF camera pose in millimeters."""
    if K is None:
        K = estimate_intrinsics(frame.width, frame.height, frame.focal_px)

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 35
    params.adaptiveThreshWinSizeStep = 6
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None

    obj_pts = []
    img_pts = []
    found = 0
    for c_arr, mid_arr in zip(corners, ids):
        mid = int(mid_arr[0])
        if mid in MAT_CORNERS_3D:
            obj_pts.append(MAT_CORNERS_3D[mid])
            img_pts.append(c_arr[0].astype(np.float64))
            found += 1

    if found == 0:
        return None

    obj = np.vstack(obj_pts).astype(np.float64)
    img = np.vstack(img_pts).astype(np.float64)
    dist = np.zeros((4, 1), dtype=np.float64)

    ok = False
    rvec = None
    tvec = None
    if found >= 2:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj, img, K, dist,
            iterationsCount=200,
            reprojectionError=4.5,
            confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if ok and inliers is not None and len(inliers) >= 4:
            in_idx = inliers.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(obj[in_idx], img[in_idx], K, dist, rvec, tvec)
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)

    if not ok or rvec is None or tvec is None:
        return None

    # Validate reprojection error
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    errs = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    med_err = float(np.median(errs))
    if med_err > 6.0:
        return None

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)
    cam_pos = -(R.T @ t)
    # Camera must be physically above the mat (Z > 5 mm) and within reasonable range (50mm..2000mm)
    dist_origin = float(np.linalg.norm(cam_pos))
    if cam_pos[2] < 5.0 or dist_origin < 50.0 or dist_origin > 2500.0:
        return None

    az = math.degrees(math.atan2(cam_pos[1], cam_pos[0])) % 360.0
    horiz = math.hypot(cam_pos[0], cam_pos[1])
    el = math.degrees(math.atan2(cam_pos[2], max(horiz, 1e-6)))

    return CalibratedView(
        frame=frame,
        K=K,
        R=R,
        t=t,
        cam_pos=cam_pos,
        azimuth_deg=az,
        elevation_deg=el,
        markers_found=found,
        reproj_err_px=med_err,
    )


def _project_points(pts3d: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) world mm points to pixel (u, v, z_cam)."""
    cam = pts3d @ R.T + t.reshape(1, 3)
    z = cam[:, 2]
    inv_z = 1.0 / np.maximum(z, 1e-6)
    u = K[0, 0] * (cam[:, 0] * inv_z) + K[0, 2]
    v = K[1, 1] * (cam[:, 1] * inv_z) + K[1, 2]
    return u, v, z


def _extract_object_silhouette(view: CalibratedView, bg_view: Optional[CalibratedView] = None) -> np.ndarray:
    """
    Extract clean binary silhouette of the object sitting on the calibration mat.
    Uses projected 3D scan cylinder ROI + either warped empty-mat subtraction or adaptive mat-color separation.
    """
    h, w = view.frame.height, view.frame.width
    bgr = view.frame.bgr

    # Build 2D convex hull of the projected 3D scan cylinder (bottom & top circles)
    angles = np.linspace(0, 2.0 * math.pi, 48, endpoint=False)
    r_roi = SCAN_ZONE_RADIUS_MM + 4.0
    circ_bot = np.column_stack([r_roi * np.cos(angles), r_roi * np.sin(angles), np.zeros_like(angles)])
    circ_top = np.column_stack([r_roi * np.cos(angles), r_roi * np.sin(angles), np.full_like(angles, SCAN_ZONE_MAX_Z_MM)])
    cyl_pts = np.vstack([circ_bot, circ_top])
    u, v, z = _project_points(cyl_pts, view.K, view.R, view.t)
    valid = z > 10.0
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    if np.sum(valid) >= 6:
        pts2 = np.column_stack([u[valid], v[valid]]).astype(np.int32)
        hull = cv2.convexHull(pts2)
        cv2.fillConvexPoly(roi_mask, hull, 255)
    else:
        roi_mask[:] = 255

    # Also build exact projected inner floor disk (for sampling mat background color)
    floor_mask = np.zeros((h, w), dtype=np.uint8)
    u_f, v_f, z_f = _project_points(circ_bot, view.K, view.R, view.t)
    if np.all(z_f > 10.0):
        cv2.fillConvexPoly(floor_mask, np.column_stack([u_f, v_f]).astype(np.int32), 255)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    if bg_view is not None:
        # Warp empty mat image onto current view via Z=0 plane homography
        H_cur = view.K @ np.column_stack([view.R[:, 0], view.R[:, 1], view.t])
        H_bg = bg_view.K @ np.column_stack([bg_view.R[:, 0], bg_view.R[:, 1], bg_view.t])
        H_rel = H_cur @ np.linalg.inv(H_bg)
        warped_bg = cv2.warpPerspective(bg_view.frame.bgr, H_rel, (w, h), borderMode=cv2.BORDER_REPLICATE)
        bg_lab = cv2.cvtColor(warped_bg, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Weight chroma slightly more than lightness to reject soft shadows
        dl = (lab[:, :, 0] - bg_lab[:, :, 0]) * 0.72
        da = (lab[:, :, 1] - bg_lab[:, :, 1]) * 1.35
        db = (lab[:, :, 2] - bg_lab[:, :, 2]) * 1.35
        diff = np.sqrt(dl * dl + da * da + db * db)
        fg = (diff > 15.0) & (roi_mask > 0)
    else:
        # Sample clean mat white paper pixels in ring r in [52..62 mm] on Z=0
        ring_out = np.zeros((h, w), dtype=np.uint8)
        ring_in = np.zeros((h, w), dtype=np.uint8)
        c_out = np.column_stack([62.0 * np.cos(angles), 62.0 * np.sin(angles), np.zeros_like(angles)])
        c_in = np.column_stack([50.0 * np.cos(angles), 50.0 * np.sin(angles), np.zeros_like(angles)])
        uo, vo, zo = _project_points(c_out, view.K, view.R, view.t)
        ui, vi, zi = _project_points(c_in, view.K, view.R, view.t)
        if np.all(zo > 10.0) and np.all(zi > 10.0):
            cv2.fillConvexPoly(ring_out, np.column_stack([uo, vo]).astype(np.int32), 255)
            cv2.fillConvexPoly(ring_in, np.column_stack([ui, vi]).astype(np.int32), 255)
        sample_ring = (ring_out > 0) & (ring_in == 0)
        if np.sum(sample_ring) > 30:
            mat_pixels = lab[sample_ring]
            # Upper bright half of ring avoids shadows & markers
            bright_q = np.percentile(mat_pixels[:, 0], 55.0)
            clean_mat = mat_pixels[mat_pixels[:, 0] >= bright_q]
            if len(clean_mat) < 10:
                clean_mat = mat_pixels
            mat_med = np.median(clean_mat, axis=0)
            mat_std = np.maximum(np.std(clean_mat, axis=0), np.array([6.0, 2.5, 2.5], dtype=np.float32))
        else:
            mat_med = np.array([225.0, 128.0, 128.0], dtype=np.float32)
            mat_std = np.array([12.0, 4.0, 4.0], dtype=np.float32)

        # Shadow-resilient distance from mat paper:
        # Pure shadows drop L slightly without changing a,b chroma. Real objects differ in chroma OR drop L sharply OR exceed brightness.
        dl = lab[:, :, 0] - mat_med[0]
        da = lab[:, :, 1] - mat_med[1]
        db = lab[:, :, 2] - mat_med[2]
        chroma_dist = np.sqrt(da * da + db * db)
        luma_drop = np.maximum(0.0, -dl)
        luma_rise = np.maximum(0.0, dl)

        # Score combines chromatic deviation + strong luminance difference
        fg_score = (chroma_dist / max(float(mat_std[1] + mat_std[2]) * 0.9, 5.5)) + \
                   (luma_drop / max(float(mat_std[0]) * 2.8, 28.0)) + \
                   (luma_rise / max(float(mat_std[0]) * 2.2, 18.0))

        # Fuse with local AI foreground matting (U2NetP) when available to reject shadows & glare on real desks!
        fg_color = (fg_score > 1.35) & (roi_mask > 0)
        try:
            from .rembg_engine import segment_foreground_mask
            ai_mask, ai_alpha = segment_foreground_mask(view.frame.rgb, quality="fast", threshold=0.35)
            ai_in_roi = ai_mask & (roi_mask > 0)
            # Combine AI silhouette with high-confidence color silhouette inside scan zone
            if np.sum(ai_in_roi) > 80 and np.sum(fg_color) > 80:
                overlap = float(np.sum(ai_in_roi & fg_color)) / float(max(np.sum(fg_color), 1))
                # Use AI matte strictly to prune background clutter/shadows without bleeding onto white mat paper
                if overlap > 0.35:
                    fg = fg_color & (ai_alpha > 0.12)
                else:
                    fg = fg_color
            else:
                fg = fg_color
        except Exception:
            fg = fg_color

    # Morphological cleanup + fill interior holes + keep significant components
    m_u8 = fg.astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k_close)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_open)
    mask = ndimage.binary_fill_holes(m_u8 > 0)

    # Keep largest component touching or inside scan zone
    labeled, n_comp = ndimage.label(mask)
    if n_comp > 1:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        best = int(np.argmax(counts))
        # Keep components at least 15% of largest (in case a thin part disconnects in 1 angle)
        keep_ids = np.where(counts >= max(40, int(counts[best] * 0.15)))[0]
        mask = np.isin(labeled, keep_ids)

    return mask


def _evaluate_voxels_in_views(
    pts_mm: np.ndarray,
    views: List[CalibratedView],
    max_outliers: int,
) -> np.ndarray:
    """Vectorized multi-view silhouette vote check for (N, 3) 3D points in mm."""
    n_pts = len(pts_mm)
    n_views = len(views)
    if n_pts == 0 or n_views == 0:
        return np.zeros(n_pts, dtype=bool)

    votes = np.zeros(n_pts, dtype=np.int16)
    seen = np.zeros(n_pts, dtype=np.int16)

    # Process in cache-friendly chunks to keep peak RAM < 120 MB
    chunk = 131072
    for start in range(0, n_pts, chunk):
        end = min(n_pts, start + chunk)
        p = pts_mm[start:end]
        v_chunk = np.zeros(end - start, dtype=np.int16)
        s_chunk = np.zeros(end - start, dtype=np.int16)

        for vw in views:
            mask = vw.mask
            h, w = mask.shape
            u, v, z = _project_points(p, vw.K, vw.R, vw.t)
            ui = np.rint(u).astype(np.int32)
            vi = np.rint(v).astype(np.int32)
            in_img = (z > 10.0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            s_chunk += in_img.astype(np.int16)
            if np.any(in_img):
                idx = np.where(in_img)[0]
                v_chunk[idx] += mask[vi[idx], ui[idx]].astype(np.int16)

        votes[start:end] = v_chunk
        seen[start:end] = s_chunk

    req = np.maximum(1, seen - max_outliers)
    return (seen >= max(2, min(n_views, 3))) & (votes >= req)


def _bake_vertex_colors(
    verts_mm: np.ndarray,
    normals: np.ndarray,
    views: List[CalibratedView],
) -> np.ndarray:
    """Project every mesh vertex to the sharpest front-facing calibrated camera view to bake RGB."""
    n_v = len(verts_mm)
    acc_rgb = np.zeros((n_v, 3), dtype=np.float64)
    acc_w = np.zeros(n_v, dtype=np.float64)

    for vw in views:
        rgb = vw.frame.rgb
        mask = vw.mask
        h, w = rgb.shape[:2]
        u, v, z = _project_points(verts_mm, vw.K, vw.R, vw.t)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        in_img = (z > 10.0) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        if not np.any(in_img):
            continue
        idx = np.where(in_img)[0]
        # Prefer views where camera directly faces the vertex normal
        view_dir = vw.cam_pos.reshape(1, 3) - verts_mm[idx]
        v_norm = np.linalg.norm(view_dir, axis=1, keepdims=True)
        view_dir = view_dir / np.maximum(v_norm, 1e-6)
        cos_theta = np.sum(normals[idx] * view_dir, axis=1)
        front = cos_theta > 0.12
        if not np.any(front):
            continue
        idx = idx[front]
        w_val = (cos_theta[front] ** 3) * (1.0 + 0.5 * mask[vi[idx], ui[idx]].astype(np.float64))
        cols = rgb[vi[idx], ui[idx]].astype(np.float64)
        acc_rgb[idx] += cols * w_val[:, None]
        acc_w[idx] += w_val

    fallback = np.full((n_v, 3), 185, dtype=np.uint8)
    valid = acc_w > 1e-6
    out = fallback
    if np.any(valid):
        out[valid] = np.clip(np.round(acc_rgb[valid] / acc_w[valid, None]), 0, 255).astype(np.uint8)
    return out


def reconstruct_turntable(
    frames: List[DecodedFrame],
    bg_frame: Optional[DecodedFrame] = None,
    quality: str = "balanced",
    smooth_iters: int = 6,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> MeshData:
    """
    Reconstruct a true-millimeter watertight 3D mesh from multi-angle photos on SCAN3D_MAT_V1.
    """
    if len(frames) < 4:
        raise ValueError("Metrik döner tabla taraması için en az 4 farklı açıdan fotoğraf gereklidir.")

    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    report(10, "ArUco kalibrasyon işaretleri tespit ediliyor...")
    bg_view = detect_mat_pose(bg_frame) if bg_frame is not None else None
    views: List[CalibratedView] = []
    for fr in frames:
        vw = detect_mat_pose(fr)
        if vw is not None:
            views.append(vw)

    if len(views) < 4:
        raise ValueError(
            f"Yeterli kalibrasyon pozu bulunamadı ({len(views)}/{len(frames)} karede ArUco mat görüldü; en az 4 gerekli)."
        )

    report(28, f"{len(views)} kamera pozu milimetrik olarak çözüldü, siluetler çıkarılıyor...")
    for vw in views:
        vw.mask = _extract_object_silhouette(vw, bg_view=bg_view)

    # Outlier tolerance: keep strict tangent precision for <= 18 views; allow 1 outlier only for dense 20+ view scans
    max_outliers = 0 if len(views) < 20 else (1 if len(views) < 32 else 2)

    # Coarse-to-Fine Sparse Octree Visual Hull Carving
    fine_res = {"fast": 96, "balanced": 128, "high": 160}.get(quality, 128)
    r = SCAN_ZONE_RADIUS_MM
    z_max = SCAN_ZONE_MAX_Z_MM

    report(46, "Kaba 3D hacim oyuluyor (Aşama 1/3)...")
    c_res = 36
    xs = np.linspace(-r, r, c_res, dtype=np.float32)
    ys = np.linspace(-r, r, c_res, dtype=np.float32)
    zs = np.linspace(0.5, z_max, c_res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    cyl_in = (gx * gx + gy * gy) <= (r * r)
    pts_c = np.column_stack([gx[cyl_in], gy[cyl_in], gz[cyl_in]])
    occ_c = _evaluate_voxels_in_views(pts_c, views, max_outliers=max_outliers)

    active_pts = pts_c[occ_c]
    if len(active_pts) < 16:
        raise ValueError("Nesne silueti 3D hacim oluşturamadı. Nesnenin matın ortasında ve kontrastlı olduğundan emin olun.")

    # Compute tight 3D bounding box around active coarse voxels (with 2-voxel margin)
    step_c = (2.0 * r) / (c_res - 1)
    bmin = active_pts.min(axis=0) - 2.0 * step_c
    bmax = active_pts.max(axis=0) + 2.0 * step_c
    bmin[2] = max(0.0, float(bmin[2]))
    span = np.maximum(bmax - bmin, 10.0)
    max_span = float(np.max(span))
    voxel_mm = max_span / float(fine_res)

    nx = max(16, int(math.ceil(span[0] / voxel_mm)))
    ny = max(16, int(math.ceil(span[1] / voxel_mm)))
    nz = max(16, int(math.ceil(span[2] / voxel_mm)))

    # Stage 2: Half-res refinement inside tight bbox
    report(62, "Orta çözünürlükte hacim rafine ediliyor (Aşama 2/3)...")
    h_nx, h_ny, h_nz = max(12, nx // 2), max(12, ny // 2), max(12, nz // 2)
    hx = np.linspace(bmin[0], bmax[0], h_nx, dtype=np.float32)
    hy = np.linspace(bmin[1], bmax[1], h_ny, dtype=np.float32)
    hz = np.linspace(bmin[2], bmax[2], h_nz, dtype=np.float32)
    hgx, hgy, hgz = np.meshgrid(hx, hy, hz, indexing="ij")
    h_pts = np.column_stack([hgx.ravel(), hgy.ravel(), hgz.ravel()])
    h_occ = _evaluate_voxels_in_views(h_pts, views, max_outliers=max_outliers).reshape(h_nx, h_ny, h_nz)
    # Dilate by 1 voxel so fine stage captures full boundary smoothly
    h_dil = ndimage.binary_dilation(h_occ, iterations=1)

    # Stage 3: Full fine-resolution evaluation ONLY inside dilated active mask!
    report(76, f"Yüksek çözünürlükte ({nx}×{ny}×{nz}, {voxel_mm:.2f} mm/voksel) oyuluyor...")
    fx = bmin[0] + (np.arange(nx, dtype=np.float32) + 0.5) * voxel_mm
    fy = bmin[1] + (np.arange(ny, dtype=np.float32) + 0.5) * voxel_mm
    fz = bmin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * voxel_mm

    # Map fine indices to half-res mask
    ix_h = np.clip((np.arange(nx) * h_nx) // nx, 0, h_nx - 1)
    iy_h = np.clip((np.arange(ny) * h_ny) // ny, 0, h_ny - 1)
    iz_h = np.clip((np.arange(nz) * h_nz) // nz, 0, h_nz - 1)
    cand_mask = h_dil[np.ix_(ix_h, iy_h, iz_h)]

    ci, cj, ck = np.where(cand_mask)
    cand_pts = np.column_stack([fx[ci], fy[cj], fz[ck]])
    fine_occ_flat = _evaluate_voxels_in_views(cand_pts, views, max_outliers=max_outliers)

    vol = np.zeros((nx, ny, nz), dtype=np.float32)
    vol[ci[fine_occ_flat], cj[fine_occ_flat], ck[fine_occ_flat]] = 1.0

    if np.sum(vol) < 27:
        raise ValueError("İnce çözünürlükte yeterli voksel kalmadı.")

    # Pad with 0 on all 6 faces -> Marching Cubes mathematically guaranteed closed!
    vol_pad = np.pad(vol, ((2, 2), (2, 2), (2, 2)), mode="constant", constant_values=0.0)
    vol_smooth = ndimage.gaussian_filter(vol_pad, sigma=1.05)

    report(88, "Marching Cubes yüzey çıkarımı ve renk giydirme...")
    verts_vox, faces, normals_mc, _ = marching_cubes(vol_smooth, level=0.48, spacing=(voxel_mm, voxel_mm, voxel_mm))
    # Shift from padded voxel coordinates back to exact world millimeters
    verts_mm = verts_vox.astype(np.float32) + (bmin - 2.0 * voxel_mm).astype(np.float32)
    verts_mm[:, 2] = np.maximum(0.0, verts_mm[:, 2])

    mesh = MeshData(
        vertices=verts_mm,
        faces=faces.astype(np.int32),
        colors=None,
    )
    mesh = remove_degenerate_and_unused(mesh)
    mesh = keep_largest_component(mesh)
    mesh = ensure_outward_winding(mesh)
    if smooth_iters > 0:
        mesh = taubin_smooth(mesh, iterations=min(int(smooth_iters), 12), preserve_z_floor=True)

    # Bake real RGB colors from the calibrated camera views (BEFORE recentering X/Y!)
    from .mesh_ops import compute_vertex_normals
    v_normals = compute_vertex_normals(mesh.vertices, mesh.faces)
    mesh.colors = _bake_vertex_colors(mesh.vertices, v_normals, views)

    # Record calibrated camera poses (shifted to match centered mesh)
    vmin = mesh.vertices.min(axis=0)
    vmax = mesh.vertices.max(axis=0)
    shift = np.array([0.5 * (vmin[0] + vmax[0]), 0.5 * (vmin[1] + vmax[1]), vmin[2]], dtype=np.float32)
    mesh = center_and_seat_on_bed(mesh)

    mesh.camera_poses = [
        {
            "pos": [round(float(vw.cam_pos[0] - shift[0]), 2), round(float(vw.cam_pos[1] - shift[1]), 2), round(float(vw.cam_pos[2] - shift[2]), 2)],
            "azimuth": round(vw.azimuth_deg, 1),
            "elevation": round(vw.elevation_deg, 1),
            "markers": vw.markers_found,
            "reproj_px": round(vw.reproj_err_px, 2),
        }
        for vw in views
    ]
    mesh.metadata = {
        "engine": "metric_aruco_turntable",
        "true_metric_mm": True,
        "voxel_mm": round(voxel_mm, 3),
        "views_calibrated": len(views),
        "views_total": len(frames),
        "avg_reproj_px": round(float(np.mean([v.reproj_err_px for v in views])), 2),
        "used_empty_bg": bg_view is not None,
    }
    report(98, "Metrik 3D tarama tamamlandı!")
    return mesh
