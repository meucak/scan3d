"""Industrial Metric Scale Reference Detection: 1 TL Bi-Metal Coin (26.15 mm) & ISO Credit Card (85.60 x 53.98 mm)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Official Turkish Mint (Darphane) 1 TL bi-metal coin & ISO/IEC 7810 ID-1 bank card specs
COIN_1TL_DIAMETER_MM = 26.15
CARD_WIDTH_MM = 85.60
CARD_HEIGHT_MM = 53.98
CARD_ASPECT = CARD_WIDTH_MM / CARD_HEIGHT_MM  # 1.58577...


@dataclass
class ScaleDetection:
    detected: bool
    ref_type: str  # "coin_1tl" | "credit_card" | "none"
    label: str
    mm_per_px: float
    tilt_deg: float
    confidence: float
    center_xy: Tuple[float, float]
    polygon_xy: List[List[float]] = field(default_factory=list)
    ellipse: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]] = None
    homography_px_to_mm: Optional[np.ndarray] = None

    def to_dict(self, est_object_mm: Optional[float] = None) -> Dict[str, Any]:
        return {
            "detected": bool(self.detected),
            "ref_type": self.ref_type,
            "label": self.label,
            "mm_per_px": round(float(self.mm_per_px), 5),
            "tilt_deg": round(float(self.tilt_deg), 1),
            "confidence": round(float(self.confidence), 3),
            "center_xy": [round(float(self.center_xy[0]), 1), round(float(self.center_xy[1]), 1)],
            "polygon_xy": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in self.polygon_xy],
            "est_object_mm": round(float(est_object_mm), 1) if est_object_mm is not None else None,
        }


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as [TL, TR, BR, BL] starting from the top-left of the longest edge."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(angles)]  # Clockwise in image coords (Y down)
    # Ensure edge 0->1 is a long edge (width=85.60mm), edge 1->2 is short edge (height=53.98mm)
    e0 = float(np.linalg.norm(pts[1] - pts[0]))
    e1 = float(np.linalg.norm(pts[2] - pts[1]))
    if e1 > e0:
        pts = np.roll(pts, -1, axis=0)
    return pts.astype(np.float32)


def _coin_affine_px_to_mm(cx: float, cy: float, major_px: float, minor_px: float, angle_deg: float) -> np.ndarray:
    """
    Build a 3x3 planar homography mapping image pixels on the coin's desk plane into mm,
    compensating for camera pitch foreshortening along the ellipse's minor axis.
    """
    mm_per_px = COIN_1TL_DIAMETER_MM / max(major_px, 1e-3)
    ratio = max(1.0, min(2.4, major_px / max(minor_px, 1e-3)))
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    # Rotate ellipse axes to align major with X, minor with Y, then stretch minor by ratio
    R = np.array([[ct, st, 0.0], [-st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    S = np.array([[mm_per_px, 0.0, 0.0], [0.0, mm_per_px * ratio, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return S @ R @ T


def _ellipse_polygon(cx: float, cy: float, major: float, minor: float, angle_deg: float, n_pts: int = 36) -> List[List[float]]:
    a = 0.5 * major
    b = 0.5 * minor
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    out = []
    for k in range(n_pts):
        phi = 2.0 * math.pi * k / n_pts
        lx = a * math.cos(phi)
        ly = b * math.sin(phi)
        out.append([cx + lx * ct - ly * st, cy + lx * st + ly * ct])
    return out


def _score_1tl_bimetal_ellipse(
    hsv: np.ndarray,
    gray: np.ndarray,
    cx: float,
    cy: float,
    major: float,
    minor: float,
    angle_deg: float,
) -> float:
    """
    Score candidate ellipse against Turkish 1 TL bi-metal signature:
      - Outer ring (0.64..0.94 R): brass/gold (warm hue, distinctly higher saturation than silver center)
      - Inner core (0.00..0.50 R): silver/nickel (bright, lower saturation)
      - Distinct rim contrast against surrounding desk (1.06..1.28 R)
    Returns confidence in [0, 1].
    """
    h_img, w_img = gray.shape[:2]
    rx = 0.5 * major
    ry = 0.5 * minor
    pad = int(math.ceil(rx * 1.35)) + 2
    x0, x1 = max(0, int(cx) - pad), min(w_img, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(h_img, int(cy) + pad + 1)
    if (x1 - x0) < 16 or (y1 - y0) < 16:
        return 0.0

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx.astype(np.float32) - cx
    dy = yy.astype(np.float32) - cy
    th = math.radians(angle_deg)
    ct, st = math.cos(th), math.sin(th)
    ux = (dx * ct + dy * st) / max(rx, 1.0)
    uy = (-dx * st + dy * ct) / max(ry, 1.0)
    rr = np.sqrt(ux * ux + uy * uy)

    core_m = rr <= 0.50
    ring_m = (rr >= 0.64) & (rr <= 0.94)
    out_m = (rr >= 1.08) & (rr <= 1.30)
    if core_m.sum() < 16 or ring_m.sum() < 24 or out_m.sum() < 24:
        return 0.0

    patch_hsv = hsv[y0:y1, x0:x1]
    patch_g = gray[y0:y1, x0:x1].astype(np.float32)

    h_ring = patch_hsv[:, :, 0][ring_m].astype(np.float32)
    s_ring = patch_hsv[:, :, 1][ring_m].astype(np.float32)
    v_ring = patch_hsv[:, :, 2][ring_m].astype(np.float32)

    s_core = patch_hsv[:, :, 1][core_m].astype(np.float32)
    v_core = patch_hsv[:, :, 2][core_m].astype(np.float32)

    h_out = patch_hsv[:, :, 0][out_m].astype(np.float32)
    s_out = patch_hsv[:, :, 1][out_m].astype(np.float32)
    v_out = patch_hsv[:, :, 2][out_m].astype(np.float32)

    # Brass outer ring hue in OpenCV HSV [0..179]: gold/yellow sits around 12..38
    brass_hue_frac = float(np.mean((h_ring >= 10.0) & (h_ring <= 42.0)))
    ring_sat = float(np.median(s_ring))
    core_sat = float(np.median(s_core))
    ring_val = float(np.median(v_ring))
    core_val = float(np.median(v_core))

    # Bi-metal signature: brass ring is MORE saturated than silver core, and both are reasonably bright metallic
    sat_delta = ring_sat - core_sat
    if brass_hue_frac < 0.45 or ring_sat < 38.0 or sat_delta < 16.0:
        return 0.0
    if core_val < 60.0 or ring_val < 60.0:
        return 0.0
    if core_sat > 115.0:
        return 0.0

    # Rim must separate cleanly from background (different intensity or color from surrounding desk)
    rim_diff_g = abs(float(np.median(patch_g[ring_m])) - float(np.median(patch_g[out_m])))
    rim_diff_h = min(abs(float(np.median(h_ring)) - float(np.median(h_out))), 180.0 - abs(float(np.median(h_ring)) - float(np.median(h_out))))
    rim_diff_s = abs(ring_sat - float(np.median(s_out)))
    bg_sep = max(rim_diff_g / 35.0, rim_diff_h / 18.0, rim_diff_s / 45.0)
    if bg_sep < 0.45:
        return 0.0

    # Inner-ring boundary gradient (metallic transition between core and brass ring)
    trans_m = (rr >= 0.54) & (rr <= 0.68)
    s_std_ring = float(np.std(s_ring))
    uniformity = max(0.0, 1.0 - s_std_ring / 95.0)

    s_brass = min(1.0, brass_hue_frac / 0.85)
    s_bimetal = min(1.0, sat_delta / 65.0)
    s_silver = max(0.0, 1.0 - core_sat / 110.0)
    s_sep = min(1.0, bg_sep / 1.2)
    score = 0.34 * s_brass + 0.30 * s_bimetal + 0.16 * s_silver + 0.12 * s_sep + 0.08 * uniformity
    if trans_m.sum() > 8 and abs(core_val - ring_val) < 120:
        score = min(1.0, score + 0.04)
    return float(np.clip(score, 0.0, 1.0))


def detect_1tl_coin(rgb: np.ndarray) -> Optional[ScaleDetection]:
    """Detect a Turkish 1 TL bi-metal coin (26.15 mm) with perspective ellipse fitting."""
    h, w = rgb.shape[:2]
    min_dim = float(min(h, w))
    min_diam = max(24.0, 0.032 * min_dim)
    max_diam = min(0.32 * min_dim, 0.45 * max(h, w))

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)

    candidates: List[Tuple[float, float, float, float, float, float]] = []  # (cx, cy, major, minor, angle_deg, geom_q)

    # 1. Contour-based ellipse fitting (handles tilted coins up to ~62 deg seamlessly!)
    for lo, hi in ((35, 110), (60, 175)):
        edges = cv2.Canny(blur, lo, hi)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            if len(cnt) < 20:
                continue
            area = cv2.contourArea(cnt)
            if area < 0.25 * math.pi * (min_diam * 0.8) ** 2:
                continue
            try:
                (cx, cy), (d1, d2), ang = cv2.fitEllipse(cnt)
            except cv2.error:
                continue
            major = float(max(d1, d2))
            minor = float(min(d1, d2))
            if not (min_diam <= major <= max_diam) or minor < 14.0:
                continue
            if (minor / major) < 0.42:
                continue
            ell_area = 0.25 * math.pi * major * minor
            fill_ratio = area / max(ell_area, 1.0)
            if not (0.72 <= fill_ratio <= 1.28):
                continue
            # Ensure angle corresponds to major axis along X
            maj_ang = float(ang + 90.0) if d2 > d1 else float(ang)
            geom_q = max(0.0, 1.0 - abs(1.0 - fill_ratio) * 2.5)
            candidates.append((float(cx), float(cy), major, minor, maj_ang % 180.0, geom_q))

    # 2. Multi-scale HoughCircles fallback for near-circular coins on noisy desks
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(24.0, min_diam * 0.8),
        param1=110,
        param2=32,
        minRadius=int(min_diam * 0.45),
        maxRadius=int(max_diam * 0.55),
    )
    if circles is not None:
        for cx, cy, rad in circles[0][:25]:
            d = float(rad) * 2.0
            if min_diam <= d <= max_diam:
                candidates.append((float(cx), float(cy), d, d, 0.0, 0.85))

    best_score = 0.0
    best_cand = None
    for cx, cy, major, minor, maj_ang, geom_q in candidates:
        sc = _score_1tl_bimetal_ellipse(hsv, gray, cx, cy, major, minor, maj_ang)
        if sc <= 0.0:
            continue
        total = sc * (0.78 + 0.22 * geom_q)
        if total > best_score:
            best_score = total
            best_cand = (cx, cy, major, minor, maj_ang, total)

    if best_cand is None or best_score < 0.52:
        return None

    cx, cy, major, minor, maj_ang, conf = best_cand
    mm_per_px = COIN_1TL_DIAMETER_MM / major
    tilt_deg = math.degrees(math.acos(float(np.clip(minor / major, 0.0, 1.0))))
    poly = _ellipse_polygon(cx, cy, major, minor, maj_ang)
    H = _coin_affine_px_to_mm(cx, cy, major, minor, maj_ang)

    return ScaleDetection(
        detected=True,
        ref_type="coin_1tl",
        label=f"1 TL Madeni Para ({COIN_1TL_DIAMETER_MM:.2f} mm)",
        mm_per_px=mm_per_px,
        tilt_deg=tilt_deg,
        confidence=conf,
        center_xy=(cx, cy),
        polygon_xy=poly,
        ellipse=((cx, cy), (major, minor), maj_ang),
        homography_px_to_mm=H,
    )


def _fit_quad_from_contour(cnt: np.ndarray) -> Optional[np.ndarray]:
    """Fit a crisp 4-corner convex quad (handling rounded credit-card corners cleanly)."""
    peri = cv2.arcLength(cnt, True)
    if peri < 80:
        return None
    for eps_mul in (0.02, 0.03, 0.04, 0.055):
        approx = cv2.approxPolyDP(cnt, eps_mul * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)

    # Rounded-corner credit card fallback: minimum-area bounding rectangle if contour fills >= 90% of it
    rect = cv2.minAreaRect(cnt)
    rw, rh = rect[1]
    if rw < 20 or rh < 20:
        return None
    box_area = rw * rh
    cnt_area = cv2.contourArea(cnt)
    if cnt_area / max(box_area, 1.0) >= 0.89:
        return cv2.boxPoints(rect).astype(np.float32)
    return None


def detect_credit_card(rgb: np.ndarray) -> Optional[ScaleDetection]:
    """
    Detect an ISO/IEC 7810 ID-1 credit/bank/ID card (85.60 x 53.98 mm, aspect 1.5858)
    and compute its exact projective pixel-to-mm homography!
    """
    h, w = rgb.shape[:2]
    img_area = float(h * w)
    min_area = img_area * 0.012
    max_area = img_area * 0.44

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (5, 5), 1.0)

    # Combine luminance & color-channel edges so white/gold/dark cards pop on any desk
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    edge_maps = [
        cv2.Canny(blur, 30, 100),
        cv2.Canny(blur, 55, 165),
        cv2.Canny(cv2.GaussianBlur(lab[:, :, 1], (5, 5), 1.0), 25, 85),
        cv2.Canny(cv2.GaussianBlur(lab[:, :, 2], (5, 5), 1.0), 25, 85),
    ]
    k3 = np.ones((3, 3), np.uint8)
    edge_union = np.zeros_like(gray)
    for em in edge_maps:
        edge_union = cv2.bitwise_or(edge_union, em)

    best_score = 0.0
    best_quad: Optional[np.ndarray] = None
    best_meta: Optional[Tuple[float, float, float]] = None

    for em in (edge_maps[0], edge_maps[1], edge_union):
        closed = cv2.morphologyEx(em, cv2.MORPH_CLOSE, k3, iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue
            quad = _fit_quad_from_contour(cnt)
            if quad is None:
                continue
            quad = _order_quad_corners(quad)
            q_area = float(cv2.contourArea(quad))
            if not (min_area <= q_area <= max_area):
                continue
            fill = area / max(q_area, 1.0)
            if not (0.84 <= fill <= 1.16):
                continue

            # Edge lengths (top, right, bottom, left)
            e_top = float(np.linalg.norm(quad[1] - quad[0]))
            e_right = float(np.linalg.norm(quad[2] - quad[1]))
            e_bot = float(np.linalg.norm(quad[3] - quad[2]))
            e_left = float(np.linalg.norm(quad[0] - quad[3]))
            if min(e_top, e_right, e_bot, e_left) < 30.0:
                continue

            # Opposite edges shouldn't diverge wildly under realistic camera perspective
            par_w = min(e_top, e_bot) / max(e_top, e_bot)
            par_h = min(e_right, e_left) / max(e_right, e_left)
            if par_w < 0.70 or par_h < 0.70:
                continue

            # Corner interior angles must be plausible projected right angles (52..128 deg)
            angles_ok = True
            angle_dev_sum = 0.0
            for i in range(4):
                p_prev = quad[(i - 1) % 4]
                p_cur = quad[i]
                p_next = quad[(i + 1) % 4]
                v1 = p_prev - p_cur
                v2 = p_next - p_cur
                cos_a = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6))
                ang = math.degrees(math.acos(float(np.clip(cos_a, -1.0, 1.0))))
                if not (52.0 <= ang <= 128.0):
                    angles_ok = False
                    break
                angle_dev_sum += abs(ang - 90.0)
            if not angles_ok:
                continue

            avg_w = 0.5 * (e_top + e_bot)
            avg_h = 0.5 * (e_right + e_left)
            aspect = avg_w / max(avg_h, 1.0)
            # ISO credit card aspect is 1.5858; allow small perspective shift [1.34..1.84]
            if not (1.34 <= aspect <= 1.84):
                continue

            # Verify strong edge support along all 4 sides of the quad
            side_hits = 0.0
            for i in range(4):
                p0, p1 = quad[i], quad[(i + 1) % 4]
                ts = np.linspace(0.1, 0.9, 24)
                xs = np.clip(np.round(p0[0] + (p1[0] - p0[0]) * ts).astype(int), 1, w - 2)
                ys = np.clip(np.round(p0[1] + (p1[1] - p0[1]) * ts).astype(int), 1, h - 2)
                # 3x3 neighborhood edge presence
                hit = 0
                for x_i, y_i in zip(xs, ys):
                    if np.any(edge_union[y_i - 1 : y_i + 2, x_i - 1 : x_i + 2] > 0):
                        hit += 1
                side_hits += hit / 24.0
            edge_support = side_hits / 4.0
            if edge_support < 0.62:
                continue

            aspect_err = abs(aspect - CARD_ASPECT) / CARD_ASPECT
            s_aspect = max(0.0, 1.0 - aspect_err / 0.16)
            s_fill = max(0.0, 1.0 - abs(1.0 - fill) / 0.18)
            s_par = 0.5 * (par_w + par_h)
            s_ang = max(0.0, 1.0 - (angle_dev_sum / 4.0) / 38.0)
            score = 0.42 * s_aspect + 0.24 * edge_support + 0.14 * s_fill + 0.12 * s_par + 0.08 * s_ang
            if score > best_score:
                best_score = score
                best_quad = quad
                tilt_est = min(55.0, (1.0 - min(par_w, par_h)) * 120.0 + (angle_dev_sum / 4.0) * 0.7)
                mm_px = 0.5 * ((CARD_WIDTH_MM / avg_w) + (CARD_HEIGHT_MM / avg_h))
                best_meta = (mm_px, tilt_est, score)

    if best_quad is None or best_meta is None or best_score < 0.58:
        return None

    mm_per_px, tilt_deg, conf = best_meta
    dst_mm = np.array(
        [[0.0, 0.0], [CARD_WIDTH_MM, 0.0], [CARD_WIDTH_MM, CARD_HEIGHT_MM], [0.0, CARD_HEIGHT_MM]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(best_quad.astype(np.float32), dst_mm).astype(np.float64)
    center = best_quad.mean(axis=0)

    return ScaleDetection(
        detected=True,
        ref_type="credit_card",
        label=f"Kredi Kartı ({CARD_WIDTH_MM:.1f} × {CARD_HEIGHT_MM:.1f} mm)",
        mm_per_px=mm_per_px,
        tilt_deg=tilt_deg,
        confidence=conf,
        center_xy=(float(center[0]), float(center[1])),
        polygon_xy=best_quad.tolist(),
        ellipse=None,
        homography_px_to_mm=H,
    )


def detect_scale_reference(rgb: np.ndarray, ref_type: str = "auto") -> Optional[ScaleDetection]:
    """
    Detect metric reference object in an RGB image.
    ref_type: "none" | "auto" | "coin_1tl" | "credit_card"
    """
    rt = (ref_type or "none").strip().lower()
    if rt == "none":
        return None
    if rt == "coin_1tl":
        return detect_1tl_coin(rgb)
    if rt == "credit_card":
        return detect_credit_card(rgb)
    if rt == "auto":
        # Prefer credit card when present (higher projective accuracy), else 1 TL bi-metal coin
        card = detect_credit_card(rgb)
        coin = detect_1tl_coin(rgb)
        if card and coin:
            return card if card.confidence >= (coin.confidence - 0.08) else coin
        return card or coin
    return None


def build_reference_exclusion_mask(shape_hw: Tuple[int, int], det: ScaleDetection, margin_px: int = 8) -> np.ndarray:
    """Return boolean mask covering the detected reference object (plus a safety margin)."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if det.ellipse is not None:
        (cx, cy), (maj, mn), ang = det.ellipse
        axes = (max(1, int(round(0.5 * maj)) + margin_px), max(1, int(round(0.5 * mn)) + margin_px))
        cv2.ellipse(mask, (int(round(cx)), int(round(cy))), axes, float(ang), 0, 360, 255, -1)
    elif det.polygon_xy and len(det.polygon_xy) >= 3:
        pts = np.round(np.asarray(det.polygon_xy, dtype=np.float32)).astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 255)
        if margin_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_px * 2 + 1, margin_px * 2 + 1))
            mask = cv2.dilate(mask, k, iterations=1)
    return mask > 0


def estimate_object_size_mm(
    fg_mask: np.ndarray,
    det: ScaleDetection,
) -> Tuple[Optional[float], np.ndarray]:
    """
    Remove the detected reference (1 TL coin / credit card) from the foreground mask,
    keep the main scanned object, and compute its true metric max extent in millimeters
    using the reference's projective/affine desk-plane homography!
    Returns (estimated_max_mm | None, clean_object_mask_bool).
    """
    h, w = fg_mask.shape[:2]
    excl = build_reference_exclusion_mask((h, w), det, margin_px=7)
    clean_u8 = ((fg_mask.astype(bool) & (~excl)).astype(np.uint8)) * 255

    # Remove tiny residual slivers left at boundary and keep the primary scanned object component
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_u8 = cv2.morphologyEx(clean_u8, cv2.MORPH_OPEN, k3)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(clean_u8, connectivity=8)
    if n_lbl <= 1:
        return None, np.zeros((h, w), dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_lbl = int(np.argmax(areas)) + 1
    if stats[best_lbl, cv2.CC_STAT_AREA] < 120:
        return None, np.zeros((h, w), dtype=bool)

    obj_mask = (labels == best_lbl)
    contours, _ = cv2.findContours((obj_mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, obj_mask
    main_cnt = max(contours, key=cv2.contourArea)

    # Pixel-space fallback max dimension
    rect_px = cv2.minAreaRect(main_cnt)
    px_max = float(max(rect_px[1][0], rect_px[1][1]))
    fallback_mm = px_max * det.mm_per_px

    # Projective / tilt-compensated desk-plane mm measurement
    # Use full projective H near the card, or exact local affine Jacobian at the card center
    # when extrapolating far from the card (prevents projective horizon blow-up from ±2px corner noise!).
    est_mm = fallback_mm
    if det.homography_px_to_mm is not None:
        H = det.homography_px_to_mm.astype(np.float64)
        pts = main_cnt.reshape(-1, 2).astype(np.float64)
        try:
            w_denom = H[2, 0] * pts[:, 0] + H[2, 1] * pts[:, 1] + H[2, 2]
            use_projective = bool(np.all(w_denom > 0.72) and np.all(w_denom < 1.38))
            if use_projective:
                pts_mm = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
            else:
                # Local affine Jacobian J = d(H(p))/dp evaluated at the reference center
                cx0, cy0 = det.center_xy
                denom0 = H[2, 0] * cx0 + H[2, 1] * cy0 + H[2, 2]
                u0 = (H[0, 0] * cx0 + H[0, 1] * cy0 + H[0, 2]) / denom0
                v0 = (H[1, 0] * cx0 + H[1, 1] * cy0 + H[1, 2]) / denom0
                J = np.array(
                    [
                        [(H[0, 0] - u0 * H[2, 0]) / denom0, (H[0, 1] - u0 * H[2, 1]) / denom0],
                        [(H[1, 0] - v0 * H[2, 0]) / denom0, (H[1, 1] - v0 * H[2, 1]) / denom0],
                    ],
                    dtype=np.float64,
                )
                pts_mm = (pts - np.array([cx0, cy0])) @ J.T
            if np.all(np.isfinite(pts_mm)):
                rect_mm = cv2.minAreaRect(pts_mm.astype(np.float32))
                hom_max = float(max(rect_mm[1][0], rect_mm[1][1]))
                if 0.55 * fallback_mm <= hom_max <= 1.85 * fallback_mm and 8.0 <= hom_max <= 1500.0:
                    est_mm = hom_max
        except cv2.error:
            pass

    est_mm = float(np.clip(est_mm, 12.0, 1200.0))
    return est_mm, obj_mask


def erase_reference_from_rgb(
    rgb: np.ndarray,
    det: ScaleDetection,
    bg_color: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Inpaint/replace the reference object region cleanly so it never appears as an artifact in 3D reconstruction."""
    excl_u8 = build_reference_exclusion_mask(rgb.shape[:2], det, margin_px=6).astype(np.uint8) * 255
    if not np.any(excl_u8):
        return rgb
    if bg_color is not None:
        out = rgb.copy()
        out[excl_u8 > 0] = np.array(bg_color, dtype=np.uint8)
        return out
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    inpainted = cv2.inpaint(bgr, excl_u8, 7, cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
