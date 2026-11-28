"""TDD tests for 1 TL coin (26.15 mm) & ISO Credit Card (85.60 x 53.98 mm) metric scaling."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _make_coin_scene(tilt_deg: float = 0.0, px_per_mm: float = 3.0):
    """Render a realistic dark matte desk with a 150x75mm yellow multimeter and a 26.15mm bi-metal 1 TL coin."""
    h, w = 900, 1200
    rgb = np.full((h, w, 3), (38, 108, 132), dtype=np.uint8)  # Blue silicone mat
    # Subtle mat texture
    rng = np.random.default_rng(42)
    noise = rng.integers(-4, 5, size=(h, w, 3), dtype=np.int16)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cos_t = math.cos(math.radians(tilt_deg))

    # Yellow Fluke-like multimeter body: 150 mm tall x 75 mm wide
    obj_w = int(round(75.0 * px_per_mm))
    obj_h = int(round(150.0 * px_per_mm * cos_t))
    ox0, oy0 = 260, (h - obj_h) // 2
    cv2.rectangle(rgb, (ox0, oy0), (ox0 + obj_w, oy0 + obj_h), (235, 178, 32), -1)
    cv2.rectangle(rgb, (ox0 + 18, oy0 + 24), (ox0 + obj_w - 18, oy0 + int(obj_h * 0.32)), (165, 172, 160), -1)
    cv2.circle(rgb, (ox0 + obj_w // 2, oy0 + int(obj_h * 0.62)), obj_w // 4, (52, 55, 62), -1)

    # Bi-metal 1 TL coin: outer brass ring 26.15 mm diameter, inner silver core ~16.5 mm
    cx, cy = 820, 480
    rx = int(round(0.5 * 26.15 * px_per_mm))
    ry = max(8, int(round(rx * cos_t)))
    inner_rx = int(round(0.5 * 16.5 * px_per_mm))
    inner_ry = max(5, int(round(inner_rx * cos_t)))
    cv2.ellipse(rgb, (cx, cy), (rx, ry), 0, 0, 360, (206, 172, 74), -1, cv2.LINE_AA)   # Brass ring (RGB)
    cv2.ellipse(rgb, (cx, cy), (inner_rx, inner_ry), 0, 0, 360, (198, 202, 206), -1, cv2.LINE_AA)  # Silver core
    cv2.ellipse(rgb, (cx, cy), (rx, ry), 0, 0, 360, (125, 102, 42), 2, cv2.LINE_AA)

    # Build ground-truth object+coin foreground mask
    fg = np.zeros((h, w), dtype=bool)
    fg[oy0 : oy0 + obj_h, ox0 : ox0 + obj_w] = True
    cv2.ellipse(fg.view(np.uint8), (cx, cy), (rx + 2, ry + 2), 0, 0, 360, 1, -1)
    return rgb, fg, (cx, cy)


def _make_card_scene(perspective: bool = False, px_per_mm: float = 3.0):
    """Render a matte desk with a 180x85mm yellow multimeter and an ISO 85.60x53.98mm credit card."""
    h, w = 960, 1280
    rgb = np.full((h, w, 3), (36, 98, 124), dtype=np.uint8)

    # Object: 180 mm x 85 mm
    obj_w = int(round(85.0 * px_per_mm))
    obj_h = int(round(180.0 * px_per_mm))
    ox0, oy0 = 260, 200
    cv2.rectangle(rgb, (ox0, oy0), (ox0 + obj_w, oy0 + obj_h), (232, 174, 30), -1)
    cv2.rectangle(rgb, (ox0 + 20, oy0 + 30), (ox0 + obj_w - 20, oy0 + 160), (62, 66, 72), -1)

    # ISO Credit Card: 85.60 x 53.98 mm (white/silver card with gold EMV chip)
    cw = 85.60 * px_per_mm
    ch = 53.98 * px_per_mm
    x0, y0 = 660.0, 400.0
    pts = np.array(
        [[x0, y0], [x0 + cw, y0], [x0 + cw, y0 + ch], [x0, y0 + ch]],
        dtype=np.float32,
    )
    cv2.fillConvexPoly(rgb, np.round(pts).astype(np.int32), (242, 244, 248), cv2.LINE_AA)
    cv2.polylines(rgb, [np.round(pts).astype(np.int32)], True, (180, 184, 192), 2, cv2.LINE_AA)
    chip_c = np.mean(pts, axis=0).astype(int)
    cv2.rectangle(rgb, (chip_c[0] - 75, chip_c[1] - 18), (chip_c[0] - 35, chip_c[1] + 14), (218, 180, 68), -1)

    fg_u8 = np.zeros((h, w), dtype=np.uint8)
    fg_u8[oy0 : oy0 + obj_h, ox0 : ox0 + obj_w] = 255
    cv2.fillConvexPoly(fg_u8, np.round(pts).astype(np.int32), 255)

    if perspective:
        # Apply a physically consistent 22-deg camera projective warp to the ENTIRE desk (both multimeter AND card!)
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        dst = np.array([[110, 85], [w - 110, 85], [w - 20, h - 35], [20, h - 35]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        rgb = cv2.warpPerspective(rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(36, 98, 124))
        fg_u8 = cv2.warpPerspective(fg_u8, M, (w, h), flags=cv2.INTER_NEAREST)

    return rgb, fg_u8 > 127


def test_detect_1tl_coin_flat_and_tilted() -> None:
    from backend.engines.scale_reference import detect_scale_reference, estimate_object_size_mm

    for tilt in (0.0, 28.0):
        rgb, fg, (cx, cy) = _make_coin_scene(tilt_deg=tilt, px_per_mm=3.2)
        det = detect_scale_reference(rgb, ref_type="coin_1tl")
        _assert(det is not None and det.detected, f"1 TL coin not detected at tilt={tilt}°")
        _assert(det.ref_type == "coin_1tl", f"Wrong ref_type: {det.ref_type}")
        _assert(abs(det.center_xy[0] - cx) < 12 and abs(det.center_xy[1] - cy) < 12, f"Wrong coin center: {det.center_xy}")
        expected_mm_per_px = 1.0 / 3.2
        rel_err = abs(det.mm_per_px - expected_mm_per_px) / expected_mm_per_px
        _assert(rel_err < 0.08, f"1 TL mm_per_px error too high at tilt={tilt}°: {det.mm_per_px:.4f} vs {expected_mm_per_px:.4f}")

        est_mm, clean_mask = estimate_object_size_mm(fg, det)
        _assert(est_mm is not None and 136.0 <= est_mm <= 164.0, f"Expected ~150mm object at tilt={tilt}°, got {est_mm}")
        # Coin must be removed from clean_mask!
        _assert(not clean_mask[cy, cx], "1 TL coin was NOT erased from clean object mask!")
        print(f"[PASS] 1 TL coin (tilt={tilt}°): mm/px={det.mm_per_px:.4f}, est_obj={est_mm:.1f}mm, coin masked out")


def test_detect_credit_card_flat_and_perspective() -> None:
    from backend.engines.scale_reference import detect_scale_reference, estimate_object_size_mm

    for persp in (False, True):
        rgb, fg = _make_card_scene(perspective=persp, px_per_mm=3.0)
        det = detect_scale_reference(rgb, ref_type="credit_card")
        _assert(det is not None and det.detected, f"Credit card not detected (persp={persp})")
        _assert(det.ref_type == "credit_card", f"Wrong ref_type: {det.ref_type}")
        est_mm, clean_mask = estimate_object_size_mm(fg, det)
        _assert(est_mm is not None and 164.0 <= est_mm <= 198.0, f"Expected ~180mm object (persp={persp}), got {est_mm}")
        # Card center must be erased from clean object mask
        ccx, ccy = int(round(det.center_xy[0])), int(round(det.center_xy[1]))
        _assert(not clean_mask[ccy, ccx], "Credit card was NOT erased from clean object mask!")
        print(f"[PASS] Credit card (persp={persp}): mm/px={det.mm_per_px:.4f}, est_obj={est_mm:.1f}mm, card masked out")

    # Auto mode must find credit card on card scene and coin on coin scene
    rgb_c, _ = _make_card_scene(perspective=False, px_per_mm=3.0)
    det_auto_card = detect_scale_reference(rgb_c, ref_type="auto")
    _assert(det_auto_card is not None and det_auto_card.ref_type == "credit_card", "Auto mode failed on credit card")

    rgb_coin, _, _ = _make_coin_scene(tilt_deg=15.0, px_per_mm=3.0)
    det_auto_coin = detect_scale_reference(rgb_coin, ref_type="auto")
    _assert(det_auto_coin is not None and det_auto_coin.ref_type == "coin_1tl", "Auto mode failed on 1 TL coin")
    print("[PASS] Auto mode detects both credit card & 1 TL coin cleanly")


def test_no_false_positive_on_plain_background() -> None:
    from backend.engines.scale_reference import detect_scale_reference

    blank = np.full((600, 800, 3), (45, 90, 110), dtype=np.uint8)
    det = detect_scale_reference(blank, ref_type="auto")
    _assert(det is None or not det.detected, f"False positive on blank desk: {det}")
    print("[PASS] Zero false positives on blank desk")


if __name__ == "__main__":
    test_detect_1tl_coin_flat_and_tilted()
    test_detect_credit_card_flat_and_perspective()
    test_no_false_positive_on_plain_background()
    print("\nALL SCALE REFERENCE (1 TL + CREDIT CARD) TESTS PASSED!")
