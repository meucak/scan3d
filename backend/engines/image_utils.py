"""Safe image decoding, EXIF orientation/focal-length parsing, and sharpness metrics."""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps, ExifTags

ALLOWED_MAGIC = (
    b"\xff\xd8\xff",       # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"RIFF",               # WebP (RIFF....WEBP)
    b"BM",                 # BMP
)


@dataclass
class DecodedFrame:
    bgr: np.ndarray            # (H, W, 3) uint8
    rgb: np.ndarray            # (H, W, 3) uint8
    width: int
    height: int
    focal_px: float            # Estimated focal length in pixels
    sharpness: float           # Resolution-normalized Laplacian variance
    angle_deg: Optional[float] = None  # Optional IMU heading hint from phone


def validate_image_magic(raw: bytes) -> bool:
    if len(raw) < 12:
        return False
    if raw[:4] == b"RIFF":
        return raw[8:12] == b"WEBP"
    return any(raw.startswith(sig) for sig in ALLOWED_MAGIC if sig != b"RIFF")


def _extract_focal_35mm(pil_img: Image.Image) -> Optional[float]:
    try:
        exif = pil_img.getexif()
        if not exif:
            return None
        # Tag 41989 = FocalLengthIn35mmFilm, 37386 = FocalLength
        ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        f35 = ifd.get(41989) or exif.get(41989)
        if f35 and float(f35) >= 12.0 and float(f35) <= 200.0:
            return float(f35)
    except Exception:
        pass
    return None


def compute_sharpness(bgr: np.ndarray) -> float:
    """Resolution-normalized Laplacian variance (higher = sharper)."""
    h, w = bgr.shape[:2]
    scale = 480.0 / max(h, w, 1)
    if scale < 1.0:
        small = cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_intrinsics(width: int, height: int, focal_px: Optional[float] = None) -> np.ndarray:
    """Build pinhole camera intrinsic matrix K."""
    f = float(focal_px) if (focal_px and focal_px > 50.0) else 0.85 * float(max(width, height))
    return np.array([
        [f, 0.0, 0.5 * width],
        [0.0, f, 0.5 * height],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def decode_image_bytes(
    raw: bytes,
    max_side: int = 1024,
    angle_deg: Optional[float] = None,
) -> DecodedFrame:
    """Decode JPEG/PNG/WebP bytes with EXIF transpose, focal extraction, and downscaling."""
    if not validate_image_magic(raw):
        raise ValueError("Unsupported or invalid image format (JPEG/PNG/WebP required)")

    pil = Image.open(io.BytesIO(raw))
    f35 = _extract_focal_35mm(pil)
    pil = ImageOps.exif_transpose(pil)
    if pil.mode != "RGB":
        pil = pil.convert("RGB")

    rgb = np.asarray(pil, dtype=np.uint8)
    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        raise ValueError("Image resolution too small (minimum 32x32)")

    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # 35mm full-frame sensor width = 36mm -> f_px = (f35 / 36.0) * max(w, h)
    focal_px = (f35 / 36.0) * float(max(w, h)) if f35 else 0.85 * float(max(w, h))
    sharp = compute_sharpness(bgr)

    return DecodedFrame(
        bgr=bgr,
        rgb=rgb,
        width=w,
        height=h,
        focal_px=focal_px,
        sharpness=sharp,
        angle_deg=angle_deg,
    )
