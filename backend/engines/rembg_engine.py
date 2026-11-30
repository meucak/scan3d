"""Local ONNX AI Foreground Segmentation (U2NetP / Silueta / BRIA RMBG-1.4)."""
from __future__ import annotations

import ctypes
import gc
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional, Tuple
import cv2
import numpy as np
from PIL import Image


def _trim_os_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class RembgSegmenter:
    """Thread-safe lazy singleton for local ONNX neural background removal with idle RAM release."""

    _instances: dict[str, "RembgSegmenter"] = {}
    _lock = threading.Lock()
    IDLE_UNLOAD_SEC = float(os.environ.get("SCAN3D_MODEL_IDLE_SEC", "300"))

    MODEL_FILES = {
        "fast": ("u2netp.onnx", 320, "imagenet"),
        "balanced": ("silueta.onnx", 320, "imagenet"),
        "hq": ("rmbg14_q.onnx", 1024, "rmbg"),
    }

    def __init__(self, quality: str = "fast"):
        self.quality = quality if quality in self.MODEL_FILES else "fast"
        fname, self.input_size, self.norm_mode = self.MODEL_FILES[self.quality]
        self.model_path = self._resolve(fname)
        self._sess: Optional[Any] = None
        self._input_name = "input.1"
        self._run_lock = threading.Lock()
        self._last_used = 0.0
        self._reaper_started = False

    @classmethod
    def get_instance(cls, quality: str = "fast") -> "RembgSegmenter":
        q = quality if quality in cls.MODEL_FILES else "fast"
        with cls._lock:
            if q not in cls._instances:
                cls._instances[q] = cls(q)
            return cls._instances[q]

    @staticmethod
    def _resolve(filename: str) -> Path:
        candidates = []
        env_dir = os.environ.get("MODELS_DIR")
        if env_dir:
            candidates.append(Path(env_dir) / filename)
        candidates.extend([
            Path("/app/models") / filename,
            Path("/home/kasa/apps/scan3d/models") / filename,
            Path(__file__).resolve().parents[2] / "models" / filename,
        ])
        for p in candidates:
            if p.exists() and p.stat().st_size > 500_000:
                return p
        return candidates[0]

    @property
    def available(self) -> bool:
        return self.model_path.exists() and self.model_path.stat().st_size > 500_000

    def _start_reaper(self) -> None:
        if self._reaper_started:
            return
        self._reaper_started = True

        def _loop() -> None:
            while True:
                time.sleep(45.0)
                with self._run_lock:
                    if self._sess is not None and (time.time() - self._last_used) > self.IDLE_UNLOAD_SEC:
                        self._sess = None
                        _trim_os_memory()

        threading.Thread(target=_loop, name=f"rembg-reaper-{self.quality}", daemon=True).start()

    def _ensure_session(self) -> Any:
        if self._sess is not None:
            self._last_used = time.time()
            return self._sess
        if not self.available:
            raise FileNotFoundError(f"Segmentation model not found: {self.model_path}")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(os.environ.get("ORT_THREADS", "3")))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = sess.get_inputs()[0].name
        self._sess = sess
        self._last_used = time.time()
        self._start_reaper()
        return sess

    def predict_alpha(self, rgb: np.ndarray) -> np.ndarray:
        """Predict smooth foreground alpha matte in [0, 1] matching rgb (H, W)."""
        h0, w0 = rgb.shape[:2]
        sz = self.input_size
        resized = cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_AREA)
        x = resized.astype(np.float32) * (1.0 / 255.0)
        if self.norm_mode == "rmbg":
            x = x - 0.5
        else:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = (x - mean) / std
        tensor = np.expand_dims(np.transpose(x, (2, 0, 1)), axis=0).astype(np.float32)

        with self._run_lock:
            sess = self._ensure_session()
            out = sess.run(None, {self._input_name: tensor})[0]

        pred = np.squeeze(out).astype(np.float32)
        pmin, pmax = float(pred.min()), float(pred.max())
        if pmax > pmin + 1e-6:
            pred = (pred - pmin) / (pmax - pmin)
        else:
            pred = np.zeros_like(pred)
        alpha = cv2.resize(pred, (w0, h0), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0)


def _suppress_specular_ground_halo(rgb: np.ndarray, mask: np.ndarray, alpha: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reduce glossy-table reflections & glare fringes attached to the bottom edge of the segmented object.
    Samples corner border color as desk background and trims low-alpha high-glare / desk-colored halos,
    then retains the largest coherent object component.
    """
    h, w = mask.shape[:2]
    ys, xs = np.where(mask)
    if len(ys) < 64:
        return mask, alpha

    y_min, y_max = int(ys.min()), int(ys.max())
    obj_h = max(1, y_max - y_min)
    lower_band = np.zeros_like(mask)
    lower_band[y_min + int(0.68 * obj_h) : y_max + 1, :] = True

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Estimate desk background Lab color from the non-object border ring
    bg_m = ~mask
    if int(bg_m.sum()) > 100:
        bg_lab = np.median(lab[bg_m], axis=0)
        delta_e = np.linalg.norm(lab - bg_lab.reshape(1, 1, 3), axis=2)
    else:
        delta_e = np.full((h, w), 99.0, dtype=np.float32)

    # Trim specular mirror reflection (bright low-saturation glare) or desk-matching soft halo in lower 32%
    glare_halo = lower_band & (alpha < 0.72) & (hsv[:, :, 2] > 218) & (hsv[:, :, 1] < 42)
    desk_bleed = lower_band & (alpha < 0.62) & (delta_e < 15.5)

    clean = mask & (~glare_halo) & (~desk_bleed)
    clean_a = alpha.copy()
    clean_a[glare_halo | desk_bleed] = 0.0

    # Keep the largest connected foreground component (drops stray background bottles / cables / glints)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((clean.astype(np.uint8) * 255), connectivity=8)
    if n_lbl > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best = int(np.argmax(areas)) + 1
        if areas[best - 1] >= 0.55 * float(np.sum(areas)):
            clean = labels == best
            clean_a = np.where(clean, clean_a, 0.0)
    return clean, clean_a


def segment_foreground_mask(
    rgb: np.ndarray,
    quality: str = "hq",
    threshold: float = 0.42,
    suppress_glare: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (binary_bool_mask, float_alpha_0_1) using best available local ONNX segmenter (BRIA RMBG-1.4 preferred)."""
    order = (quality, "hq", "balanced", "fast") if quality != "fast" else ("fast", "balanced", "hq")
    for q in order:
        seg = RembgSegmenter.get_instance(q)
        if seg.available:
            alpha = seg.predict_alpha(rgb)
            mask = alpha >= threshold
            # Clean tiny dust specs
            m_u8 = (mask.astype(np.uint8) * 255)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k)
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k)
            m_bool = m_u8 > 0
            if suppress_glare:
                m_bool, alpha = _suppress_specular_ground_halo(rgb, m_bool, alpha)
            return m_bool, alpha
    raise FileNotFoundError("No local ONNX segmentation model available")


def prepare_isolated_object_image(
    rgb: np.ndarray,
    foreground_ratio: float = 0.85,
    bg_color: Tuple[int, int, int] = (127, 127, 127),
    out_size: int = 512,
    seg_quality: str = "hq",
    exclude_mask: Optional[np.ndarray] = None,
    suppress_glare: bool = True,
) -> Tuple[Image.Image, np.ndarray]:
    """
    Remove background with local AI segmenter (BRIA RMBG-1.4 1024px / Silueta / U2NetP),
    optionally exclude reference objects (1 TL coin / credit card), suppress glossy-desk reflections,
    crop tightly to object, and center with padding on neutral background.
    Returns (PIL_RGB_Image, alpha_float32_HW).
    """
    mask, alpha = segment_foreground_mask(rgb, quality=seg_quality, threshold=0.38, suppress_glare=suppress_glare)
    if exclude_mask is not None and exclude_mask.shape == mask.shape:
        mask = mask & (~exclude_mask.astype(bool))
        alpha = np.where(exclude_mask.astype(bool), 0.0, alpha)
        # Keep main object after excluding reference coin/card
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((mask.astype(np.uint8) * 255), connectivity=8)
        if n_lbl > 2:
            best = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
            mask = labels == best
            alpha = np.where(mask, alpha, 0.0)

    ys, xs = np.where(mask)
    if len(ys) < 32:
        # Fallback: full image centered
        pil = Image.fromarray(rgb, mode="RGB").resize((out_size, out_size), Image.Resampling.LANCZOS)
        return pil, np.ones(rgb.shape[:2], dtype=np.float32)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = rgb[y0:y1, x0:x1].astype(np.float32)
    crop_a = np.clip((alpha[y0:y1, x0:x1] - 0.15) / 0.70, 0.0, 1.0)[..., None]

    # Composite cleanly onto neutral bg_color (TripoSR default is mid-gray 127,127,127)
    bg = np.array(bg_color, dtype=np.float32).reshape(1, 1, 3)
    comp = np.clip(crop_rgb * crop_a + bg * (1.0 - crop_a), 0, 255).astype(np.uint8)

    ch, cw = comp.shape[:2]
    side = max(ch, cw)
    pad_side = int(round(side / max(0.5, min(0.95, foreground_ratio))))
    canvas = np.full((pad_side, pad_side, 3), bg_color, dtype=np.uint8)
    oy = (pad_side - ch) // 2
    ox = (pad_side - cw) // 2
    canvas[oy : oy + ch, ox : ox + cw] = comp
    pil = Image.fromarray(canvas, mode="RGB").resize((out_size, out_size), Image.Resampling.LANCZOS)
    return pil, alpha
