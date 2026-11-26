"""Local ONNX AI Foreground Segmentation (U2NetP / Silueta / BRIA RMBG-1.4)."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


class RembgSegmenter:
    """Thread-safe lazy singleton for local ONNX neural background removal."""

    _instances: dict[str, "RembgSegmenter"] = {}
    _lock = threading.Lock()

    MODEL_FILES = {
        "fast": ("u2netp.onnx", 320, "imagenet"),
        "balanced": ("silueta.onnx", 320, "imagenet"),
        "hq": ("rmbg14_q.onnx", 1024, "rmbg"),
    }

    def __init__(self, quality: str = "fast"):
        self.quality = quality if quality in self.MODEL_FILES else "fast"
        fname, self.input_size, self.norm_mode = self.MODEL_FILES[self.quality]
        self.model_path = self._resolve(fname)
        self._sess: Optional[ort.InferenceSession] = None
        self._input_name = "input.1"
        self._run_lock = threading.Lock()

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

    def _ensure_session(self) -> ort.InferenceSession:
        if self._sess is not None:
            return self._sess
        if not self.available:
            raise FileNotFoundError(f"Segmentation model not found: {self.model_path}")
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


def segment_foreground_mask(rgb: np.ndarray, quality: str = "fast", threshold: float = 0.42) -> Tuple[np.ndarray, np.ndarray]:
    """Return (binary_bool_mask, float_alpha_0_1) using best available local ONNX segmenter."""
    for q in (quality, "fast", "balanced", "hq"):
        seg = RembgSegmenter.get_instance(q)
        if seg.available:
            alpha = seg.predict_alpha(rgb)
            mask = alpha >= threshold
            # Clean tiny dust specs
            m_u8 = (mask.astype(np.uint8) * 255)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k)
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k)
            return m_u8 > 0, alpha
    raise FileNotFoundError("No local ONNX segmentation model available")


def prepare_isolated_object_image(
    rgb: np.ndarray,
    foreground_ratio: float = 0.85,
    bg_color: Tuple[int, int, int] = (127, 127, 127),
    out_size: int = 512,
    seg_quality: str = "fast",
) -> Tuple[Image.Image, np.ndarray]:
    """
    Remove background with local AI segmenter, crop tightly to object, center with padding
    on neutral background (exact preprocessing required by TripoSR / Hunyuan3D / TRELLIS).
    Returns (PIL_RGB_Image, alpha_float32_HW).
    """
    mask, alpha = segment_foreground_mask(rgb, quality=seg_quality, threshold=0.38)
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
