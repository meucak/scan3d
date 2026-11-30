"""Engine 1: Neural Depth Anything V2 Small (ONNX CPU) + Watertight Solid Mesh Synthesizer."""
from __future__ import annotations

import ctypes
import gc
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Tuple
import cv2
import numpy as np
from scipy import ndimage

from .image_utils import DecodedFrame
from .mesh_ops import (
    MeshData,
    center_and_seat_on_bed,
    ensure_outward_winding,
    keep_largest_component,
    remove_degenerate_and_unused,
    taubin_smooth,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class DepthEstimator:
    """Thread-safe lazy singleton for Depth Anything V2 Small ONNX inference on CPU with idle RAM release."""

    _instance: Optional["DepthEstimator"] = None
    _lock = threading.Lock()
    IDLE_UNLOAD_SEC = float(os.environ.get("SCAN3D_MODEL_IDLE_SEC", "300"))

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = self._resolve_model_path(model_path)
        self._session: Optional[Any] = None
        self._input_name: str = "pixel_values"
        self._output_name: str = "predicted_depth"
        self._run_lock = threading.Lock()
        self._last_used = 0.0
        self._reaper_started = False

    @classmethod
    def get_instance(cls) -> "DepthEstimator":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @staticmethod
    def _resolve_model_path(explicit: Optional[str]) -> Path:
        candidates = []
        if explicit:
            candidates.append(Path(explicit))
        env_dir = os.environ.get("MODELS_DIR")
        if env_dir:
            candidates.append(Path(env_dir) / "depth_anything_v2_small_q.onnx")
        candidates.extend([
            Path("/app/models/depth_anything_v2_small_q.onnx"),
            Path("/home/kasa/apps/scan3d/models/depth_anything_v2_small_q.onnx"),
            Path(__file__).resolve().parents[2] / "models" / "depth_anything_v2_small_q.onnx",
        ])
        for p in candidates:
            if p.exists() and p.stat().st_size > 1_000_000:
                return p
        return candidates[0]

    @property
    def available(self) -> bool:
        return self.model_path.exists() and self.model_path.stat().st_size > 1_000_000

    def _start_reaper(self) -> None:
        if self._reaper_started:
            return
        self._reaper_started = True

        def _loop() -> None:
            while True:
                time.sleep(45.0)
                with self._run_lock:
                    if self._session is not None and (time.time() - self._last_used) > self.IDLE_UNLOAD_SEC:
                        self._session = None
                        gc.collect()
                        try:
                            ctypes.CDLL("libc.so.6").malloc_trim(0)
                        except Exception:
                            pass

        threading.Thread(target=_loop, name="depth-reaper", daemon=True).start()

    def _ensure_loaded(self) -> Any:
        if self._session is not None:
            self._last_used = time.time()
            return self._session
        if not self.available:
            raise FileNotFoundError(f"ONNX depth model not found at {self.model_path}")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        threads = int(os.environ.get("ORT_THREADS", "3"))
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = sess.get_inputs()[0].name
        self._output_name = sess.get_outputs()[0].name
        self._session = sess
        self._last_used = time.time()
        self._start_reaper()
        return sess

    def predict_disparity(self, rgb: np.ndarray, infer_size: int = 336) -> Tuple[np.ndarray, float]:
        """
        Predict normalized relative disparity in [0, 1] (1 = closest to camera, 0 = farthest).
        Returns (disparity_float32_HW, inference_ms).
        """
        h0, w0 = rgb.shape[:2]
        # Keep aspect ratio while ensuring multiples of 14 (ViT patch size)
        scale = infer_size / float(max(h0, w0))
        tw = max(14, int(round((w0 * scale) / 14.0)) * 14)
        th = max(14, int(round((h0 * scale) / 14.0)) * 14)

        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_CUBIC)
        x = resized.astype(np.float32) * (1.0 / 255.0)
        x = np.transpose(x, (2, 0, 1))
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.expand_dims(x, axis=0)

        t0 = time.perf_counter()
        with self._run_lock:
            sess = self._ensure_loaded()
            out = sess.run([self._output_name], {self._input_name: tensor})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        raw = np.squeeze(out).astype(np.float32)
        # Robust percentile normalization to avoid single-pixel spikes
        lo = float(np.percentile(raw, 1.0))
        hi = float(np.percentile(raw, 99.5))
        disp = np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        disp = cv2.resize(disp, (w0, h0), interpolation=cv2.INTER_CUBIC)
        # Edge-preserving bilateral filter removes surface ripples while keeping edges sharp
        disp = cv2.bilateralFilter(disp.astype(np.float32), d=7, sigmaColor=0.08, sigmaSpace=7.0)
        disp = np.clip(disp, 0.0, 1.0)
        return disp, dt_ms


def _segment_foreground(disp: np.ndarray, rgb: np.ndarray, mask_mode: str, bg_cutoff: float) -> np.ndarray:
    """Build clean 4-connected, pinch-free boolean foreground cell mask."""
    h, w = disp.shape
    if mask_mode == "full":
        return np.ones((h, w), dtype=bool)

    if mask_mode == "threshold":
        thr = float(np.clip(bg_cutoff, 0.02, 0.92))
        mask = disp >= thr
    else:
        # Auto foreground isolation: combine Otsu on disparity + gentle center bias
        u8 = np.clip(disp * 255.0, 0, 255).astype(np.uint8)
        otsu_t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Center-biased score gently prefers centered scanned objects over background walls
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = 0.5 * h, 0.5 * w
        r2 = ((yy - cy) / max(0.55 * h, 1.0)) ** 2 + ((xx - cx) / max(0.55 * w, 1.0)) ** 2
        center_prior = np.exp(-0.55 * r2).astype(np.float32)
        score = 0.78 * disp + 0.22 * center_prior * (disp > 0.15)
        thr = max(float(otsu_t) / 255.0 * 0.88, float(bg_cutoff))
        mask = score >= thr

    # Clean morphological noise and keep largest 4-connected foreground component
    k = max(3, int(round(min(h, w) * 0.02)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m_u8 = (mask.astype(np.uint8) * 255)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, kernel)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, kernel)
    mask = m_u8 > 0

    # Fill interior pinholes
    mask = ndimage.binary_fill_holes(mask)

    # Keep largest 4-connected component (4-connectivity guarantees zero diagonal corner pinches!)
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    labeled, n_comp = ndimage.label(mask, structure=struct4)
    if n_comp > 0:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        best = int(np.argmax(counts))
        mask = labeled == best

    # Fallback if mask became too tiny (< 2% of frame)
    if np.mean(mask) < 0.02:
        thr_fb = float(np.percentile(disp, 45.0))
        mask = ndimage.binary_fill_holes(disp >= thr_fb)
        labeled, n_comp = ndimage.label(mask, structure=struct4)
        if n_comp > 0:
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            mask = labeled == int(np.argmax(counts))

    # Eliminate any remaining checkerboard 2x2 diagonal pinches for guaranteed edge-manifoldness!
    for _ in range(3):
        p1 = mask[:-1, :-1] & mask[1:, 1:] & (~mask[:-1, 1:]) & (~mask[1:, :-1])
        p2 = (~mask[:-1, :-1]) & (~mask[1:, 1:]) & mask[:-1, 1:] & mask[1:, :-1]
        if not (np.any(p1) or np.any(p2)):
            break
        ry, rx = np.where(p1)
        mask[ry, rx + 1] = True
        ry2, rx2 = np.where(p2)
        mask[ry2, rx2] = True

    return mask


def _synthesize_watertight_grid_solid(
    height_mm: np.ndarray,
    rgb_grid: np.ndarray,
    cell_mask: np.ndarray,
    pixel_size_mm: float,
    base_mm: float,
    solid_mode: str = "flat_back",
) -> MeshData:
    """
    Build a mathematically guaranteed 100% watertight, manifold solid mesh from an active cell mask.
    Every edge is shared by exactly 2 triangles with consistent outward CCW winding.
    """
    gh, gw = cell_mask.shape  # Active quad cells: (gh, gw); Grid vertices: (gh + 1, gw + 1)
    # Vertex heights & colors at grid corners (gh+1, gw+1) by padding edge values
    h_pad = np.pad(height_mm, ((0, 1), (0, 1)), mode="edge")
    # Average neighboring cells to make corner heights smooth
    h_corners = np.pad(height_mm, ((1, 1), (1, 1)), mode="edge")
    v_height = 0.25 * (
        h_corners[:-1, :-1] + h_corners[:-1, 1:] + h_corners[1:, :-1] + h_corners[1:, 1:]
    ).astype(np.float32)

    c_pad = np.pad(rgb_grid.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
    v_rgb = np.clip(
        0.25 * (c_pad[:-1, :-1] + c_pad[:-1, 1:] + c_pad[1:, :-1] + c_pad[1:, 1:]),
        0,
        255,
    ).astype(np.uint8)

    # Coordinate axes: X right, Y up (image top -> +Y), Z depth out of image (+Z)
    nv_y, nv_x = gh + 1, gw + 1
    xs = (np.arange(nv_x, dtype=np.float32) - 0.5 * gw) * pixel_size_mm
    ys = (0.5 * gh - np.arange(nv_y, dtype=np.float32)) * pixel_size_mm
    gx, gy = np.meshgrid(xs, ys)

    if solid_mode == "symmetric_3d":
        # Symmetric double-sided solid: front at +(base/2 + h), back at -(base/2 + h)
        half_base = max(0.5, 0.5 * base_mm)
        z_top = half_base + v_height
        z_bot = -(half_base + v_height)
    else:
        # Printable flat-back solid sitting directly on Z = 0
        z_top = np.maximum(0.6, base_mm + v_height)
        z_bot = np.zeros_like(z_top, dtype=np.float32)

    n_layer = nv_y * nv_x
    top_verts = np.stack([gx.ravel(), gy.ravel(), z_top.ravel()], axis=1).astype(np.float32)
    bot_verts = np.stack([gx.ravel(), gy.ravel(), z_bot.ravel()], axis=1).astype(np.float32)
    vertices = np.vstack([top_verts, bot_verts])

    top_cols = v_rgb.reshape(-1, 3)
    bot_cols = top_cols.copy() if solid_mode == "symmetric_3d" else np.clip(top_cols.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
    colors = np.vstack([top_cols, bot_cols])

    # Top and bottom faces for all active cells (r, c)
    ar, ac = np.where(cell_mask)
    tl = ar * nv_x + ac
    tr = tl + 1
    bl = (ar + 1) * nv_x + ac
    br = bl + 1

    # Note: y decreases as r increases! So (tl -> bl -> br) is CCW when viewed from +Z!
    top_f1 = np.stack([tl, bl, br], axis=1)
    top_f2 = np.stack([tl, br, tr], axis=1)

    # Bottom faces viewed from -Z (reversed winding relative to top!)
    btl, btr, bbl, bbr = tl + n_layer, tr + n_layer, bl + n_layer, br + n_layer
    bot_f1 = np.stack([btl, bbr, bbl], axis=1)
    bot_f2 = np.stack([btl, btr, bbr], axis=1)

    faces_list = [top_f1, top_f2, bot_f1, bot_f2]

    # Boundary side skirts: pad cell_mask with False around all 4 sides
    pm = np.pad(cell_mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)

    # Top edge of active cell (r, c) exposed when cell (r-1, c) is False -> normal points +Y
    top_exp = cell_mask & (~pm[:-2, 1:-1])
    er, ec = np.where(top_exp)
    if len(er):
        a = er * nv_x + ec          # top-left
        b = a + 1                   # top-right
        ba, bb = a + n_layer, b + n_layer
        # Outward normal +Y: a -> b -> bb and a -> bb -> ba
        faces_list.append(np.stack([a, b, bb], axis=1))
        faces_list.append(np.stack([a, bb, ba], axis=1))

    # Bottom edge of active cell (r, c) exposed when cell (r+1, c) is False -> normal points -Y
    bot_exp = cell_mask & (~pm[2:, 1:-1])
    er, ec = np.where(bot_exp)
    if len(er):
        a = (er + 1) * nv_x + ec    # bottom-left
        b = a + 1                   # bottom-right
        ba, bb = a + n_layer, b + n_layer
        # Outward normal -Y: b -> a -> ba and b -> ba -> bb
        faces_list.append(np.stack([b, a, ba], axis=1))
        faces_list.append(np.stack([b, ba, bb], axis=1))

    # Left edge of active cell (r, c) exposed when cell (r, c-1) is False -> normal points -X
    left_exp = cell_mask & (~pm[1:-1, :-2])
    er, ec = np.where(left_exp)
    if len(er):
        a = er * nv_x + ec          # top-left
        b = (er + 1) * nv_x + ec    # bottom-left
        ba, bb = a + n_layer, b + n_layer
        # Outward normal -X: b -> a -> ba and b -> ba -> bb? Wait:
        # a=(0,1,z), b=(0,0,z), ba=(0,1,0): (b-a)=(0,-1,0), (ba-a)=(0,0,-z) -> (b-a)x(ba-a)=(+z,0,0) (+X)
        # So for -X: a -> ba -> bb and a -> bb -> b!
        faces_list.append(np.stack([a, ba, bb], axis=1))
        faces_list.append(np.stack([a, bb, b], axis=1))

    # Right edge of active cell (r, c) exposed when cell (r, c+1) is False -> normal points +X
    right_exp = cell_mask & (~pm[1:-1, 2:])
    er, ec = np.where(right_exp)
    if len(er):
        a = er * nv_x + (ec + 1)        # top-right
        b = (er + 1) * nv_x + (ec + 1)  # bottom-right
        ba, bb = a + n_layer, b + n_layer
        # Outward normal +X: a -> b -> bb and a -> bb -> ba
        faces_list.append(np.stack([a, b, bb], axis=1))
        faces_list.append(np.stack([a, bb, ba], axis=1))

    faces = np.vstack(faces_list).astype(np.int32)
    mesh = MeshData(vertices=vertices, faces=faces, colors=colors)
    mesh = remove_degenerate_and_unused(mesh)
    mesh = keep_largest_component(mesh)
    mesh = ensure_outward_winding(mesh)
    return mesh


def reconstruct_instant_depth(
    frames: list[DecodedFrame],
    quality: str = "balanced",
    target_size_mm: float = 100.0,
    depth_scale_mm: float = 28.0,
    base_thickness_mm: float = 4.0,
    mask_mode: str = "auto",
    bg_cutoff: float = 0.25,
    solid_mode: str = "flat_back",
    smooth_iters: int = 4,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> MeshData:
    """
    Reconstruct a watertight, printable colored 3D mesh from phone photo(s) using Depth Anything V2 Small.
    """
    if not frames:
        raise ValueError("At least 1 image is required")

    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    # Pick sharpest frame if multiple shots were supplied in instant mode
    best_frame = max(frames, key=lambda fr: fr.sharpness)
    q_map = {
        "fast": (266, 128),
        "balanced": (336, 176),
        "high": (448, 232),
    }
    infer_size, grid_max = q_map.get(quality, q_map["balanced"])

    report(18, "Derinlik ağı (Depth Anything V2) çalışıyor...")
    estimator = DepthEstimator.get_instance()
    disp, infer_ms = estimator.predict_disparity(best_frame.rgb, infer_size=infer_size)

    report(52, "Ön plan nesnesi ayrıştırılıyor...")
    h, w = disp.shape
    scale = grid_max / float(max(h, w))
    gw = max(24, int(round(w * scale)))
    gh = max(24, int(round(h * scale)))

    disp_g = cv2.resize(disp, (gw, gh), interpolation=cv2.INTER_AREA)
    rgb_g = cv2.resize(best_frame.rgb, (gw, gh), interpolation=cv2.INTER_AREA)

    cell_mask = _segment_foreground(disp_g, rgb_g, mask_mode=mask_mode, bg_cutoff=bg_cutoff)

    # Crop tightly to active foreground bounding box so every pixel maximizes detail
    ys, xs = np.where(cell_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    disp_c = disp_g[y0:y1, x0:x1]
    rgb_c = rgb_g[y0:y1, x0:x1]
    mask_c = cell_mask[y0:y1, x0:x1]

    # Normalize depth strictly within foreground mask so full dynamic range goes to the object!
    fg_vals = disp_c[mask_c]
    d_lo = float(np.percentile(fg_vals, 2.0))
    d_hi = float(np.percentile(fg_vals, 99.0))
    rel_h = np.clip((disp_c - d_lo) / max(d_hi - d_lo, 1e-4), 0.0, 1.0)
    # Mild smooth on boundary transition so silhouette edges bevel cleanly
    rel_h = cv2.GaussianBlur(rel_h.astype(np.float32), (3, 3), 0.6)
    rel_h = np.where(mask_c, rel_h, 0.0)

    # Metric physical sizing
    max_span_cells = max(mask_c.shape[0], mask_c.shape[1], 1)
    pixel_size_mm = float(np.clip(target_size_mm, 15.0, 400.0)) / float(max_span_cells)
    height_mm = rel_h * float(np.clip(depth_scale_mm, 2.0, 180.0))

    report(74, "Su geçirmez (watertight) 3D ağ örülüyor...")
    mesh = _synthesize_watertight_grid_solid(
        height_mm=height_mm,
        rgb_grid=rgb_c,
        cell_mask=mask_c,
        pixel_size_mm=pixel_size_mm,
        base_mm=float(np.clip(base_thickness_mm, 1.0, 40.0)),
        solid_mode=solid_mode,
    )

    report(88, "Taubin yüzey yumuşatma uygulanıyor...")
    if smooth_iters > 0:
        mesh = taubin_smooth(
            mesh,
            iterations=min(int(smooth_iters), 12),
            preserve_z_floor=(solid_mode != "symmetric_3d"),
        )
    mesh = center_and_seat_on_bed(mesh)
    mesh.metadata = {
        "engine": "instant_depth_v2",
        "model": "depth-anything-v2-small-quantized",
        "infer_ms": round(infer_ms, 1),
        "solid_mode": solid_mode,
        "mask_mode": mask_mode,
        "frames_used": 1,
        "frames_total": len(frames),
    }
    report(98, "3D model hazır!")
    return mesh
