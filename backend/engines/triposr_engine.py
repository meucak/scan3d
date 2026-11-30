"""100% Local CPU TripoSR (MIT — Stability AI / Tripo AI) Full-360° AI Image-to-3D Engine."""
from __future__ import annotations

import ctypes
import gc
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple
import numpy as np


def _trim_process_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass

from .image_utils import DecodedFrame
from .mesh_ops import (
    MeshData,
    center_and_seat_on_bed,
    close_open_boundary_loops,
    ensure_outward_winding,
    keep_largest_component,
    qem_simplify_mesh,
    remove_degenerate_and_unused,
    rescale_mesh,
    taubin_smooth,
)
from .rembg_engine import prepare_isolated_object_image


class LocalTripoSREngine:
    """
    Lazy-loaded local CPU TripoSR singleton with automatic idle memory release
    (keeps Kasa idle RAM < 180 MB while delivering unlimited, zero-quota full-360° 3D meshes!).
    """

    _instance: Optional["LocalTripoSREngine"] = None
    _lock = threading.Lock()
    IDLE_UNLOAD_SEC = float(os.environ.get("SCAN3D_MODEL_IDLE_SEC", "300"))  # Unload 1.6 GB weights after 5 min idle

    def __init__(self):
        self.model_dir = self._resolve_model_dir()
        self._model = None
        self._run_lock = threading.Lock()
        self._last_used = 0.0
        self._reaper_started = False

    @classmethod
    def get_instance(cls) -> "LocalTripoSREngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @staticmethod
    def _resolve_model_dir() -> Path:
        candidates = []
        env_dir = os.environ.get("MODELS_DIR")
        if env_dir:
            candidates.append(Path(env_dir) / "triposr")
        candidates.extend([
            Path("/app/models/triposr"),
            Path("/home/kasa/apps/scan3d/models/triposr"),
            Path(__file__).resolve().parents[2] / "models" / "triposr",
        ])
        for p in candidates:
            if (p / "model.ckpt").exists() and (p / "config.yaml").exists():
                return p
        return candidates[0]

    @property
    def available(self) -> bool:
        ckpt = self.model_dir / "model.ckpt"
        cfg = self.model_dir / "config.yaml"
        return ckpt.exists() and cfg.exists() and ckpt.stat().st_size > 100_000_000

    def unload(self) -> None:
        with self._run_lock:
            if self._model is not None:
                self._model = None
                _trim_process_memory()

    def _start_reaper(self) -> None:
        if self._reaper_started:
            return
        self._reaper_started = True

        def _loop():
            while True:
                time.sleep(45.0)
                with self._run_lock:
                    if self._model is not None and (time.time() - self._last_used) > self.IDLE_UNLOAD_SEC:
                        self._model = None
                        _trim_process_memory()

        t = threading.Thread(target=_loop, name="triposr-reaper", daemon=True)
        t.start()

    def _ensure_loaded(self):
        if self._model is not None:
            self._last_used = time.time()
            return self._model
        if not self.available:
            raise FileNotFoundError(f"TripoSR model ağırlıkları bulunamadı: {self.model_dir}")

        import torch

        # Ensure backend/ is on sys.path so `tsr.*` imports cleanly inside OmegaConf find_class
        backend_dir = str(Path(__file__).resolve().parents[1])
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)

        threads = max(1, int(os.environ.get("TORCH_THREADS", "4")))
        torch.set_num_threads(threads)
        from tsr.system import TSR

        model = TSR.from_pretrained(
            str(self.model_dir),
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        # Smaller chunk_size keeps CPU RAM well bounded (< 3 GB total)
        model.renderer.set_chunk_size(4096)
        model.to("cpu")
        model.eval()
        self._model = model
        self._last_used = time.time()
        self._start_reaper()
        return model

    def reconstruct(
        self,
        frames: List[DecodedFrame],
        quality: str = "balanced",
        target_size_mm: float = 100.0,
        smooth_iters: int = 3,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        exclude_mask: Optional[np.ndarray] = None,
        suppress_glare: bool = True,
    ) -> MeshData:
        if not frames:
            raise ValueError("En az 1 fotoğraf gereklidir.")

        def report(pct: int, msg: str) -> None:
            if progress_cb:
                progress_cb(pct, msg)

        t0 = time.perf_counter()
        best_idx = max(range(len(frames)), key=lambda i: frames[i].sharpness)
        best_frame = frames[best_idx]

        report(12, "Yerel BRIA RMBG-1.4 (1024px) arka plan ve parlak zemin yansımasını temizliyor...")
        seg_q = "fast" if quality == "fast" else "hq"
        pil_img, _ = prepare_isolated_object_image(
            best_frame.rgb,
            foreground_ratio=0.85,
            bg_color=(127, 127, 127),
            out_size=512,
            seg_quality=seg_q,
            exclude_mask=exclude_mask if best_idx == 0 else None,
            suppress_glare=suppress_glare,
        )

        mc_res = {"fast": 128, "balanced": 168, "high": 224}.get(quality, 168)

        def _start_heartbeat(start_pct: int, end_pct: int, label: str, est_s: float) -> Tuple[threading.Event, threading.Thread]:
            stop_ev = threading.Event()
            step_t0 = time.perf_counter()

            def _beat() -> None:
                while not stop_ev.wait(3.0):
                    dt = int(time.perf_counter() - step_t0)
                    frac = min(0.95, dt / max(est_s, 10.0))
                    pct = start_pct + int((end_pct - start_pct) * frac)
                    report(pct, f"{label} ({dt} sn geçti — normalde ~2-3 dk sürer)")

            th = threading.Thread(target=_beat, name="triposr-heartbeat", daemon=True)
            th.start()
            return stop_ev, th

        with self._run_lock:
            import torch

            report(24, "Yerel TripoSR (MIT) 3D sinir ağı yükleniyor...")
            model = self._ensure_loaded()

            report(36, "TripoSR 360° renkli 3D yapı hesaplanıyor (~2-3 dk sürer)...")
            stop1, th1 = _start_heartbeat(36, 56, "TripoSR 360° 3D yapı hesaplanıyor", est_s=45.0)
            try:
                with torch.no_grad():
                    scene_codes = model([pil_img], device="cpu")
            finally:
                stop1.set()
                th1.join(timeout=0.5)

            report(58, f"TripoSR {mc_res}³ hacimden renkli mesh örülüyor...")
            est_mc = {128: 55.0, 168: 120.0, 224: 260.0}.get(mc_res, 120.0)
            stop2, th2 = _start_heartbeat(58, 84, f"TripoSR {mc_res}³ renkli mesh örülüyor", est_s=est_mc)
            try:
                with torch.no_grad():
                    meshes = model.extract_mesh(
                        scene_codes,
                        has_vertex_color=True,
                        resolution=mc_res,
                        threshold=25.0,
                    )
            finally:
                stop2.set()
                th2.join(timeout=0.5)
            self._last_used = time.time()

        tm = meshes[0]
        # TripoSR outputs canonical Z-up or tilted upright depending on camera elevation (~0 deg);
        # Rotate +90 deg around Z if needed so front faces -Y/+X cleanly; Z is already up in TripoSR!
        verts = np.asarray(tm.vertices, dtype=np.float32)
        faces = np.asarray(tm.faces, dtype=np.int32)
        vc = None
        if hasattr(tm.visual, "vertex_colors") and tm.visual.vertex_colors is not None:
            raw_c = np.asarray(tm.visual.vertex_colors)
            if raw_c.dtype.kind == "f":
                raw_c = np.clip(np.round(raw_c * 255.0), 0, 255).astype(np.uint8)
            vc = raw_c[:, :3].astype(np.uint8)

        report(86, "3D ağ onarılıyor, QEM optimize ediliyor ve milimetreye ölçekleniyor...")
        mesh = MeshData(vertices=verts, faces=faces, colors=vc)
        mesh = remove_degenerate_and_unused(mesh)
        mesh = keep_largest_component(mesh)
        mesh = close_open_boundary_loops(mesh)
        mesh = ensure_outward_winding(mesh)
        if smooth_iters > 0:
            mesh = taubin_smooth(mesh, iterations=min(int(smooth_iters), 8))
        if len(mesh.faces) > 95000:
            mesh = qem_simplify_mesh(mesh, target_faces=85000)
        mesh = rescale_mesh(mesh, target_max_mm=target_size_mm)
        mesh = center_and_seat_on_bed(mesh)

        mesh.metadata = {
            "engine": "local_triposr_cpu",
            "model": "stabilityai/TripoSR (MIT)",
            "mc_resolution": mc_res,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "frames_used": 1,
        }
        report(99, "Yerel TripoSR 360° 3D model hazır!")
        return mesh
