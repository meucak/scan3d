"""Real Battle-Tested C++ COLMAP 4.3 + OpenMVS 2.4 Dense Photogrammetry & Phone Video Pipeline."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .image_utils import DecodedFrame, compute_sharpness
from .mesh_ops import MeshData, load_external_mesh

COLMAP_BIN = shutil.which("colmap") or "/usr/local/bin/colmap"
OPENMVS_DIR = Path(os.environ.get("OPENMVS_BIN", "/usr/local/bin/OpenMVS"))


def colmap_openmvs_available() -> bool:
    return (
        Path(COLMAP_BIN).exists()
        and (OPENMVS_DIR / "InterfaceCOLMAP").exists()
        and (OPENMVS_DIR / "DensifyPointCloud").exists()
        and (OPENMVS_DIR / "ReconstructMesh").exists()
    )


def extract_keyframes_from_video(
    video_bytes: bytes,
    target_frames: int = 28,
    max_side: int = 1280,
) -> List[DecodedFrame]:
    """
    Extract sharpest, evenly-spaced keyframes from a phone 360° walkaround video (MP4/MOV/WebM).
    Uses temporal-window sharpness selection to reject motion-blurred frames!
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="scan3d_vid_"))
    try:
        vid_path = tmp_dir / "input.mp4"
        vid_path.write_bytes(video_bytes)
        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            raise ValueError("Video dosyası açılamadı (MP4/MOV/WebM desteklenir).")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        # Sample up to ~120 candidate frames evenly across video, then pick sharpest in each window
        cand_budget = max(target_frames * 3, 60)
        stride = max(1, total // cand_budget) if total > 0 else 4

        candidates: List[Tuple[int, float, np.ndarray]] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                h, w = frame.shape[:2]
                if max(h, w) > max_side:
                    sc = max_side / float(max(h, w))
                    frame = cv2.resize(frame, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA)
                sharp = compute_sharpness(frame)
                candidates.append((idx, sharp, frame))
                if len(candidates) >= 180:
                    break
            idx += 1
        cap.release()

        if len(candidates) < 4:
            raise ValueError("Videodan yeterli net kare çıkarılamadı (en az 3-5 sn yavaşça dönerek çekin).")

        # Divide timeline into target_frames bins and pick sharpest frame in each bin
        n_bins = min(target_frames, len(candidates))
        bins = np.array_split(np.arange(len(candidates)), n_bins)
        out: List[DecodedFrame] = []
        for b in bins:
            if len(b) == 0:
                continue
            best_i = max(b.tolist(), key=lambda k: candidates[k][1])
            _, sharp, bgr = candidates[best_i]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            out.append(DecodedFrame(
                bgr=bgr,
                rgb=rgb,
                width=w,
                height=h,
                focal_px=0.85 * float(max(w, h)),
                sharpness=sharp,
            ))
        return out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_cmd(cmd: List[str], cwd: Path, timeout: int = 300) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-600:]
        raise RuntimeError(f"Komut başarısız ({cmd[0]}, kod {proc.returncode}): {tail}")
    return proc.stdout or ""


def _pick_largest_sparse_model(sparse_dir: Path) -> Optional[Path]:
    best_dir = None
    best_size = -1
    if not sparse_dir.exists():
        return None
    for sub in sparse_dir.iterdir():
        if not sub.is_dir():
            continue
        pts = sub / "points3D.bin"
        imgs = sub / "images.bin"
        if pts.exists() and imgs.exists():
            sz = pts.stat().st_size + imgs.stat().st_size
            if sz > best_size:
                best_size = sz
                best_dir = sub
    return best_dir


def reconstruct_colmap_openmvs(
    frames: List[DecodedFrame],
    quality: str = "balanced",
    target_size_mm: float = 100.0,
    mask_background: bool = False,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Tuple[MeshData, Optional[bytes]]:
    """
    Full industrial C++ COLMAP 4.3 + OpenMVS 2.4 Dense Photogrammetry pipeline:
      1. COLMAP SIFT feature_extractor (CPU, single_camera)
      2. COLMAP exhaustive_matcher (loop closure across all angles)
      3. COLMAP mapper (incremental Ceres Bundle Adjustment) with global_mapper fallback
      4. COLMAP image_undistorter
      5. OpenMVS InterfaceCOLMAP
      6. OpenMVS DensifyPointCloud (CPU PatchMatch Dense MVS)
      7. OpenMVS ReconstructMesh (Delaunay Tetrahedral Graph-Cut)
      8. OpenMVS RefineMesh (Photometric Mesh Sharpening)
      9. OpenMVS TextureMesh (High-Res UV Atlas Texture Mapping)
    Returns (MeshData, textured_glb_bytes | None).
    """
    if not colmap_openmvs_available():
        raise RuntimeError("COLMAP + OpenMVS ikili dosyaları bu ortamda kurulu değil.")
    if len(frames) < 5:
        raise ValueError("COLMAP + OpenMVS fotogrametri için en az 5 (önerilen 15–35) örtüşen fotoğraf veya 360° video gereklidir.")

    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    t0 = time.perf_counter()
    work_dir = Path(tempfile.mkdtemp(prefix="scan3d_mvs_"))
    images_dir = work_dir / "images"
    colmap_dir = work_dir / "colmap"
    sparse_dir = colmap_dir / "sparse"
    dense_dir = colmap_dir / "dense"
    mvs_dir = work_dir / "openmvs"
    for d in (images_dir, colmap_dir, sparse_dir, dense_dir, mvs_dir):
        d.mkdir(parents=True, exist_ok=True)

    max_img = {"fast": 960, "balanced": 1280, "high": 1600}.get(quality, 1280)
    max_feat = {"fast": 2500, "balanced": 4096, "high": 6000}.get(quality, 4096)
    res_lvl = {"fast": 2, "balanced": 1, "high": 1}.get(quality, 1)
    threads = str(max(2, int(os.environ.get("TORCH_THREADS", "4"))))

    try:
        report(6, f"{len(frames)} fotoğraf COLMAP çalışma alanına hazırlanıyor...")
        # Optional AI background mask for turntable/object isolation
        seg_fn = None
        if mask_background:
            try:
                from .rembg_engine import segment_foreground_mask
                seg_fn = segment_foreground_mask
            except Exception:
                seg_fn = None

        masks_dir = work_dir / "masks"
        if seg_fn:
            masks_dir.mkdir(exist_ok=True)

        for idx, fr in enumerate(frames):
            bgr = fr.bgr
            h, w = bgr.shape[:2]
            if max(h, w) > max_img:
                sc = max_img / float(max(h, w))
                bgr = cv2.resize(bgr, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA)
            fname = f"frame_{idx:04d}.jpg"
            cv2.imwrite(str(images_dir / fname), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            if seg_fn:
                rgb_s = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mask_b, _ = seg_fn(rgb_s, quality="fast", threshold=0.32)
                # Dilate mask slightly so object boundary features are kept
                m_u8 = cv2.dilate((mask_b.astype(np.uint8) * 255), np.ones((9, 9), np.uint8), iterations=1)
                cv2.imwrite(str(masks_dir / f"{fname}.png"), m_u8)

        db_path = colmap_dir / "database.db"

        # Stage 1: COLMAP SIFT Feature Extraction
        report(15, "COLMAP 4.3: SIFT öznitelikleri çıkarılıyor...")
        fe_cmd = [
            COLMAP_BIN, "feature_extractor",
            "--database_path", str(db_path),
            "--image_path", str(images_dir),
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_model", "SIMPLE_RADIAL",
            "--FeatureExtraction.use_gpu", "0",
            "--FeatureExtraction.num_threads", threads,
            "--SiftExtraction.max_num_features", str(max_feat),
        ]
        if seg_fn and masks_dir.exists():
            fe_cmd.extend(["--ImageReader.mask_path", str(masks_dir)])
        _run_cmd(fe_cmd, colmap_dir, timeout=180)

        # Stage 2: Exhaustive Feature Matching (best loop closure for 5..48 object photos)
        report(28, "COLMAP 4.3: Çoklu açı eşleştirme ve geometrik doğrulama...")
        _run_cmd([
            COLMAP_BIN, "exhaustive_matcher",
            "--database_path", str(db_path),
            "--FeatureMatching.use_gpu", "0",
            "--FeatureMatching.num_threads", threads,
        ], colmap_dir, timeout=240)

        # Stage 3: COLMAP Sparse Bundle Adjustment (Mapper -> Global Mapper fallback)
        report(42, "COLMAP 4.3: Kamera pozları ve Ceres Bundle Adjustment çözülüyor...")
        try:
            _run_cmd([
                COLMAP_BIN, "mapper",
                "--database_path", str(db_path),
                "--image_path", str(images_dir),
                "--output_path", str(sparse_dir),
                "--Mapper.num_threads", threads,
                "--Mapper.min_num_matches", "12",
                "--Mapper.init_min_num_inliers", "25",
                "--Mapper.init_min_tri_angle", "4",
                "--Mapper.init_max_forward_motion", "0.99",
            ], colmap_dir, timeout=240)
        except RuntimeError:
            pass

        best_sparse = _pick_largest_sparse_model(sparse_dir)
        if best_sparse is None:
            # Try COLMAP 4.3 Global Mapper (GLOMAP) as fallback!
            report(48, "COLMAP Global Mapper (GLOMAP) deneniyor...")
            try:
                _run_cmd([
                    COLMAP_BIN, "global_mapper",
                    "--database_path", str(db_path),
                    "--image_path", str(images_dir),
                    "--output_path", str(sparse_dir),
                ], colmap_dir, timeout=240)
            except RuntimeError:
                pass
            best_sparse = _pick_largest_sparse_model(sparse_dir)

        if best_sparse is None:
            raise ValueError(
                "COLMAP fotoğraflar arasında yeterli ortak nokta eşleştiremedi. "
                "Nesnenin etrafında %60+ örtüşmeyle (küçük adımlarla) çekim yapın veya AI 3D modunu kullanın."
            )

        # Stage 4: Image Undistortion
        report(54, "COLMAP: Mercek distorsiyonu düzeltiliyor...")
        _run_cmd([
            COLMAP_BIN, "image_undistorter",
            "--image_path", str(images_dir),
            "--input_path", str(best_sparse),
            "--output_path", str(dense_dir),
            "--output_type", "COLMAP",
            "--max_image_size", str(max_img),
        ], colmap_dir, timeout=180)

        # Stage 5: OpenMVS InterfaceCOLMAP
        report(62, "OpenMVS 2.4: Sahne aktarılıyor...")
        _run_cmd([
            str(OPENMVS_DIR / "InterfaceCOLMAP"),
            "-i", str(dense_dir),
            "-o", str(mvs_dir / "scene.mvs"),
            "--image-folder", str(dense_dir / "images"),
        ], mvs_dir, timeout=120)

        # Stage 6: OpenMVS DensifyPointCloud (Real CPU PatchMatch MVS!)
        report(70, "OpenMVS 2.4: PatchMatch yoğun 3D nokta bulutu üretiliyor...")
        _run_cmd([
            str(OPENMVS_DIR / "DensifyPointCloud"),
            "scene.mvs",
            "-o", "scene_dense.mvs",
            "--resolution-level", str(res_lvl),
            "--max-resolution", str(max_img),
            "--number-views", "4",
            "--number-views-fuse", "2",
            "--max-threads", threads,
            "-v", "1",
        ], mvs_dir, timeout=360)

        # Stage 7: OpenMVS ReconstructMesh (Delaunay Graph-Cut Surface!)
        report(82, "OpenMVS 2.4: Delaunay 3D yüzey ağı örülüyor...")
        _run_cmd([
            str(OPENMVS_DIR / "ReconstructMesh"),
            "scene_dense.mvs",
            "-o", "scene_mesh.ply",
            "--min-point-distance", "2.5",
            "--smooth", "2",
            "--max-threads", threads,
            "-v", "1",
        ], mvs_dir, timeout=240)

        active_mesh_file = mvs_dir / "scene_mesh.ply"

        # Stage 8: OpenMVS RefineMesh (Photometric Detail Sharpening!)
        if quality != "fast" and (OPENMVS_DIR / "RefineMesh").exists():
            report(88, "OpenMVS 2.4: Fotometrik yüzey detayları keskinleştiriliyor...")
            try:
                _run_cmd([
                    str(OPENMVS_DIR / "RefineMesh"),
                    "-i", "scene_dense.mvs",
                    "-m", "scene_mesh.ply",
                    "-o", "scene_refined.ply",
                    "--resolution-level", str(res_lvl),
                    "--scales", "2",
                    "--max-face-area", "64",
                    "--max-threads", threads,
                    "-v", "1",
                ], mvs_dir, timeout=240)
                if (mvs_dir / "scene_refined.ply").exists():
                    active_mesh_file = mvs_dir / "scene_refined.ply"
            except Exception:
                pass

        # Stage 9: OpenMVS TextureMesh (Multi-View UV Texture Atlas!)
        final_mesh_path = active_mesh_file
        if (OPENMVS_DIR / "TextureMesh").exists():
            report(93, "OpenMVS 2.4: Çoklu açı yüksek çözünürlüklü doku giydiriliyor...")
            try:
                _run_cmd([
                    str(OPENMVS_DIR / "TextureMesh"),
                    "-i", "scene_dense.mvs",
                    "-m", active_mesh_file.name,
                    "-o", "scene_textured.obj",
                    "--export-type", "obj",
                    "--resolution-level", str(res_lvl),
                    "--max-threads", threads,
                    "-v", "1",
                ], mvs_dir, timeout=240)
                if (mvs_dir / "scene_textured.obj").exists():
                    final_mesh_path = mvs_dir / "scene_textured.obj"
            except Exception:
                pass

        report(96, "3D ağ baskıya uygun hale getiriliyor (onarma + ölçekleme)...")
        mesh, glb_bytes = load_external_mesh(
            str(final_mesh_path),
            target_max_mm=target_size_mm,
            max_faces=110000,
            y_up_to_z_up=False,  # COLMAP/OpenMVS coordinates normalized via PCA/upright
            keep_main_component=True,
            close_holes=True,
        )
        mesh.metadata = {
            "engine": "colmap_openmvs_pro",
            "colmap_version": "4.3",
            "openmvs_version": "2.4",
            "frames_total": len(frames),
            "masked": bool(seg_fn),
            "textured": final_mesh_path.suffix == ".obj",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        report(99, "COLMAP + OpenMVS 3D tarama tamamlandı!")
        return mesh, glb_bytes
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
