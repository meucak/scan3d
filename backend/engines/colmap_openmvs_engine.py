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
from .mesh_ops import MeshData, analyze_mesh, load_external_mesh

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


def _count_registered_images(best_sparse: Path, tmp_txt_dir: Path) -> int:
    """Count exact number of cameras COLMAP successfully registered via model_converter TXT."""
    try:
        tmp_txt_dir.mkdir(parents=True, exist_ok=True)
        _run_cmd([
            COLMAP_BIN, "model_converter",
            "--input_path", str(best_sparse),
            "--output_path", str(tmp_txt_dir),
            "--output_type", "TXT",
        ], tmp_txt_dir, timeout=30)
        img_txt = tmp_txt_dir / "images.txt"
        if not img_txt.exists():
            return 0
        # COLMAP images.txt has 2 non-comment lines per registered image
        data_lines = [ln for ln in img_txt.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.startswith("#")]
        return len(data_lines) // 2
    except Exception:
        return 0


def _generate_post_sfm_masks(undistorted_images_dir: Path, masks_dir: Path) -> int:
    """
    Generate pixel-aligned U2NetP foreground masks on ALREADY-UNDISTORTED COLMAP images.
    Why post-SfM? COLMAP uses table/background texture to lock camera poses accurately,
    then OpenMVS DensifyPointCloud ignores background pixels (label 0) so only the object is reconstructed!
    OpenMVS expects `<stem>.mask.png` inside `--mask-path`.
    """
    from .rembg_engine import segment_foreground_mask

    masks_dir.mkdir(parents=True, exist_ok=True)
    kernel = np.ones((13, 13), np.uint8)
    masked_count = 0
    for img_path in sorted(undistorted_images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask_b, _ = segment_foreground_mask(rgb, quality="fast", threshold=0.28)
        fg_ratio = float(np.mean(mask_b))
        # Safety guard: if U2NetP failed to isolate an object (empty or full-frame), keep whole frame
        if 0.025 < fg_ratio < 0.92:
            m_u8 = cv2.dilate((mask_b.astype(np.uint8) * 255), kernel, iterations=1)
            masked_count += 1
        else:
            m_u8 = np.full(mask_b.shape, 255, dtype=np.uint8)
        cv2.imwrite(str(masks_dir / f"{img_path.stem}.mask.png"), m_u8)
    return masked_count


def reconstruct_colmap_openmvs(
    frames: List[DecodedFrame],
    quality: str = "balanced",
    target_size_mm: float = 100.0,
    mask_background: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Tuple[MeshData, Optional[bytes]]:
    """
    Full industrial C++ COLMAP 4.3 + OpenMVS 2.4 Dense Photogrammetry pipeline:
      1. COLMAP SIFT feature_extractor (unmasked so desk/background locks camera poses!)
      2. COLMAP exhaustive_matcher (loop closure across all angles)
      3. COLMAP mapper (incremental Ceres Bundle Adjustment) with global_mapper fallback
      4. COLMAP image_undistorter
      4.5 Post-SfM U2NetP foreground masking on undistorted images (isolates object from desk!)
      5. OpenMVS InterfaceCOLMAP
      6. OpenMVS DensifyPointCloud (CPU PatchMatch Dense MVS with --mask-path & --ignore-mask-label 0)
      7. OpenMVS ReconstructMesh (Delaunay Graph-Cut with --close-holes & balanced min-point-distance)
      8. OpenMVS RefineMesh (Photometric Detail Sharpening)
      9. OpenMVS TextureMesh (Multi-View UV Texture Atlas)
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

    # Never use resolution-level=2 on 960px (that shrank images to 240px potato mush!).
    max_img = {"fast": 960, "balanced": 1280, "high": 1600}.get(quality, 1280)
    max_feat = {"fast": 3072, "balanced": 4500, "high": 6000}.get(quality, 4500)
    res_lvl = {"fast": 1, "balanced": 1, "high": 0}.get(quality, 1)
    mvs_iters = {"fast": 2, "balanced": 3, "high": 3}.get(quality, 3)
    mvs_views = {"fast": 4, "balanced": 5, "high": 5}.get(quality, 5)
    min_pt_dist = {"fast": "1.5", "balanced": "1.2", "high": "1.0"}.get(quality, "1.2")
    threads = str(max(2, int(os.environ.get("TORCH_THREADS", "4"))))

    try:
        report(6, f"{len(frames)} fotoğraf COLMAP çalışma alanına hazırlanıyor...")
        for idx, fr in enumerate(frames):
            bgr = fr.bgr
            h, w = bgr.shape[:2]
            if max(h, w) > max_img:
                sc = max_img / float(max(h, w))
                bgr = cv2.resize(bgr, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA)
            fname = f"frame_{idx:04d}.jpg"
            cv2.imwrite(str(images_dir / fname), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

        db_path = colmap_dir / "database.db"

        # Stage 1: COLMAP SIFT Feature Extraction (UNMASKED so desk/table locks camera poses!)
        report(15, "COLMAP 4.3: SIFT öznitelikleri çıkarılıyor...")
        _run_cmd([
            COLMAP_BIN, "feature_extractor",
            "--database_path", str(db_path),
            "--image_path", str(images_dir),
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_model", "SIMPLE_RADIAL",
            "--FeatureExtraction.use_gpu", "0",
            "--FeatureExtraction.num_threads", threads,
            "--SiftExtraction.max_num_features", str(max_feat),
        ], colmap_dir, timeout=180)

        # Stage 2: Exhaustive Feature Matching
        report(28, "COLMAP 4.3: Çoklu açı eşleştirme ve geometrik doğrulama...")
        _run_cmd([
            COLMAP_BIN, "exhaustive_matcher",
            "--database_path", str(db_path),
            "--FeatureMatching.use_gpu", "0",
            "--FeatureMatching.num_threads", threads,
        ], colmap_dir, timeout=240)

        # Stage 3: COLMAP Sparse Bundle Adjustment (Mapper -> Global Mapper fallback)
        report(40, "COLMAP 4.3: Kamera pozları ve Ceres Bundle Adjustment çözülüyor...")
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
            report(46, "COLMAP Global Mapper (GLOMAP) deneniyor...")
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
                "Nesnenin etrafında %60+ örtüşmeyle (15–35 kare) çekin veya parlak/düz yüzeylerde AI 3D modunu kullanın."
            )

        frames_registered = _count_registered_images(best_sparse, colmap_dir / "sparse_txt")

        # Stage 4: Image Undistortion
        report(52, f"COLMAP: {frames_registered or len(frames)}/{len(frames)} kamera kilitlendi — distorsiyon düzeltiliyor...")
        _run_cmd([
            COLMAP_BIN, "image_undistorter",
            "--image_path", str(images_dir),
            "--input_path", str(best_sparse),
            "--output_path", str(dense_dir),
            "--output_type", "COLMAP",
            "--max_image_size", str(max_img),
        ], colmap_dir, timeout=180)

        # Stage 4.5: Post-SfM U2NetP Object Masking (deletes desk/background ONLY in dense MVS, never breaks SfM!)
        mvs_masks_dir = work_dir / "mvs_masks"
        used_post_mask = False
        if mask_background:
            report(58, "U2NetP: Masa ve arka plan maskeleniyor (yalnızca nesne 3D'ye alınacak)...")
            try:
                n_masked = _generate_post_sfm_masks(dense_dir / "images", mvs_masks_dir)
                used_post_mask = n_masked >= max(2, (frames_registered or len(frames)) // 3)
            except Exception:
                used_post_mask = False

        # Stage 5: OpenMVS InterfaceCOLMAP
        report(63, "OpenMVS 2.4: Sahne aktarılıyor...")
        _run_cmd([
            str(OPENMVS_DIR / "InterfaceCOLMAP"),
            "-i", str(dense_dir),
            "-o", str(mvs_dir / "scene.mvs"),
            "--image-folder", str(dense_dir / "images"),
        ], mvs_dir, timeout=120)

        # Stage 6: OpenMVS DensifyPointCloud (with post-SfM mask & automatic unmasked safety fallback)
        report(70, "OpenMVS 2.4: PatchMatch yoğun 3D nokta bulutu üretiliyor...")
        densify_base = [
            str(OPENMVS_DIR / "DensifyPointCloud"),
            "scene.mvs",
            "-o", "scene_dense.mvs",
            "--resolution-level", str(res_lvl),
            "--max-resolution", str(max_img),
            "--min-resolution", "480",
            "--number-views", str(mvs_views),
            "--number-views-fuse", "2",
            "--iters", str(mvs_iters),
            "--max-threads", threads,
            "-v", "1",
        ]
        if used_post_mask:
            _run_cmd(
                densify_base + ["--mask-path", str(mvs_masks_dir), "--ignore-mask-label", "0"],
                mvs_dir,
                timeout=360,
            )
            dense_ply = mvs_dir / "scene_dense.ply"
            # If mask was too strict (e.g. dark reflective surface yielded almost zero dense points), safely retry unmasked
            if not dense_ply.exists() or dense_ply.stat().st_size < 18000:
                used_post_mask = False
                report(75, "Maskeli yoğun nokta yetersiz — tam sahne PatchMatch deneniyor...")
                _run_cmd(densify_base, mvs_dir, timeout=360)
        else:
            _run_cmd(densify_base, mvs_dir, timeout=360)

        # Stage 7: OpenMVS ReconstructMesh (Delaunay Graph-Cut Surface!)
        report(82, "OpenMVS 2.4: Delaunay 3D yüzey ağı örülüyor...")
        _run_cmd([
            str(OPENMVS_DIR / "ReconstructMesh"),
            "scene_dense.mvs",
            "-o", "scene_mesh.ply",
            "--min-point-distance", min_pt_dist,
            "--close-holes", "60",
            "--remove-spurious", "20",
            "--smooth", "4",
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
            y_up_to_z_up=False,
            keep_main_component=True,
            close_holes=True,
        )

        # Honest quality diagnostics (never silently claim a paper-thin 200-face shell is great!)
        stats = analyze_mesh(mesh)
        reg = frames_registered or len(frames)
        warnings: List[str] = []
        if frames_registered and frames_registered < max(4, int(0.6 * len(frames))):
            warnings.append(f"{len(frames)} fotoğraftan yalnızca {frames_registered} tanesi eşleşti")
        if stats["faces"] < 1500 or stats["volume_cm3"] < 2.0:
            warnings.append(
                f"yüzey/hacim çok zayıf ({stats['faces']} üçgen, {stats['volume_cm3']} cm³) — "
                "parlak veya düz renkli nesnelerde 'AI 3D (1–4 foto)' çok daha iyi sonuç verir"
            )

        mesh.metadata = {
            "engine": "colmap_openmvs_pro",
            "colmap_version": "4.3",
            "openmvs_version": "2.4",
            "quality": quality,
            "frames_total": len(frames),
            "frames_registered": reg,
            "masked": used_post_mask,
            "textured": final_mesh_path.suffix == ".obj",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        if warnings:
            mesh.metadata["quality_warning"] = "Dikkat: " + "; ".join(warnings) + "."

        report(99, "COLMAP + OpenMVS 3D tarama tamamlandı!")
        return mesh, glb_bytes
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
