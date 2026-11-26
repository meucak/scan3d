"""Scan3D FastAPI backend server: reconstruction job runner, vault, exporters, and static PWA host."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from .engines.depth_engine import DepthEstimator, reconstruct_instant_depth
from .engines.exporters import (
    export_3mf,
    export_glb,
    export_obj,
    export_ply_binary,
    export_preview_bin,
    export_stl_binary,
)
from .engines.image_utils import DecodedFrame, decode_image_bytes
from .engines.mesh_ops import (
    MeshData,
    analyze_mesh,
    decimate_vertex_clustering,
    rescale_mesh,
    taubin_smooth,
    trim_base_plane,
)
from .engines.photogrammetry_engine import reconstruct_freehand_orbit
from .engines.turntable_engine import (
    detect_mat_pose,
    generate_calibration_mat_svg,
    reconstruct_turntable,
)

APP_VERSION = "1.0.0"
DOCS_DIR = Path(os.environ.get("DOCS_DIR", "/app/docs"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
SCANS_DIR = DATA_DIR / "scans"
TUNNEL_LOG_PATH = Path(os.environ.get("TUNNEL_LOG_PATH", "/app/data/logs/cloudflared.log"))
LAN_IP = os.environ.get("LAN_IP", "192.168.1.100")
TAILSCALE_IP = os.environ.get("TAILSCALE_IP", "100.69.155.110")
PORT = int(os.environ.get("PORT", "8100"))
GITHUB_PAGES_URL = os.environ.get("GITHUB_PAGES_URL", "https://meucak.github.io/scan3d/")

SCANS_DIR.mkdir(parents=True, exist_ok=True)

SCAN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
TUNNEL_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
MAX_FRAMES = 48
MAX_FILE_BYTES = 12 * 1024 * 1024  # 12 MB per uploaded frame

app = FastAPI(title="Scan3D Studio API", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("Permissions-Policy", "camera=(self), gyroscope=(self), accelerometer=(self)")
    return resp


# Bounded single-worker queue keeps 4-core Kasa responsive & prevents OOM on concurrent scans
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan3d-worker")
_jobs_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}


def _read_tunnel_url() -> Optional[str]:
    try:
        if not TUNNEL_LOG_PATH.exists():
            return None
        text = TUNNEL_LOG_PATH.read_text(encoding="utf-8", errors="ignore")
        matches = TUNNEL_URL_RE.findall(text)
        return matches[-1] if matches else None
    except Exception:
        return None


def _validate_scan_id(scan_id: str) -> Path:
    if not SCAN_ID_RE.match(scan_id):
        raise HTTPException(status_code=400, detail="Geçersiz tarama kimliği.")
    target = (SCANS_DIR / scan_id).resolve()
    if SCANS_DIR.resolve() not in target.parents:
        raise HTTPException(status_code=400, detail="Geçersiz dosya yolu.")
    return target


def _safe_filename(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip())[:64].strip("_")
    return clean or "scan3d_model"


def _save_scan(
    scan_id: str,
    name: str,
    mode: str,
    mesh: MeshData,
    thumb_bgr: Optional[np.ndarray] = None,
    elapsed_sec: float = 0.0,
) -> Dict[str, Any]:
    scan_dir = SCANS_DIR / scan_id
    scan_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        scan_dir / "mesh.npz",
        vertices=mesh.vertices.astype(np.float32),
        faces=mesh.faces.astype(np.int32),
        colors=mesh.colors.astype(np.uint8) if mesh.colors is not None else np.zeros((0, 3), dtype=np.uint8),
    )
    (scan_dir / "preview.sc3d").write_bytes(export_preview_bin(mesh))

    if thumb_bgr is not None:
        h, w = thumb_bgr.shape[:2]
        scale = 320.0 / max(h, w, 1)
        th = cv2.resize(thumb_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", th, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if ok:
            (scan_dir / "thumb.jpg").write_bytes(enc.tobytes())

    stats = analyze_mesh(mesh)
    meta = {
        "id": scan_id,
        "name": name,
        "mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "revision": 1,
        "elapsed_sec": round(elapsed_sec, 2),
        "stats": stats,
        "camera_poses": mesh.camera_poses,
        "engine_meta": mesh.metadata,
        "has_thumb": (scan_dir / "thumb.jpg").exists(),
    }
    (scan_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _load_mesh(scan_dir: Path) -> MeshData:
    npz_path = scan_dir / "mesh.npz"
    if not npz_path.exists():
        raise HTTPException(status_code=404, detail="Tarama mesh verisi bulunamadı.")
    data = np.load(npz_path)
    verts = data["vertices"].astype(np.float32)
    faces = data["faces"].astype(np.int32)
    cols_raw = data["colors"]
    colors = cols_raw.astype(np.uint8) if len(cols_raw) == len(verts) and len(verts) > 0 else None
    meta_path = scan_dir / "meta.json"
    cam_poses = []
    eng_meta = {}
    if meta_path.exists():
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        cam_poses = m.get("camera_poses", [])
        eng_meta = m.get("engine_meta", {})
    return MeshData(vertices=verts, faces=faces, colors=colors, camera_poses=cam_poses, metadata=eng_meta)


def _list_scans() -> List[Dict[str, Any]]:
    items = []
    if not SCANS_DIR.exists():
        return items
    for p in SCANS_DIR.iterdir():
        if not p.is_dir():
            continue
        mp = p / "meta.json"
        if mp.exists():
            try:
                items.append(json.loads(mp.read_text(encoding="utf-8")))
            except Exception:
                continue
    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return items


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    est = DepthEstimator.get_instance()
    with _jobs_lock:
        active = sum(1 for j in _jobs.values() if j["status"] in ("queued", "processing"))
    return {
        "ok": True,
        "app": "scan3d",
        "version": APP_VERSION,
        "model_ready": est.available,
        "engines": ["instant", "orbit", "turntable"],
        "tunnel_url": _read_tunnel_url(),
        "lan_url": f"http://{LAN_IP}:{PORT}",
        "tailscale_url": f"http://{TAILSCALE_IP}:{PORT}",
        "pages_url": GITHUB_PAGES_URL,
        "active_jobs": active,
        "scans_count": len(_list_scans()),
    }


@app.get("/api/info")
def api_info() -> Dict[str, Any]:
    return api_health()


@app.get("/api/mat/svg")
def api_mat_svg(download: int = 0) -> Response:
    svg = generate_calibration_mat_svg()
    headers = {"Cache-Control": "public, max-age=86400"}
    if download:
        headers["Content-Disposition"] = 'attachment; filename="Scan3D_Metrik_Mat_A4_1to1.svg"'
    return Response(content=svg.encode("utf-8"), media_type="image/svg+xml", headers=headers)


@app.post("/api/pose/check")
async def api_pose_check(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Dosya çok büyük.")
    try:
        frame = decode_image_bytes(raw, max_side=720)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    vw = detect_mat_pose(frame)
    if vw is None:
        return {
            "detected": False,
            "markers": 0,
            "sharpness": round(frame.sharpness, 1),
        }
    return {
        "detected": True,
        "markers": vw.markers_found,
        "azimuth_deg": round(vw.azimuth_deg, 1),
        "elevation_deg": round(vw.elevation_deg, 1),
        "reproj_px": round(vw.reproj_err_px, 2),
        "sharpness": round(frame.sharpness, 1),
    }


def _run_reconstruction_job(
    job_id: str,
    scan_id: str,
    name: str,
    mode: str,
    raw_frames: List[bytes],
    raw_bg: Optional[bytes],
    angles: List[Optional[float]],
    params: Dict[str, Any],
) -> None:
    t0 = time.perf_counter()

    def update(pct: int, stage: str) -> None:
        with _jobs_lock:
            if job_id in _jobs:
                _jobs[job_id]["progress"] = pct
                _jobs[job_id]["stage"] = stage

    try:
        with _jobs_lock:
            _jobs[job_id]["status"] = "processing"
        update(5, f"{len(raw_frames)} fotoğraf çözülüyor...")

        max_side = 1024 if mode != "instant" else 1152
        decoded: List[DecodedFrame] = []
        for idx, rb in enumerate(raw_frames):
            ang = angles[idx] if idx < len(angles) else None
            decoded.append(decode_image_bytes(rb, max_side=max_side, angle_deg=ang))
        bg_decoded = decode_image_bytes(raw_bg, max_side=max_side) if raw_bg else None

        if mode == "instant":
            mesh = reconstruct_instant_depth(
                decoded,
                quality=params["quality"],
                target_size_mm=params["target_size_mm"],
                depth_scale_mm=params["depth_scale_mm"],
                base_thickness_mm=params["base_thickness_mm"],
                mask_mode=params["mask_mode"],
                bg_cutoff=params["bg_cutoff"],
                solid_mode=params["solid_mode"],
                smooth_iters=params["smooth_iters"],
                progress_cb=update,
            )
        elif mode == "turntable":
            mesh = reconstruct_turntable(
                decoded,
                bg_frame=bg_decoded,
                quality=params["quality"],
                smooth_iters=params["smooth_iters"],
                progress_cb=update,
            )
        elif mode == "orbit":
            mesh = reconstruct_freehand_orbit(
                decoded,
                quality=params["quality"],
                target_size_mm=params["target_size_mm"],
                smooth_iters=params["smooth_iters"],
                progress_cb=update,
            )
        else:
            raise ValueError(f"Bilinmeyen tarama modu: {mode}")

        # Cap extreme triangle counts for smooth mobile rendering
        if len(mesh.faces) > 140000:
            mesh = decimate_vertex_clustering(mesh, max_faces=120000)

        elapsed = time.perf_counter() - t0
        meta = _save_scan(
            scan_id=scan_id,
            name=name,
            mode=mode,
            mesh=mesh,
            thumb_bgr=decoded[0].bgr if decoded else None,
            elapsed_sec=elapsed,
        )
        with _jobs_lock:
            _jobs[job_id].update({
                "status": "done",
                "progress": 100,
                "stage": "Tamamlandı",
                "scan_id": scan_id,
                "meta": meta,
            })
    except Exception as exc:
        with _jobs_lock:
            _jobs[job_id].update({
                "status": "error",
                "stage": "Hata",
                "error": str(exc),
            })


@app.post("/api/scans")
async def api_create_scan(
    files: List[UploadFile] = File(...),
    bg_file: Optional[UploadFile] = File(default=None),
    mode: str = Form(default="instant"),
    name: str = Form(default=""),
    quality: str = Form(default="balanced"),
    target_size_mm: float = Form(default=100.0),
    depth_scale_mm: float = Form(default=28.0),
    base_thickness_mm: float = Form(default=4.0),
    mask_mode: str = Form(default="auto"),
    bg_cutoff: float = Form(default=0.25),
    solid_mode: str = Form(default="flat_back"),
    smooth_iters: int = Form(default=5),
    angles_json: str = Form(default="[]"),
) -> JSONResponse:
    if mode not in ("instant", "orbit", "turntable"):
        raise HTTPException(status_code=400, detail="Geçersiz tarama modu.")
    if quality not in ("fast", "balanced", "high"):
        quality = "balanced"
    if not files or len(files) > MAX_FRAMES:
        raise HTTPException(status_code=400, detail=f"1 ile {MAX_FRAMES} arasında fotoğraf yüklenebilir.")

    raw_frames: List[bytes] = []
    for f in files:
        data = await f.read()
        if not data:
            continue
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="Fotoğraf boyutu 12 MB sınırını aşıyor.")
        raw_frames.append(data)

    if not raw_frames:
        raise HTTPException(status_code=400, detail="Geçerli fotoğraf yüklenmedi.")

    raw_bg = None
    if bg_file is not None:
        bg_data = await bg_file.read()
        if bg_data and len(bg_data) <= MAX_FILE_BYTES:
            raw_bg = bg_data

    angles: List[Optional[float]] = []
    try:
        parsed_ang = json.loads(angles_json)
        if isinstance(parsed_ang, list):
            angles = [float(a) if a is not None else None for a in parsed_ang]
    except Exception:
        angles = []

    scan_id = f"sc_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    display_name = name.strip()[:60] if name.strip() else f"Tarama {datetime.now().strftime('%H:%M:%S')}"

    params = {
        "quality": quality,
        "target_size_mm": float(np.clip(target_size_mm, 15.0, 500.0)),
        "depth_scale_mm": float(np.clip(depth_scale_mm, 2.0, 180.0)),
        "base_thickness_mm": float(np.clip(base_thickness_mm, 1.0, 40.0)),
        "mask_mode": mask_mode if mask_mode in ("auto", "full", "threshold") else "auto",
        "bg_cutoff": float(np.clip(bg_cutoff, 0.0, 0.92)),
        "solid_mode": solid_mode if solid_mode in ("flat_back", "symmetric_3d") else "flat_back",
        "smooth_iters": int(np.clip(smooth_iters, 0, 12)),
    }

    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "scan_id": scan_id,
            "status": "queued",
            "progress": 2,
            "stage": "Sıraya alındı...",
            "created_at": time.time(),
        }
        # Prune old completed job records (> 100)
        if len(_jobs) > 100:
            old_keys = sorted(_jobs.keys(), key=lambda k: _jobs[k]["created_at"])[: len(_jobs) - 80]
            for k in old_keys:
                if _jobs[k]["status"] in ("done", "error"):
                    _jobs.pop(k, None)

    _executor.submit(
        _run_reconstruction_job,
        job_id,
        scan_id,
        display_name,
        mode,
        raw_frames,
        raw_bg,
        angles,
        params,
    )
    return JSONResponse({"job_id": job_id, "scan_id": scan_id, "status": "queued"}, status_code=202)


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> Dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="İşlem bulunamadı.")
        return dict(job)


@app.get("/api/scans")
def api_list_scans() -> Dict[str, Any]:
    return {"scans": _list_scans()}


@app.get("/api/scans/{scan_id}")
def api_get_scan(scan_id: str) -> Dict[str, Any]:
    scan_dir = _validate_scan_id(scan_id)
    mp = scan_dir / "meta.json"
    if not mp.exists():
        raise HTTPException(status_code=404, detail="Tarama bulunamadı.")
    return json.loads(mp.read_text(encoding="utf-8"))


@app.get("/api/scans/{scan_id}/preview.sc3d")
def api_scan_preview(scan_id: str) -> Response:
    scan_dir = _validate_scan_id(scan_id)
    pp = scan_dir / "preview.sc3d"
    if not pp.exists():
        raise HTTPException(status_code=404, detail="Önizleme verisi bulunamadı.")
    return Response(
        content=pp.read_bytes(),
        media_type="application/octet-stream",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/scans/{scan_id}/thumb.jpg")
def api_scan_thumb(scan_id: str) -> Response:
    scan_dir = _validate_scan_id(scan_id)
    tp = scan_dir / "thumb.jpg"
    if not tp.exists():
        raise HTTPException(status_code=404, detail="Önizleme görseli yok.")
    return FileResponse(tp, media_type="image/jpeg")


class MeshEditRequest(BaseModel):
    action: str = Field(..., pattern="^(rescale|trim_base|smooth|decimate|rename)$")
    scale_factor: Optional[float] = None
    target_max_mm: Optional[float] = None
    cut_height_mm: Optional[float] = None
    iterations: Optional[int] = None
    max_faces: Optional[int] = None
    name: Optional[str] = None


@app.post("/api/scans/{scan_id}/edit")
def api_edit_scan(scan_id: str, body: MeshEditRequest) -> Dict[str, Any]:
    scan_dir = _validate_scan_id(scan_id)
    mp = scan_dir / "meta.json"
    if not mp.exists():
        raise HTTPException(status_code=404, detail="Tarama bulunamadı.")
    meta = json.loads(mp.read_text(encoding="utf-8"))

    if body.action == "rename":
        if body.name and body.name.strip():
            meta["name"] = body.name.strip()[:60]
            mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    mesh = _load_mesh(scan_dir)
    if body.action == "rescale":
        mesh = rescale_mesh(mesh, target_max_mm=body.target_max_mm, scale_factor=body.scale_factor)
    elif body.action == "trim_base":
        cut = float(np.clip(body.cut_height_mm or 0.0, 0.0, 200.0))
        mesh = trim_base_plane(mesh, cut_height_mm=cut)
    elif body.action == "smooth":
        iters = int(np.clip(body.iterations or 4, 1, 15))
        mesh = taubin_smooth(mesh, iterations=iters, preserve_z_floor=True)
    elif body.action == "decimate":
        mf = int(np.clip(body.max_faces or 40000, 1000, 150000))
        mesh = decimate_vertex_clustering(mesh, max_faces=mf)

    np.savez_compressed(
        scan_dir / "mesh.npz",
        vertices=mesh.vertices.astype(np.float32),
        faces=mesh.faces.astype(np.int32),
        colors=mesh.colors.astype(np.uint8) if mesh.colors is not None else np.zeros((0, 3), dtype=np.uint8),
    )
    (scan_dir / "preview.sc3d").write_bytes(export_preview_bin(mesh))
    meta["stats"] = analyze_mesh(mesh)
    meta["revision"] = int(meta.get("revision", 1)) + 1
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


@app.get("/api/scans/{scan_id}/export/{fmt}")
def api_export_scan(scan_id: str, fmt: str) -> Response:
    fmt = fmt.lower().strip()
    if fmt not in ("stl", "3mf", "obj", "ply", "glb"):
        raise HTTPException(status_code=400, detail="Desteklenen formatlar: stl, 3mf, obj, ply, glb")

    scan_dir = _validate_scan_id(scan_id)
    mp = scan_dir / "meta.json"
    if not mp.exists():
        raise HTTPException(status_code=404, detail="Tarama bulunamadı.")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    mesh = _load_mesh(scan_dir)
    base_name = _safe_filename(meta.get("name", scan_id))

    if fmt == "stl":
        blob = export_stl_binary(mesh, header_text=f"Scan3D {base_name} (mm)")
        mime = "model/stl"
    elif fmt == "3mf":
        blob = export_3mf(mesh, title=meta.get("name", "Scan3D Model"))
        mime = "model/3mf"
    elif fmt == "obj":
        blob = export_obj(mesh, name=base_name)
        mime = "text/plain; charset=utf-8"
    elif fmt == "ply":
        blob = export_ply_binary(mesh)
        mime = "application/octet-stream"
    else:
        blob = export_glb(mesh, name=base_name)
        mime = "model/gltf-binary"

    return Response(
        content=blob,
        media_type=mime,
        headers={
            "Content-Disposition": f'attachment; filename="{base_name}.{fmt}"',
            "Content-Length": str(len(blob)),
        },
    )


@app.delete("/api/scans/{scan_id}")
def api_delete_scan(scan_id: str) -> Dict[str, Any]:
    scan_dir = _validate_scan_id(scan_id)
    if not scan_dir.exists():
        raise HTTPException(status_code=404, detail="Tarama bulunamadı.")
    shutil.rmtree(scan_dir)
    return {"ok": True, "deleted": scan_id}


# Static PWA file serving (with strict path containment)
@app.get("/")
def serve_index():
    idx = DOCS_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Frontend henüz derlenmedi.")
    return FileResponse(idx, media_type="text/html; charset=utf-8")


@app.get("/{filepath:path}")
def serve_static(filepath: str):
    if filepath.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint bulunamadı.")
    clean = (DOCS_DIR / filepath).resolve()
    if DOCS_DIR.resolve() not in clean.parents and clean != DOCS_DIR.resolve():
        raise HTTPException(status_code=403, detail="Erişim reddedildi.")
    if clean.is_file():
        return FileResponse(clean)
    idx = DOCS_DIR / "index.html"
    if idx.exists():
        return FileResponse(idx, media_type="text/html; charset=utf-8")
    raise HTTPException(status_code=404, detail="Dosya bulunamadı.")
