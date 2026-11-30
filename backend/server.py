"""Scan3D v2.0 FastAPI backend: SOTA AI 3D (Cloud GPU + Local TripoSR), COLMAP+OpenMVS, Metric ArUco & Relief."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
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

from .auth import (
    COOKIE_MAX_AGE,
    COOKIE_NAME,
    check_rate_limit,
    redeem_key_for_device,
    revoke_device_by_token,
    verify_device_token,
)
from .engines.cloud_ai_engine import get_cloud_providers_status, run_cloud_ai_3d
from .engines.colmap_openmvs_engine import (
    colmap_openmvs_available,
    extract_keyframes_from_video,
    reconstruct_colmap_openmvs,
)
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
    auto_level_mesh,
    decimate_vertex_clustering,
    lay_flat_on_normal,
    load_external_mesh,
    mesh_colors_are_flat,
    project_colors_from_frames,
    qem_simplify_mesh,
    repair_non_manifold_and_watertight,
    rescale_mesh,
    rotate_mesh_euler,
    taubin_smooth,
    trim_base_plane,
)
from .engines.rembg_engine import (
    RembgSegmenter,
    prepare_isolated_object_image,
    segment_foreground_mask,
)
from .engines.scale_reference import (
    build_reference_exclusion_mask,
    detect_scale_reference,
    erase_reference_from_rgb,
    estimate_object_size_mm,
)
from .engines.triposr_engine import LocalTripoSREngine
from .engines.turntable_engine import (
    detect_mat_pose,
    generate_calibration_mat_svg,
    reconstruct_turntable,
)

APP_VERSION = "2.7.0"
DOCS_DIR = Path(os.environ.get("DOCS_DIR", "/app/docs"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
SCANS_DIR = DATA_DIR / "scans"
CONFIG_PATH = DATA_DIR / "config.json"
BEACON_CONFIG_PATH = DATA_DIR / ".beacon_config.json"
TUNNEL_LOG_PATH = Path(os.environ.get("TUNNEL_LOG_PATH", "/app/data/logs/cloudflared.log"))
TUNNEL_STATUS_PATH = Path(os.environ.get("TUNNEL_STATUS_PATH", "/app/data/logs/tunnel-status.json"))
BEACON_STATUS_PATH = Path(os.environ.get("BEACON_STATUS_PATH", "/app/data/logs/beacon-status.json"))
TUNNEL_METRICS_URL = os.environ.get("TUNNEL_METRICS_URL", "http://127.0.0.1:20241").rstrip("/")
GATE_MANAGED = os.environ.get("SCAN3D_GATE_MANAGED", "").strip().lower() in ("1", "true", "yes")
GATE_SECRET = os.environ.get("SCAN3D_GATE_SECRET", "").strip()
LAN_IP = os.environ.get("LAN_IP", "192.168.1.100")
TAILSCALE_IP = os.environ.get("TAILSCALE_IP", "100.69.155.110")
PORT = int(os.environ.get("PORT", "8100"))
GITHUB_PAGES_URL = os.environ.get("GITHUB_PAGES_URL", "https://meucak.github.io/scan3d/")

SCANS_DIR.mkdir(parents=True, exist_ok=True)

SCAN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
TUNNEL_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:trycloudflare\.com|lhr\.life)")
MAX_FRAMES = 48
MAX_FILE_BYTES = 14 * 1024 * 1024      # 14 MB per photo
MAX_VIDEO_BYTES = 120 * 1024 * 1024    # 120 MB for 360° phone walkaround video

app = FastAPI(title="Scan3D Studio v2 API", version=APP_VERSION)

PUBLIC_API_PATHS = {
    "/api/health",
    "/api/info",
    "/api/auth/status",
    "/api/auth/login",
    "/api/auth/logout",
}


def _client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip", "").strip()
    if cf_ip:
        return cf_ip
    xff = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if xff:
        return xff
    return request.client.host if request.client else "unknown"


def _extract_device_token(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok
    ck = request.cookies.get(COOKIE_NAME)
    return ck.strip() if ck else None


# Registered BEFORE CORSMiddleware so CORSMiddleware wraps OUTSIDE it -> even 401/429 responses get CORS headers!
@app.middleware("http")
async def device_auth_middleware(request: Request, call_next):
    path = request.url.path
    if request.method != "OPTIONS" and path.startswith("/api/"):
        tok = _extract_device_token(request)
        dev = verify_device_token(tok, client_ip=_client_ip(request))
        request.state.device = dev
        if path not in PUBLIC_API_PATHS and dev is None:
            return JSONResponse(
                status_code=401,
                content={
                    "detail": (
                        "Bu cihaz yetkili değil. Kasa'da 'scan3d key' çalıştırıp QR kodu okutun "
                        "veya anahtarı girin (anahtar kutusu görünmüyorsa sayfayı yenileyin)."
                    ),
                    "auth_required": True,
                    "server_version": APP_VERSION,
                },
            )
    else:
        request.state.device = None
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    allow_private_network=True,
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("Permissions-Policy", "camera=(self), gyroscope=(self), accelerometer=(self)")
    if request.headers.get("access-control-request-private-network", "").lower() == "true":
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan3d-worker")
_jobs_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}
_cfg_lock = threading.Lock()
_tunnel_cache_lock = threading.Lock()
_tunnel_cache: Dict[str, Any] = {"ts": 0.0, "url": None, "ready": False, "provider": None}
_beacon_state_lock = threading.Lock()
_beacon_state: Dict[str, Any] = {"synced": False, "url": None, "updated_at": None, "error": None}


def _load_config() -> Dict[str, Any]:
    with _cfg_lock:
        if CONFIG_PATH.exists():
            try:
                return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}


def _save_config(cfg: Dict[str, Any]) -> None:
    with _cfg_lock:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        try:
            os.chmod(CONFIG_PATH, 0o600)
        except Exception:
            pass


def _get_hf_token(override: Optional[str] = None) -> Optional[str]:
    if override and override.strip():
        return override.strip()
    cfg_tok = str(_load_config().get("hf_token") or "").strip()
    if cfg_tok:
        return cfg_tok
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    return env_tok or None


def _read_tunnel_url_from_log() -> Optional[str]:
    try:
        if not TUNNEL_LOG_PATH.exists():
            return None
        text = TUNNEL_LOG_PATH.read_text(encoding="utf-8", errors="ignore")
        matches = TUNNEL_URL_RE.findall(text)
        return matches[-1] if matches else None
    except Exception:
        return None


def _get_live_tunnel_status(force: bool = False) -> tuple[Optional[str], bool, Optional[str]]:
    """Read live watchdog status first (supports both cloudflared & localhost.run), then metrics/log."""
    now = time.monotonic()
    with _tunnel_cache_lock:
        if not force and (now - _tunnel_cache["ts"]) < 5.0:
            return _tunnel_cache["url"], bool(_tunnel_cache["ready"]), _tunnel_cache.get("provider")

    url: Optional[str] = None
    ready = False
    provider: Optional[str] = None

    # 1. Watchdog atomic status file (end-to-end verified across cloudflared + localhost.run)
    try:
        if TUNNEL_STATUS_PATH.exists():
            st = json.loads(TUNNEL_STATUS_PATH.read_text(encoding="utf-8", errors="ignore"))
            st_url = str(st.get("url") or "").strip().rstrip("/")
            st_ready = bool(st.get("ready"))
            st_prov = str(st.get("provider") or "").strip() or None
            st_ts = float(st.get("updated_at") or 0)
            if st_url.startswith("https://") and st_ready and (time.time() - st_ts) < 180.0:
                url = st_url
                ready = True
                provider = st_prov
    except Exception:
        pass

    # 2. Fallback: direct cloudflared metrics API
    if not url:
        try:
            with urllib.request.urlopen(f"{TUNNEL_METRICS_URL}/quicktunnel", timeout=1.5) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
                host = str(payload.get("hostname") or "").strip()
                if host and re.match(r"^[a-zA-Z0-9.-]+$", host):
                    url = f"https://{host}"
                    provider = "cloudflared"
        except Exception:
            url = None

        if url:
            try:
                with urllib.request.urlopen(f"{TUNNEL_METRICS_URL}/ready", timeout=1.5) as resp:
                    r_data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    ready = resp.status == 200 and int(r_data.get("readyConnections") or 0) >= 1
            except Exception:
                ready = False
        else:
            url = _read_tunnel_url_from_log()
            if url:
                provider = "cloudflared" if "trycloudflare.com" in url else "localhost.run"

    with _tunnel_cache_lock:
        _tunnel_cache.update({"ts": now, "url": url, "ready": ready, "provider": provider})
    return url, ready, provider


def _read_tunnel_url() -> Optional[str]:
    url, _, _ = _get_live_tunnel_status()
    return url


def _verify_external_tunnel(tunnel_url: str) -> bool:
    """Confirm the public HTTPS tunnel actually routes back to this Scan3D instance."""
    try:
        req = urllib.request.Request(
            f"{tunnel_url.rstrip('/')}/api/health",
            headers={"User-Agent": f"Scan3D/{APP_VERSION}"},
        )
        with urllib.request.urlopen(req, timeout=7.0) as resp:
            if resp.status != 200:
                return False
            body = json.loads(resp.read().decode("utf-8", errors="ignore"))
            return bool(body.get("ok") and body.get("app") == "scan3d")
    except Exception:
        return False


def _publish_beacon_url(tunnel_url: str, provider: Optional[str] = None) -> bool:
    """Publish live ephemeral HTTPS tunnel URL to the configured public GitHub Gist beacon."""
    if not BEACON_CONFIG_PATH.exists():
        return False
    try:
        cfg = json.loads(BEACON_CONFIG_PATH.read_text(encoding="utf-8"))
        gist_id = str(cfg.get("gist_id") or "").strip()
        filename = str(cfg.get("filename") or "scan3d-beacon.json").strip()
        token = str(cfg.get("github_token") or "").strip()
        if not (gist_id and token):
            return False

        now_iso = datetime.now(timezone.utc).isoformat()
        beacon_body = {
            "app": "scan3d",
            "version": APP_VERSION,
            "provider": provider or "unknown",
            "tunnel_url": tunnel_url,
            "updated_at": now_iso,
        }
        patch_payload = json.dumps({
            "files": {
                filename: {
                    "content": json.dumps(beacon_body, indent=2) + "\n",
                }
            }
        }).encode("utf-8")

        req = urllib.request.Request(
            f"https://api.github.com/gists/{gist_id}",
            data=patch_payload,
            method="PATCH",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": f"Scan3D/{APP_VERSION}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            ok = 200 <= resp.status < 300
        with _beacon_state_lock:
            _beacon_state.update({
                "synced": ok,
                "url": tunnel_url if ok else _beacon_state.get("url"),
                "updated_at": now_iso if ok else _beacon_state.get("updated_at"),
                "error": None if ok else "HTTP error",
            })
        if ok:
            print(f"[scan3d-beacon] Published live tunnel ({provider or 'tunnel'}): {tunnel_url}", file=sys.stderr, flush=True)
        return ok
    except Exception as exc:
        with _beacon_state_lock:
            _beacon_state.update({"synced": False, "error": str(exc)[:180]})
        print(f"[scan3d-beacon] Publish failed: {exc}", file=sys.stderr, flush=True)
        return False


def _beacon_sync_loop() -> None:
    """Zero-CPU background watcher: syncs live tunnel URL to GitHub Gist whenever it changes."""
    time.sleep(3.0)
    last_published: Optional[str] = None
    while True:
        try:
            url, ready, provider = _get_live_tunnel_status(force=True)
            if url and ready and url != last_published:
                if _verify_external_tunnel(url):
                    if _publish_beacon_url(url, provider=provider):
                        last_published = url
        except Exception as exc:
            print(f"[scan3d-beacon] Sync loop error: {exc}", file=sys.stderr, flush=True)
        time.sleep(15.0)


@app.on_event("startup")
def _start_beacon_thread() -> None:
    if GATE_MANAGED:
        return
    t = threading.Thread(target=_beacon_sync_loop, name="scan3d-beacon", daemon=True)
    t.start()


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
    orig_glb_bytes: Optional[bytes] = None,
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

    if orig_glb_bytes and len(orig_glb_bytes) > 64:
        (scan_dir / "original.glb").write_bytes(orig_glb_bytes)

    if thumb_bgr is not None:
        h, w = thumb_bgr.shape[:2]
        scale = 320.0 / max(h, w, 1)
        th = cv2.resize(thumb_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", th, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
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
        "has_original_glb": (scan_dir / "original.glb").exists(),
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
def api_health(request: Request) -> Dict[str, Any]:
    dev = getattr(request.state, "device", None)
    tunnel_url, tunnel_ready, tunnel_provider = _get_live_tunnel_status()

    # Unauthenticated callers only receive minimal discovery info — zero internal metadata leaked!
    if dev is None:
        return {
            "ok": True,
            "app": "scan3d",
            "version": APP_VERSION,
            "auth_required": True,
            "authenticated": False,
            "tunnel_ready": tunnel_ready,
            "pages_url": GITHUB_PAGES_URL,
        }

    depth_ok = DepthEstimator.get_instance().available
    tripo_ok = LocalTripoSREngine.get_instance().available
    mvs_ok = colmap_openmvs_available()
    rembg_ok = RembgSegmenter.get_instance("fast").available
    tok = _get_hf_token()
    with _beacon_state_lock:
        beacon_synced = bool(_beacon_state["synced"] and _beacon_state["url"] == tunnel_url)
    if GATE_MANAGED and not beacon_synced and tunnel_url and BEACON_STATUS_PATH.exists():
        try:
            bs = json.loads(BEACON_STATUS_PATH.read_text(encoding="utf-8", errors="ignore"))
            beacon_synced = bool(bs.get("synced") and str(bs.get("url") or "").rstrip("/") == tunnel_url)
        except Exception:
            pass
    with _jobs_lock:
        active = sum(1 for j in _jobs.values() if j["status"] in ("queued", "processing"))
    pair_url = f"{GITHUB_PAGES_URL}?server={tunnel_url}" if tunnel_url else GITHUB_PAGES_URL
    return {
        "ok": True,
        "app": "scan3d",
        "version": APP_VERSION,
        "auth_required": True,
        "authenticated": True,
        "device": dev,
        "model_ready": tripo_ok or depth_ok,
        "triposr_ready": tripo_ok,
        "colmap_openmvs_ready": mvs_ok,
        "rembg_ready": rembg_ok,
        "depth_ready": depth_ok,
        "has_hf_token": bool(tok),
        "engines": ["ai3d", "photogrammetry", "turntable", "relief"],
        "tunnel_url": tunnel_url,
        "tunnel_ready": tunnel_ready,
        "tunnel_provider": tunnel_provider,
        "beacon_synced": beacon_synced,
        "pair_url": pair_url,
        "lan_url": f"http://{LAN_IP}:{PORT}",
        "tailscale_url": f"http://{TAILSCALE_IP}:{PORT}",
        "pages_url": GITHUB_PAGES_URL,
        "active_jobs": active,
        "scans_count": len(_list_scans()),
    }


@app.get("/api/info")
def api_info(request: Request) -> Dict[str, Any]:
    return api_health(request)


class AuthLoginRequest(BaseModel):
    key: str = Field(..., min_length=4, max_length=128)
    device_name: str = Field(default="", max_length=80)


@app.get("/api/auth/status")
def api_auth_status(request: Request) -> Dict[str, Any]:
    dev = getattr(request.state, "device", None)
    return {
        "auth_required": True,
        "authenticated": dev is not None,
        "device": dev,
    }


@app.post("/api/auth/login")
def api_auth_login(body: AuthLoginRequest, request: Request) -> JSONResponse:
    ip = _client_ip(request)
    allowed, retry_after = check_rate_limit(ip)
    if not allowed:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(retry_after)},
            content={"detail": f"Çok fazla hatalı anahtar denemesi. {retry_after} saniye sonra tekrar deneyin."},
        )

    sess = redeem_key_for_device(body.key, body.device_name, ip)
    if sess is None:
        return JSONResponse(
            status_code=401,
            content={"detail": "Geçersiz veya daha önce kullanılmış Kasa anahtarı."},
        )

    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    )
    resp = JSONResponse(
        content={
            "ok": True,
            "authenticated": True,
            "device_id": sess["device_id"],
            "device_name": sess["device_name"],
            "device_token": sess["device_token"],
        }
    )
    resp.set_cookie(
        key=COOKIE_NAME,
        value=sess["device_token"],
        max_age=COOKIE_MAX_AGE,
        path="/",
        httponly=True,
        samesite="lax",
        secure=is_https,
    )
    return resp


@app.post("/api/auth/logout")
def api_auth_logout(request: Request) -> JSONResponse:
    tok = _extract_device_token(request)
    revoke_device_by_token(tok)
    resp = JSONResponse(content={"ok": True, "authenticated": False})
    resp.delete_cookie(key=COOKIE_NAME, path="/")
    return resp


class SettingsUpdate(BaseModel):
    hf_token: Optional[str] = None


@app.get("/api/settings")
def api_get_settings() -> Dict[str, Any]:
    tok = _get_hf_token()
    hint = f"{tok[:5]}...{tok[-4:]}" if tok and len(tok) > 10 else ("" if not tok else "***")
    return {"has_hf_token": bool(tok), "hf_token_hint": hint}


@app.post("/api/settings")
def api_update_settings(body: SettingsUpdate) -> Dict[str, Any]:
    cfg = _load_config()
    if body.hf_token is not None:
        cfg["hf_token"] = body.hf_token.strip()
    _save_config(cfg)
    return api_get_settings()


@app.get("/api/mat/svg")
def api_mat_svg(download: int = 0) -> Response:
    svg = generate_calibration_mat_svg()
    headers = {"Cache-Control": "public, max-age=86400"}
    if download:
        headers["Content-Disposition"] = 'attachment; filename="Scan3D_Metrik_Mat_A4_1to1.svg"'
    return Response(content=svg.encode("utf-8"), media_type="image/svg+xml", headers=headers)


@app.get("/api/cloud/status")
def api_cloud_status(refresh: int = 0) -> Dict[str, Any]:
    providers = get_cloud_providers_status(force=bool(refresh))
    online_cnt = sum(1 for p in providers if p.get("online"))
    return {
        "providers": providers,
        "online_count": online_cnt,
        "total_count": len(providers),
        "has_hf_token": bool(_get_hf_token()),
    }


@app.post("/api/scale/detect")
async def api_scale_detect(
    file: UploadFile = File(...),
    ref_type: str = Form(default="auto"),
) -> Dict[str, Any]:
    raw = await file.read()
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Dosya çok büyük.")
    try:
        frame = decode_image_bytes(raw, max_side=1280)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    det = detect_scale_reference(frame.rgb, ref_type=ref_type)
    if det is None or not det.detected:
        return {
            "detected": False,
            "ref_type": ref_type,
            "message": "1 TL madeni para veya kredi kartı bulunamadı — nesnenin hemen yanına düz koyun.",
        }

    est_mm: Optional[float] = None
    try:
        fg_mask, _ = segment_foreground_mask(frame.rgb, quality="fast", threshold=0.38, suppress_glare=True)
        est_mm, _ = estimate_object_size_mm(fg_mask, det)
    except Exception:
        est_mm = None

    return det.to_dict(est_object_mm=est_mm)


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
        return {"detected": False, "markers": 0, "sharpness": round(frame.sharpness, 1)}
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
    raw_video: Optional[bytes],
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

        decoded: List[DecodedFrame] = []
        if raw_video:
            update(5, "360° telefon videosundan en net anahtar kareler çıkarılıyor...")
            target_kf = {"fast": 18, "balanced": 26, "high": 36}.get(params["quality"], 26)
            decoded = extract_keyframes_from_video(raw_video, target_frames=target_kf, max_side=1280)
        else:
            update(5, f"{len(raw_frames)} fotoğraf çözülüyor...")
            max_side = 1280 if mode == "photogrammetry" else 1024
            for idx, rb in enumerate(raw_frames):
                ang = angles[idx] if idx < len(angles) else None
                decoded.append(decode_image_bytes(rb, max_side=max_side, angle_deg=ang))

        bg_decoded = decode_image_bytes(raw_bg, max_side=1024) if raw_bg else None
        orig_glb_bytes: Optional[bytes] = None

        # Industrial Scale Reference Detection (OPT-IN: default "none", works seamlessly with zero coin/card!)
        scale_ref_mode = str(params.get("scale_ref") or "none").strip().lower()
        auto_level_on = bool(params.get("auto_level", False))
        clean_bg_on = bool(params.get("clean_bg", False))
        scale_meta: Optional[Dict[str, Any]] = None
        ref_excl_masks: List[Optional[np.ndarray]] = [None] * len(decoded)
        effective_target_mm = float(params["target_size_mm"])

        if scale_ref_mode != "none" and decoded and mode in ("ai3d", "photogrammetry", "orbit", "relief", "instant"):
            update(9, "1 TL / Kredi Kartı metrik ölçek referansı aranıyor...")
            est_samples: List[float] = []
            best_det = None
            for idx, fr in enumerate(decoded[:6]):
                det = detect_scale_reference(fr.rgb, ref_type=scale_ref_mode)
                if det is not None and det.detected:
                    excl = build_reference_exclusion_mask(fr.rgb.shape[:2], det, margin_px=8)
                    ref_excl_masks[idx] = excl
                    try:
                        fg_m, _ = segment_foreground_mask(fr.rgb, quality="hq" if clean_bg_on else "fast", threshold=0.38, suppress_glare=clean_bg_on)
                        est_mm, _ = estimate_object_size_mm(fg_m, det)
                        if est_mm is not None and 12.0 <= est_mm <= 1000.0:
                            est_samples.append(est_mm)
                    except Exception:
                        pass
                    if best_det is None or det.confidence > best_det.confidence:
                        best_det = det
            if best_det is not None:
                if est_samples:
                    effective_target_mm = float(np.median(est_samples))
                scale_meta = best_det.to_dict(est_object_mm=effective_target_mm if est_samples else None)

        # Resolve dual-profile AI3D selection cleanly:
        #   - 'color_local': exact BRIA RMBG-1.4 (1024px) + Local Kasa TripoSR colored watertight pipeline (unlimited, zero cloud wait)
        #   - 'hq_geometry': exact crisp colorless geometry champions (4-view Hunyuan3D-2mv / 1-view Hi3DGen, zero smeared color projection)
        #   - 'custom': user-chosen individual engine from Advanced Settings
        ai_provider = str(params.get("ai_provider") or "auto").strip()
        raw_profile = str(params.get("scan_profile") or "").strip().lower()
        if raw_profile in ("color_local", "hq_geometry", "custom"):
            effective_profile = raw_profile
        elif ai_provider == "local_triposr":
            effective_profile = "color_local"
        elif ai_provider == "hq_geometry":
            effective_profile = "hq_geometry"
        else:
            effective_profile = "custom"

        # Prepare glossy-desk-cleaned isolated views ONLY for cloud AI3D (TripoSR runs BRIA RMBG-1.4 natively on best frame)
        isolated_views: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
        precleaned_cloud_rgbs: Optional[List[np.ndarray]] = None
        if mode == "ai3d" and decoded and effective_profile != "color_local":
            seg_q = "hq" if clean_bg_on else "fast"
            need_preclean = clean_bg_on or any(m is not None for m in ref_excl_masks)
            if need_preclean:
                update(13, "BRIA RMBG-1.4 (1024px) parlak zemin, yansıma ve ölçek referansını ayırıyor...")
                precleaned_cloud_rgbs = []
                for idx, fr in enumerate(decoded[:6]):
                    work_rgb = fr.rgb
                    excl_m = ref_excl_masks[idx] if idx < len(ref_excl_masks) else None
                    if excl_m is not None:
                        # Erase 1 TL / credit card before segmentation so AI 3D never welds it to the object
                        det_i = detect_scale_reference(work_rgb, ref_type=scale_ref_mode)
                        if det_i is not None and det_i.detected:
                            work_rgb = erase_reference_from_rgb(work_rgb, det_i)
                    try:
                        pil_iso, alpha_iso = prepare_isolated_object_image(
                            work_rgb,
                            foreground_ratio=0.86,
                            bg_color=(245, 245, 245),
                            out_size=1024,
                            seg_quality=seg_q,
                            exclude_mask=excl_m,
                            suppress_glare=clean_bg_on,
                        )
                        precleaned_cloud_rgbs.append(np.asarray(pil_iso, dtype=np.uint8))
                        isolated_views.append((work_rgb, alpha_iso))
                    except Exception:
                        precleaned_cloud_rgbs.append(work_rgb)
                        isolated_views.append((work_rgb, None))

        if mode == "ai3d":
            hf_tok = _get_hf_token(params.get("hf_token"))

            if effective_profile == "color_local" or ai_provider == "local_triposr":
                mesh = LocalTripoSREngine.get_instance().reconstruct(
                    decoded,
                    quality=params["quality"],
                    target_size_mm=effective_target_mm,
                    smooth_iters=params["smooth_iters"],
                    progress_cb=update,
                    exclude_mask=ref_excl_masks[0] if ref_excl_masks else None,
                    suppress_glare=clean_bg_on,
                )
                mesh.metadata["scan_profile"] = "color_local"
                mesh.metadata["frames_submitted"] = len(decoded)
            else:
                cloud_prov = "hq_geometry" if effective_profile == "hq_geometry" else ai_provider
                try:
                    raw_mesh, ext, p_meta = run_cloud_ai_3d(
                        decoded,
                        provider=cloud_prov,
                        quality=params["quality"],
                        hf_token=hf_tok,
                        progress_cb=update,
                        precleaned_rgbs=precleaned_cloud_rgbs,
                    )
                    update(84, f"{p_meta['provider']} 3D ağı işleniyor...")
                    tmp_f = Path(tempfile.mkdtemp(prefix="scan3d_imp_"))
                    try:
                        mpath = tmp_f / f"cloud_out{ext}"
                        mpath.write_bytes(raw_mesh)
                        max_f = {"fast": 65000, "balanced": 95000, "high": 140000}.get(params["quality"], 95000)
                        mesh, orig_glb_bytes = load_external_mesh(
                            str(mpath),
                            target_max_mm=effective_target_mm,
                            max_faces=max_f,
                            y_up_to_z_up=True,
                            keep_main_component=True,
                            close_holes=True,
                        )
                        mesh.metadata = {
                            "engine": "cloud_sota_ai3d",
                            "scan_profile": effective_profile,
                            **p_meta,
                        }
                    finally:
                        shutil.rmtree(tmp_f, ignore_errors=True)
                except Exception as cloud_err:
                    # Seamless automatic fallback to 100% LOCAL TripoSR CPU — NEVER fails on ZeroGPU quota!
                    if LocalTripoSREngine.get_instance().available:
                        reason_short = str(cloud_err)[:220]
                        update(18, "Bulut GPU kotası/erişimi yok — Yerel Kasa TripoSR 360° AI motoruna geçiliyor (~2-3 dk)...")
                        mesh = LocalTripoSREngine.get_instance().reconstruct(
                            decoded,
                            quality=params["quality"],
                            target_size_mm=effective_target_mm,
                            smooth_iters=params["smooth_iters"],
                            progress_cb=update,
                            exclude_mask=ref_excl_masks[0] if ref_excl_masks else None,
                            suppress_glare=clean_bg_on,
                        )
                        mesh.metadata["scan_profile"] = effective_profile
                        mesh.metadata["fallback_from"] = effective_profile
                        mesh.metadata["frames_submitted"] = len(decoded)
                        mesh.metadata["cloud_fallback_reason"] = reason_short
                    else:
                        raise cloud_err

        elif mode in ("photogrammetry", "orbit"):
            if colmap_openmvs_available() and len(decoded) >= 5:
                mesh, orig_glb_bytes = reconstruct_colmap_openmvs(
                    decoded,
                    quality=params["quality"],
                    target_size_mm=effective_target_mm,
                    mask_background=bool(params.get("mask_bg", False)),
                    progress_cb=update,
                )
            else:
                raise ValueError("COLMAP + OpenMVS fotogrametri için en az 5 fotoğraf veya 360° video gereklidir.")

        elif mode == "turntable":
            mesh = reconstruct_turntable(
                decoded,
                bg_frame=bg_decoded,
                quality=params["quality"],
                smooth_iters=params["smooth_iters"],
                progress_cb=update,
            )

        elif mode in ("relief", "instant"):
            mesh = reconstruct_instant_depth(
                decoded,
                quality=params["quality"],
                target_size_mm=effective_target_mm,
                depth_scale_mm=params["depth_scale_mm"],
                base_thickness_mm=params["base_thickness_mm"],
                mask_mode=params["mask_mode"],
                bg_cutoff=params["bg_cutoff"],
                solid_mode=params["solid_mode"],
                smooth_iters=params["smooth_iters"],
                progress_cb=update,
            )
        else:
            raise ValueError(f"Bilinmeyen tarama modu: {mode}")

        # Safe Post-Processing ("Do No Harm"): preserve crisp geometry & original PBR GLB!
        has_cloud_pbr = bool(orig_glb_bytes and mesh.metadata.get("textured") is True)
        is_hq_geom_pure = bool(
            mode == "ai3d"
            and effective_profile == "hq_geometry"
            and mesh.metadata.get("engine") == "cloud_sota_ai3d"
        )

        if auto_level_on and mode in ("ai3d", "photogrammetry", "orbit"):
            update(92, "Endüstriyel eksen & taban doğrultma (Auto-Level) uygulanıyor...")
            mesh, lvl_info = auto_level_mesh(mesh)
            if lvl_info.get("applied"):
                mesh.metadata["auto_level"] = lvl_info
                if not has_cloud_pbr:
                    orig_glb_bytes = None

        # Only run heuristic view-color projection when explicitly opted-in — NEVER smear onto crisp 'hq_geometry' models!
        if (
            mode == "ai3d"
            and bool(params.get("color_projection", False))
            and not is_hq_geom_pure
            and decoded
            and mesh_colors_are_flat(mesh)
        ):
            update(95, "Temiz maskeli çoklu açı renk projeksiyonu uygulanıyor...")
            proj_views = list(isolated_views)
            if not proj_views:
                for fr in decoded[:4]:
                    try:
                        _, alpha_m = segment_foreground_mask(fr.rgb, quality="hq", threshold=0.38, suppress_glare=True)
                        proj_views.append((fr.rgb, alpha_m))
                    except Exception:
                        proj_views.append((fr.rgb, None))
            mesh = project_colors_from_frames(mesh, decoded, isolated_views=proj_views)
            mesh.metadata["color_projected"] = True
            orig_glb_bytes = None

        # Preserve crisp cloud PBR GLBs & pure 'hq_geometry' GLBs untouched (Studio Repair button remains available anytime)
        if mode in ("ai3d", "photogrammetry", "orbit") and not has_cloud_pbr and not is_hq_geom_pure:
            st_pre = analyze_mesh(mesh)
            if not st_pre["watertight"] or st_pre["non_manifold_edges"] > 0:
                update(97, "Non-manifold kenarlar ve açık yüzeyler onarılıyor...")
                mesh = repair_non_manifold_and_watertight(mesh, allow_voxel_fallback=False)
                orig_glb_bytes = None

        if scale_meta is not None:
            mesh.metadata["scale_reference"] = scale_meta
            if scale_meta.get("est_object_mm"):
                mesh = rescale_mesh(mesh, target_max_mm=float(scale_meta["est_object_mm"]))

        if len(mesh.faces) > 150000:
            mesh = qem_simplify_mesh(mesh, target_faces=120000)

        elapsed = time.perf_counter() - t0
        meta = _save_scan(
            scan_id=scan_id,
            name=name,
            mode=mode,
            mesh=mesh,
            thumb_bgr=decoded[0].bgr if decoded else None,
            orig_glb_bytes=orig_glb_bytes,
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
    files: Optional[List[UploadFile]] = File(default=None),
    video: Optional[UploadFile] = File(default=None),
    bg_file: Optional[UploadFile] = File(default=None),
    mode: str = Form(default="ai3d"),
    scan_profile: str = Form(default=""),
    ai_provider: str = Form(default="auto"),
    hf_token: str = Form(default=""),
    name: str = Form(default=""),
    quality: str = Form(default="balanced"),
    target_size_mm: float = Form(default=100.0),
    depth_scale_mm: float = Form(default=28.0),
    base_thickness_mm: float = Form(default=4.0),
    mask_mode: str = Form(default="auto"),
    mask_bg: int = Form(default=1),
    bg_cutoff: float = Form(default=0.25),
    solid_mode: str = Form(default="flat_back"),
    smooth_iters: int = Form(default=3),
    scale_ref: str = Form(default="none"),
    auto_level: int = Form(default=0),
    clean_bg: int = Form(default=0),
    color_projection: int = Form(default=0),
    angles_json: str = Form(default="[]"),
) -> JSONResponse:
    if mode not in ("ai3d", "photogrammetry", "orbit", "turntable", "relief", "instant"):
        raise HTTPException(status_code=400, detail="Geçersiz tarama modu.")
    if quality not in ("fast", "balanced", "high"):
        quality = "balanced"

    raw_video: Optional[bytes] = None
    if video is not None:
        vdata = await video.read()
        if vdata:
            if len(vdata) > MAX_VIDEO_BYTES:
                raise HTTPException(status_code=413, detail="Video boyutu 120 MB sınırını aşıyor.")
            raw_video = vdata

    raw_frames: List[bytes] = []
    if files:
        if len(files) > MAX_FRAMES:
            raise HTTPException(status_code=400, detail=f"En fazla {MAX_FRAMES} fotoğraf yüklenebilir.")
        for f in files:
            data = await f.read()
            if not data:
                continue
            if len(data) > MAX_FILE_BYTES:
                raise HTTPException(status_code=413, detail="Fotoğraf boyutu 14 MB sınırını aşıyor.")
            raw_frames.append(data)

    if not raw_frames and not raw_video:
        raise HTTPException(status_code=400, detail="En az 1 fotoğraf veya 360° video yükleyin.")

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
        "scan_profile": scan_profile.strip().lower(),
        "ai_provider": ai_provider,
        "hf_token": hf_token.strip() or None,
        "quality": quality,
        "target_size_mm": float(np.clip(target_size_mm, 15.0, 500.0)),
        "depth_scale_mm": float(np.clip(depth_scale_mm, 2.0, 180.0)),
        "base_thickness_mm": float(np.clip(base_thickness_mm, 1.0, 40.0)),
        "mask_mode": mask_mode if mask_mode in ("auto", "full", "threshold") else "auto",
        "mask_bg": bool(mask_bg),
        "bg_cutoff": float(np.clip(bg_cutoff, 0.0, 0.92)),
        "solid_mode": solid_mode if solid_mode in ("flat_back", "symmetric_3d") else "flat_back",
        "smooth_iters": int(np.clip(smooth_iters, 0, 12)),
        "scale_ref": scale_ref if scale_ref in ("none", "auto", "coin_1tl", "credit_card") else "none",
        "auto_level": bool(auto_level),
        "clean_bg": bool(clean_bg),
        "color_projection": bool(color_projection),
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
        raw_video,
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
    action: str = Field(..., pattern="^(rescale|trim_base|smooth|decimate|rename|auto_level|lay_flat|rotate|repair_watertight|undo)$")
    scale_factor: Optional[float] = None
    target_max_mm: Optional[float] = None
    cut_height_mm: Optional[float] = None
    iterations: Optional[int] = None
    max_faces: Optional[int] = None
    name: Optional[str] = None
    normal: Optional[List[float]] = None
    rx_deg: Optional[float] = None
    ry_deg: Optional[float] = None
    rz_deg: Optional[float] = None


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

    prev_npz = scan_dir / "mesh_prev.npz"
    cur_npz = scan_dir / "mesh.npz"
    if body.action == "undo":
        if not prev_npz.exists():
            raise HTTPException(status_code=400, detail="Geri alınacak önceki adım bulunamadı.")
        shutil.copy2(prev_npz, cur_npz)
        prev_npz.unlink(missing_ok=True)
        mesh = _load_mesh(scan_dir)
        (scan_dir / "preview.sc3d").write_bytes(export_preview_bin(mesh))
        meta["stats"] = analyze_mesh(mesh)
        meta["can_undo"] = False
        meta["revision"] = int(meta.get("revision", 1)) + 1
        mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    # Save 1-step Undo snapshot before any geometry edit!
    if cur_npz.exists():
        shutil.copy2(cur_npz, prev_npz)
        meta["can_undo"] = True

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
        mesh = qem_simplify_mesh(mesh, target_faces=mf)
    elif body.action == "auto_level":
        mesh, lvl_info = auto_level_mesh(mesh, max_correction_deg=45.0, force=True)
        meta.setdefault("engine_meta", {})["auto_level"] = lvl_info
    elif body.action == "lay_flat":
        if not body.normal or len(body.normal) != 3:
            raise HTTPException(status_code=400, detail="Yüzey normali [nx, ny, nz] gereklidir.")
        mesh = lay_flat_on_normal(mesh, body.normal)
    elif body.action == "rotate":
        mesh = rotate_mesh_euler(
            mesh,
            rx_deg=float(body.rx_deg or 0.0),
            ry_deg=float(body.ry_deg or 0.0),
            rz_deg=float(body.rz_deg or 0.0),
        )
    elif body.action == "repair_watertight":
        mesh = repair_non_manifold_and_watertight(mesh, allow_voxel_fallback=True)

    # Invalidate original.glb if geometry changed so GLB export reflects edited geometry
    orig_glb = scan_dir / "original.glb"
    if orig_glb.exists():
        orig_glb.unlink(missing_ok=True)
        meta["has_original_glb"] = False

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
    base_name = _safe_filename(meta.get("name", scan_id))

    # Preserve lossless original PBR-textured GLB if geometry wasn't altered!
    if fmt == "glb" and (scan_dir / "original.glb").exists():
        blob = (scan_dir / "original.glb").read_bytes()
        return Response(
            content=blob,
            media_type="model/gltf-binary",
            headers={
                "Content-Disposition": f'attachment; filename="{base_name}.glb"',
                "Content-Length": str(len(blob)),
            },
        )

    mesh = _load_mesh(scan_dir)
    if fmt == "stl":
        blob = export_stl_binary(mesh, header_text=f"Scan3D v2 {base_name} (mm)")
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


_NO_CACHE_EXTS = {".html", ".js", ".css", ".webmanifest"}


@app.get("/_internal/idle-status")
def internal_idle_status(request: Request) -> Dict[str, Any]:
    if not GATE_SECRET or request.headers.get("x-scan3d-gate-secret", "") != GATE_SECRET:
        raise HTTPException(status_code=404, detail="Not found")
    with _jobs_lock:
        active = sum(1 for j in _jobs.values() if j["status"] in ("queued", "processing"))
    return {"ok": True, "active_jobs": active}


@app.get("/")
def serve_index():
    idx = DOCS_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Frontend henüz derlenmedi.")
    return FileResponse(
        idx,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache, must-revalidate"},
    )


@app.get("/{filepath:path}")
def serve_static(filepath: str):
    if filepath.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint bulunamadı.")
    clean = (DOCS_DIR / filepath).resolve()
    if DOCS_DIR.resolve() not in clean.parents and clean != DOCS_DIR.resolve():
        raise HTTPException(status_code=403, detail="Erişim reddedildi.")
    if clean.is_file():
        hdrs = {"Cache-Control": "no-cache, must-revalidate"} if clean.suffix.lower() in _NO_CACHE_EXTS else None
        return FileResponse(clean, headers=hdrs)
    idx = DOCS_DIR / "index.html"
    if idx.exists():
        return FileResponse(
            idx,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )
    raise HTTPException(status_code=404, detail="Dosya bulunamadı.")
