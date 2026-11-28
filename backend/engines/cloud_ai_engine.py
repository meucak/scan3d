"""State-of-the-Art Cloud GPU 3D Model Pool (Hunyuan3D-2mv/2.1/2, Hi3DGen, TRELLIS.2/TRELLIS)."""
from __future__ import annotations

import inspect
import json
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .image_utils import DecodedFrame

_STATUS_LOCK = threading.Lock()
_STATUS_CACHE: Dict = {"ts": 0.0, "providers": []}

PROVIDER_CATALOG = [
    {"id": "hunyuan21", "repo": "tencent/Hunyuan3D-2.1", "name": "Hunyuan3D-2.1", "multiview": True, "pbr_texture": True},
    {"id": "hunyuan2mv", "repo": "tencent/Hunyuan3D-2mv", "name": "Hunyuan3D-2mv", "multiview": True, "pbr_texture": True},
    {"id": "trellis2", "repo": "microsoft/TRELLIS.2", "name": "Microsoft TRELLIS.2", "multiview": False, "pbr_texture": True},
    {"id": "triposg", "repo": "VAST-AI/TripoSG", "name": "VAST-AI TripoSG", "multiview": False, "pbr_texture": True},
    {"id": "trellis", "repo": "trellis-community/TRELLIS", "name": "TRELLIS Multi-View", "multiview": True, "pbr_texture": True},
    {"id": "hi3dgen", "repo": "Stable-X/Hi3DGen", "name": "Stable-X Hi3DGen", "multiview": False, "pbr_texture": False},
]


def get_cloud_providers_status(force: bool = False) -> List[Dict]:
    """Query live HuggingFace Space availability with 5-minute in-memory caching (zero idle overhead)."""
    now = time.monotonic()
    with _STATUS_LOCK:
        if not force and _STATUS_CACHE["providers"] and (now - _STATUS_CACHE["ts"]) < 300.0:
            return list(_STATUS_CACHE["providers"])

    out: List[Dict] = []
    for item in PROVIDER_CATALOG:
        rec = dict(item)
        rec["online"] = False
        rec["stage"] = "UNKNOWN"
        rec["hardware"] = "zero-a10g"
        try:
            req = urllib.request.Request(
                f"https://huggingface.co/api/spaces/{item['repo']}",
                headers={"User-Agent": "Scan3D/2.5"},
            )
            with urllib.request.urlopen(req, timeout=3.5) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                rt = data.get("runtime") or {}
                stage = str(rt.get("stage") or "UNKNOWN")
                rec["stage"] = stage
                rec["online"] = stage == "RUNNING"
                rec["hardware"] = str((rt.get("hardware") or {}).get("current") or "zero-a10g")
        except Exception:
            rec["stage"] = "UNREACHABLE"
        out.append(rec)

    with _STATUS_LOCK:
        _STATUS_CACHE["ts"] = now
        _STATUS_CACHE["providers"] = out
    return list(out)


def _make_client(repo: str, hf_token: Optional[str], timeout: float = 240.0):
    """Instantiate gradio_client.Client safely across gradio_client v1.x (hf_token) and v2.x (token)."""
    from gradio_client import Client

    params = inspect.signature(Client.__init__).parameters
    kwargs: Dict = {"verbose": False}
    if "httpx_kwargs" in params:
        kwargs["httpx_kwargs"] = {"timeout": timeout}
    tok = (hf_token or "").strip() or None
    if "hf_token" in params:
        kwargs["hf_token"] = tok
    elif "token" in params:
        kwargs["token"] = tok
    return Client(repo, **kwargs)


def _is_zerogpu_quota_error(msg: str) -> bool:
    low = msg.lower()
    return (
        "zerogpu" in low
        or "quota" in low
        or "runs limit" in low
        or "authenticate with a hugging face token" in low
    )


PROVIDER_MIN_DURATION = {
    "hunyuan2mv": 40,
    "hi3dgen": 60,
    "hunyuan2": 60,
    "hunyuan21": 60,
    "trellis": 120,
    "trellis2": 120,
    "triposg": 180,
}


def _should_abort_on_quota_error(
    msg: str,
    current_duration: int,
    remaining_durations: List[int],
) -> bool:
    """
    Quota-aware ZeroGPU failover decision:
    If a heavy 180s Space fails due to quota, DO NOT abort if a lighter 40s/60s Space
    (like Hunyuan3D-2mv or Hi3DGen) is still queued behind it — unless remaining quota is explicitly 0s!
    """
    low = str(msg or "").lower()
    explicit_zero = (
        "0s left" in low
        or "0 seconds left" in low
        or "0s remaining" in low
        or "authenticate with a hugging face token" in low
    )
    if not remaining_durations:
        return True
    lighter_available = min(remaining_durations) < current_duration
    if lighter_available and not explicit_zero:
        return False
    return True


def _extract_filepath(item) -> Optional[str]:
    """Normalize Gradio return payload (str | dict{'path'|'value'|'url'}) to local file path."""
    if item is None:
        return None
    if isinstance(item, str) and os.path.exists(item):
        return item
    if isinstance(item, dict):
        for key in ("value", "path", "name"):
            val = item.get(key)
            if isinstance(val, str) and os.path.exists(val):
                return val
            if isinstance(val, dict):
                sub = _extract_filepath(val)
                if sub:
                    return sub
    if isinstance(item, (list, tuple)):
        for sub in item:
            p = _extract_filepath(sub)
            if p:
                return p
    return None


def _run_hi3dgen(img_paths: List[str], hf_token: Optional[str], quality: str, report: Callable[[int, str], None]) -> Tuple[str, Dict]:
    from gradio_client import handle_file

    report(22, "Stable-X Hi3DGen GPU bağlanıyor...")
    client = _make_client("Stable-X/Hi3DGen", hf_token)
    report(34, "Hi3DGen ön plan ayrıştırma ve normal köprüsü...")
    prep = client.predict(image=handle_file(img_paths[0]), api_name="/preprocess_image")
    prep_path = _extract_filepath(prep) or img_paths[0]
    steps = 25 if quality == "fast" else (35 if quality == "balanced" else 50)
    report(50, f"Hi3DGen yüksek çözünürlüklü 3D ağ üretiliyor ({steps} adım)...")
    res = client.predict(
        image=handle_file(prep_path),
        seed=0,
        ss_guidance_strength=3.0,
        ss_sampling_steps=steps,
        slat_guidance_strength=3.0,
        slat_sampling_steps=6,
        api_name="/generate_3d",
    )
    mesh_path = _extract_filepath(res[3] if len(res) > 3 else None) or _extract_filepath(res[2] if len(res) > 2 else None) or _extract_filepath(res)
    if not mesh_path:
        raise RuntimeError("Hi3DGen mesh dosyası döndürmedi.")
    return mesh_path, {"provider": "Stable-X/Hi3DGen", "multiview": False, "views": 1}


def _run_hunyuan_2mv(img_paths: List[str], hf_token: Optional[str], quality: str, report: Callable[[int, str], None]) -> Tuple[str, Dict]:
    from gradio_client import handle_file

    report(22, "Tencent Hunyuan3D-2mv (Çoklu Açı GPU) bağlanıyor...")
    client = _make_client("tencent/Hunyuan3D-2mv", hf_token)
    octree = 192 if quality == "fast" else (256 if quality == "balanced" else 320)
    steps = 5 if quality == "fast" else (8 if quality == "balanced" else 15)
    f0 = handle_file(img_paths[0])
    f1 = handle_file(img_paths[1]) if len(img_paths) >= 2 else None
    f2 = handle_file(img_paths[2]) if len(img_paths) >= 3 else None
    f3 = handle_file(img_paths[3]) if len(img_paths) >= 4 else None

    kwargs = {
        "caption": None,
        "image": None,
        "mv_image_front": f0,
        "mv_image_back": f1,
        "mv_image_left": f2,
        "mv_image_right": f3,
        "steps": steps,
        "guidance_scale": 5.0,
        "seed": 1234,
        "octree_resolution": octree,
        "check_box_rembg": True,
        "num_chunks": 8000,
        "randomize_seed": False,
    }
    n_views = min(len(img_paths), 4)
    report(48, f"Hunyuan3D-2mv 360° PBR 3D üretiliyor ({n_views} açı)...")
    tex_err = None
    try:
        res = client.predict(**kwargs, api_name="/generation_all")
        mesh_path = _extract_filepath(res[1] if isinstance(res, (list, tuple)) and len(res) > 1 else None) or _extract_filepath(res[0] if isinstance(res, (list, tuple)) else res)
        textured = True
    except Exception as exc:
        # /generation_all reserves 90s GPU; if 90s quota/runtime fails, ALWAYS try 40s /shape_generation!
        tex_err = str(exc).replace("\n", " ")[:140]
        report(56, "Hunyuan3D-2mv 90sn PBR adımı atlandı — 40sn keskin 4-açı geometri deneniyor...")
        res = client.predict(**kwargs, api_name="/shape_generation")
        mesh_path = _extract_filepath(res[0] if isinstance(res, (list, tuple)) else res)
        textured = False
    if not mesh_path:
        raise RuntimeError("Hunyuan3D-2mv mesh dosyası döndürmedi.")
    meta = {"provider": "tencent/Hunyuan3D-2mv", "multiview": n_views > 1, "views": n_views, "textured": textured}
    if tex_err:
        meta["texture_fallback_reason"] = tex_err
    return mesh_path, meta


def _run_hunyuan_21(img_paths: List[str], hf_token: Optional[str], quality: str, report: Callable[[int, str], None]) -> Tuple[str, Dict]:
    from gradio_client import handle_file

    report(22, "Tencent Hunyuan3D-2.1 (PBR Doku + 3D) bağlanıyor...")
    client = _make_client("tencent/Hunyuan3D-2.1", hf_token)
    steps = 15 if quality == "fast" else (25 if quality == "balanced" else 35)
    octree = 192 if quality == "fast" else (256 if quality == "balanced" else 320)

    # Hunyuan3D-2.1 Space runs with MV_MODE=False (single-image input required on `image`, never `image=None`!)
    kwargs = {
        "image": handle_file(img_paths[0]),
        "mv_image_front": None,
        "mv_image_back": None,
        "mv_image_left": None,
        "mv_image_right": None,
        "steps": steps,
        "guidance_scale": 5.0,
        "seed": 1234,
        "octree_resolution": octree,
        "check_box_rembg": True,
        "num_chunks": 8000,
        "randomize_seed": False,
    }
    report(48, "Hunyuan3D-2.1 PBR dokulu 3D model sentezleniyor...")
    textured = True
    tex_err = None
    try:
        res = client.predict(**kwargs, api_name="/generation_all")
        mesh_path = _extract_filepath(res[1] if isinstance(res, (list, tuple)) and len(res) > 1 else None) or _extract_filepath(res[0] if isinstance(res, (list, tuple)) else res)
    except Exception as exc:
        # /generation_all reserves 180s GPU; always try 60s /shape_generation before giving up!
        tex_err = str(exc).replace("\n", " ")[:140]
        textured = False
        report(56, "Hunyuan3D-2.1 180sn PBR atlandı — 60sn geometri deneniyor...")
        res = client.predict(**kwargs, api_name="/shape_generation")
        mesh_path = _extract_filepath(res[0] if isinstance(res, (list, tuple)) else res)
    if not mesh_path:
        raise RuntimeError("Hunyuan3D-2.1 mesh dosyası döndürmedi.")
    meta = {"provider": "tencent/Hunyuan3D-2.1", "multiview": False, "views": 1, "textured": textured}
    if tex_err:
        meta["texture_fallback_reason"] = tex_err
    return mesh_path, meta


def _run_hunyuan_2(img_paths: List[str], hf_token: Optional[str], quality: str, report: Callable[[int, str], None]) -> Tuple[str, Dict]:
    from gradio_client import handle_file

    report(22, "Tencent Hunyuan3D-2 bağlanıyor...")
    client = _make_client("tencent/Hunyuan3D-2", hf_token)
    steps = 15 if quality == "fast" else 25
    report(48, "Hunyuan3D-2 3D şekil üretiliyor...")
    res = client.predict(
        caption=None,
        image=handle_file(img_paths[0]),
        mv_image_front=None,
        mv_image_back=None,
        mv_image_left=None,
        mv_image_right=None,
        steps=steps,
        guidance_scale=5.0,
        seed=1234,
        octree_resolution=256,
        check_box_rembg=True,
        num_chunks=8000,
        randomize_seed=False,
        api_name="/shape_generation",
    )
    mesh_path = _extract_filepath(res[0])
    if not mesh_path:
        raise RuntimeError("Hunyuan3D-2 mesh dosyası döndürmedi.")
    return mesh_path, {"provider": "tencent/Hunyuan3D-2", "multiview": False, "views": 1}


def _run_trellis2(img_paths: List[str], hf_token: Optional[str], quality: str, report: Callable[[int, str], None]) -> Tuple[str, Dict]:
    from gradio_client import handle_file

    report(20, "Microsoft TRELLIS.2 (PBR 3D) oturumu açılıyor...")
    client = _make_client("microsoft/TRELLIS.2", hf_token)
    client.predict(api_name="/start_session")
    prep = client.predict(input=handle_file(img_paths[0]), api_name="/preprocess_image")
    prep_path = _extract_filepath(prep) or img_paths[0]
    res_str = "512" if quality == "fast" else "1024"
    report(48, f"Microsoft TRELLIS.2 3D yapı sentezleniyor ({res_str}px)...")
    client.predict(image=handle_file(prep_path), seed=0, resolution=res_str, api_name="/image_to_3d")
    report(74, "TRELLIS.2 PBR dokulu GLB çıkarılıyor...")
    out = client.predict(decimation_target=120000, texture_size=1024 if quality == "fast" else 2048, api_name="/extract_glb")
    mesh_path = _extract_filepath(out[1] if len(out) > 1 else None) or _extract_filepath(out[0])
    if not mesh_path:
        raise RuntimeError("TRELLIS.2 GLB döndürmedi.")
    return mesh_path, {"provider": "microsoft/TRELLIS.2", "multiview": False, "views": 1}


def _run_trellis_comm(img_paths: List[str], hf_token: Optional[str], quality: str, report: Callable[[int, str], None]) -> Tuple[str, Dict]:
    from gradio_client import handle_file

    report(20, "TRELLIS (Tek/Çoklu Açı PBR) bağlanıyor...")
    client = _make_client("trellis-community/TRELLIS", hf_token)
    client.predict(api_name="/start_session")
    prep0 = client.predict(image=handle_file(img_paths[0]), api_name="/preprocess_image")
    prep0_path = _extract_filepath(prep0) or img_paths[0]

    if len(img_paths) > 1:
        gallery = [{"image": handle_file(p)} for p in img_paths[:6]]
        prep_g = client.predict(images=gallery, api_name="/preprocess_images")
        n_views = min(len(img_paths), 6)
        report(50, f"TRELLIS {n_views} açıdan dokulu 3D ağ üretiyor...")
        out = client.predict(
            image=handle_file(prep0_path),
            multiimages=prep_g,
            seed=0,
            ss_guidance_strength=7.5,
            ss_sampling_steps=12,
            slat_guidance_strength=3.0,
            slat_sampling_steps=12,
            multiimage_algo="stochastic",
            mesh_simplify=0.95,
            texture_size=1024,
            api_name="/generate_and_extract_glb",
        )
    else:
        n_views = 1
        report(50, "TRELLIS dokulu 3D model üretiyor...")
        out = client.predict(
            image=handle_file(prep0_path),
            multiimages=[],
            seed=0,
            ss_guidance_strength=7.5,
            ss_sampling_steps=12,
            slat_guidance_strength=3.0,
            slat_sampling_steps=12,
            multiimage_algo="stochastic",
            mesh_simplify=0.95,
            texture_size=1024,
            api_name="/generate_and_extract_glb",
        )
    mesh_path = _extract_filepath(out[2] if len(out) > 2 else None) or _extract_filepath(out[1] if len(out) > 1 else None)
    if not mesh_path:
        raise RuntimeError("TRELLIS GLB döndürmedi.")
    return mesh_path, {"provider": "trellis-community/TRELLIS", "multiview": n_views > 1, "views": n_views}


def _run_triposg(img_paths: List[str], hf_token: Optional[str], quality: str, report: Callable[[int, str], None]) -> Tuple[str, Dict]:
    from gradio_client import handle_file

    report(20, "VAST-AI TripoSG (Keskin 3D + PBR Doku) bağlanıyor...")
    client = _make_client("VAST-AI/TripoSG", hf_token)
    try:
        client.predict(api_name="/start_session")
    except Exception:
        pass
    report(32, "TripoSG nesne ayrıştırma...")
    seg = client.predict(image=handle_file(img_paths[0]), api_name="/run_segmentation")
    seg_path = _extract_filepath(seg) or img_paths[0]
    steps = 28 if quality == "fast" else (40 if quality == "balanced" else 50)
    report(52, f"TripoSG yüksek hassasiyetli 3D geometri üretiliyor ({steps} adım)...")
    shape_res = client.predict(
        image=handle_file(seg_path),
        seed=0,
        num_inference_steps=steps,
        guidance_scale=7.0,
        simplify=True,
        target_face_num=100000,
        api_name="/image_to_3d",
    )
    shape_path = _extract_filepath(shape_res)
    if not shape_path:
        raise RuntimeError("TripoSG mesh dosyası döndürmedi.")

    textured = False
    mesh_path = shape_path
    try:
        report(74, "TripoSG PBR doku giydiriliyor...")
        tex_res = client.predict(
            image=handle_file(seg_path),
            mesh_path=handle_file(shape_path),
            seed=0,
            api_name="/run_texture",
        )
        t_path = _extract_filepath(tex_res)
        if t_path:
            mesh_path = t_path
            textured = True
    except Exception as exc:
        if _is_zerogpu_quota_error(str(exc)):
            raise
    return mesh_path, {"provider": "VAST-AI/TripoSG", "multiview": False, "views": 1, "textured": textured}


PROVIDERS = {
    "hi3dgen": _run_hi3dgen,
    "hunyuan2mv": _run_hunyuan_2mv,
    "hunyuan21": _run_hunyuan_21,
    "hunyuan2": _run_hunyuan_2,
    "trellis2": _run_trellis2,
    "trellis": _run_trellis_comm,
    "triposg": _run_triposg,
}


def resolve_provider_order(provider: str, n_frames: int, has_token: bool) -> List[str]:
    """
    Quota-aware SOTA provider selection:
      - 'hq_geometry': exact crisp colorless geometry champions (4-view Hunyuan3D-2mv / 1-view Hi3DGen).
      - Anonymous 'auto' (no HF token): lead with battle-tested low-duration crisp models (Hunyuan3D-2mv 40s/90s, Hi3DGen 60s)
        so we never burn/fail immediately on 180s/240s Spaces and drop to 1-view local CPU!
      - With free HF Token 'auto': lead with 2K PBR SOTA giants (TRELLIS.2, Hunyuan3D-2mv, Hunyuan3D-2.1, TripoSG).
    """
    if provider == "hq_geometry":
        return ["hunyuan2mv", "hi3dgen"] if n_frames > 1 else ["hi3dgen", "hunyuan2mv"]

    if has_token:
        mv_default = ["hunyuan2mv", "trellis", "hunyuan21", "triposg", "hi3dgen"]
        sv_default = ["trellis2", "hunyuan21", "triposg", "hunyuan2mv", "trellis", "hi3dgen"]
    else:
        mv_default = ["hunyuan2mv", "hi3dgen", "trellis", "hunyuan21", "triposg"]
        sv_default = ["hi3dgen", "hunyuan2mv", "trellis", "trellis2", "hunyuan21", "triposg"]

    backups = mv_default if n_frames > 1 else sv_default
    if provider in PROVIDERS:
        order = [provider]
        for p_alt in backups:
            if p_alt not in order:
                order.append(p_alt)
        return order
    return list(backups)


def run_cloud_ai_3d(
    frames: List[DecodedFrame],
    provider: str = "auto",
    quality: str = "balanced",
    hf_token: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    precleaned_rgbs: Optional[List[np.ndarray]] = None,
) -> Tuple[bytes, str, Dict]:
    """
    Run SOTA GPU Image-to-3D / Multi-View-to-3D with quota-aware multi-space failover.
    If a heavy 180s Space rejects on quota, continues to lighter 40s/60s Spaces before falling back to local CPU!
    """
    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    tmp_dir = Path(tempfile.mkdtemp(prefix="scan3d_cloud_"))
    try:
        img_paths: List[str] = []
        if precleaned_rgbs:
            for idx, rgb in enumerate(precleaned_rgbs[:6]):
                p = tmp_dir / f"view_{idx}.png"
                cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                img_paths.append(str(p))
        else:
            for idx, fr in enumerate(frames[:6]):
                p = tmp_dir / f"view_{idx}.png"
                cv2.imwrite(str(p), fr.bgr)
                img_paths.append(str(p))

        order = resolve_provider_order(provider, n_frames=len(img_paths), has_token=bool(token))

        errors: List[str] = []
        for idx, prov_key in enumerate(order):
            t0 = time.perf_counter()
            try:
                mesh_path, p_meta = PROVIDERS[prov_key](img_paths, token, quality, report)
                raw = Path(mesh_path).read_bytes()
                ext = Path(mesh_path).suffix.lower() or ".glb"
                p_meta["elapsed_s"] = round(time.perf_counter() - t0, 2)
                p_meta["used_hf_token"] = bool(token)
                return raw, ext, p_meta
            except Exception as exc:
                msg = str(exc).replace("\n", " ")[:180]
                errors.append(f"{prov_key}: {msg}")
                if _is_zerogpu_quota_error(msg):
                    cur_dur = PROVIDER_MIN_DURATION.get(prov_key, 120)
                    rem_durs = [PROVIDER_MIN_DURATION.get(k, 120) for k in order[idx + 1 :]]
                    if _should_abort_on_quota_error(msg, cur_dur, rem_durs):
                        if not token:
                            raise RuntimeError(
                                "HuggingFace ZeroGPU anonim kotası doldu — 4-açı bulut GPU ve PBR doku için Ayarlar'dan ücretsiz HF Token ekleyin."
                            )
                        raise RuntimeError(
                            "HuggingFace ZeroGPU günlük kotanız doldu — Yerel TripoSR yedeği kullanılıyor."
                        )
                report(16, f"{prov_key} atlandı, sonraki GPU motora geçiliyor...")

        raise RuntimeError("Bulut GPU motorları yanıt vermedi: " + " | ".join(errors[:3]))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
