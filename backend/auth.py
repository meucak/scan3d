"""Zero-trust Kasa Key & Persistent Device Session Auth for Scan3D."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DATA_DIR = Path(os.environ.get("DATA_DIR", "/app/data"))
AUTH_PATH = DATA_DIR / ".auth.json"
PAGES_URL = os.environ.get("GITHUB_PAGES_URL", "https://meucak.github.io/scan3d/")

# Unambiguous Crockford-like base32 alphabet (no 0/O/1/I/L confusion when typing on phone)
_KEY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
COOKIE_NAME = "scan3d_device"
COOKIE_MAX_AGE = 365 * 24 * 3600  # 1 year persistent device session

# Brute-force protection: 6 wrong guesses per IP within 15 min -> 15 min lockout
MAX_FAILS = 6
FAIL_WINDOW_SEC = 15 * 60

_lock = threading.Lock()
_cache: Dict[str, Any] = {"mtime": -1.0, "data": {"keys": [], "devices": []}}
_fail_map: Dict[str, List[float]] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_key(raw: str) -> str:
    s = "".join(ch for ch in str(raw or "").upper() if ch.isalnum())
    if s.startswith("SC3D"):
        s = s[4:]
    return s


def hash_key(raw: str) -> str:
    norm = normalize_key(raw)
    return hashlib.sha256(f"scan3d-key-v1:{norm}".encode("utf-8")).hexdigest()


def hash_device_token(token: str) -> str:
    return hashlib.sha256(f"scan3d-dev-v1:{token.strip()}".encode("utf-8")).hexdigest()


def _load_unlocked() -> Dict[str, Any]:
    if not AUTH_PATH.exists():
        _cache["mtime"] = -1.0
        _cache["data"] = {"keys": [], "devices": []}
        return _cache["data"]
    st = AUTH_PATH.stat()
    if st.st_mtime != _cache["mtime"]:
        try:
            raw = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raw = {}
            raw.setdefault("keys", [])
            raw.setdefault("devices", [])
            _cache["data"] = raw
            _cache["mtime"] = st.st_mtime
        except Exception:
            _cache["data"] = {"keys": [], "devices": []}
            _cache["mtime"] = -1.0
    return _cache["data"]


def _save_unlocked(data: Dict[str, Any]) -> None:
    AUTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = AUTH_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except Exception:
        pass
    os.replace(tmp, AUTH_PATH)
    try:
        os.chmod(AUTH_PATH, 0o600)
    except Exception:
        pass
    _cache["data"] = data
    _cache["mtime"] = AUTH_PATH.stat().st_mtime


def create_access_key(label: str = "", reusable: bool = False) -> Dict[str, Any]:
    """Generate a fresh Kasa pairing key (SC3D-XXXX-XXXX-XXXX) storing ONLY its SHA-256 hash."""
    chars = "".join(secrets.choice(_KEY_ALPHABET) for _ in range(12))
    plain = f"SC3D-{chars[0:4]}-{chars[4:8]}-{chars[8:12]}"
    key_id = f"key_{secrets.token_hex(4)}"
    rec = {
        "id": key_id,
        "label": (label or "Cihaz").strip()[:48],
        "hash": hash_key(plain),
        "reusable": bool(reusable),
        "used": False,
        "used_by": None,
        "used_at": None,
        "created_at": _now_iso(),
    }
    with _lock:
        data = _load_unlocked()
        data["keys"].append(rec)
        _save_unlocked(data)
    return {
        "id": key_id,
        "key": plain,
        "label": rec["label"],
        "reusable": rec["reusable"],
        "pair_link": f"{PAGES_URL}?key={plain}",
        "created_at": rec["created_at"],
    }


def check_rate_limit(client_ip: str) -> Tuple[bool, int]:
    """Return (allowed, retry_after_sec) for login attempts from client_ip."""
    now = time.monotonic()
    with _lock:
        hist = [ts for ts in _fail_map.get(client_ip, []) if (now - ts) < FAIL_WINDOW_SEC]
        _fail_map[client_ip] = hist
        if len(hist) >= MAX_FAILS:
            retry = max(1, int(FAIL_WINDOW_SEC - (now - hist[0])))
            return False, retry
        return True, 0


def _record_failure(client_ip: str) -> None:
    now = time.monotonic()
    with _lock:
        hist = [ts for ts in _fail_map.get(client_ip, []) if (now - ts) < FAIL_WINDOW_SEC]
        hist.append(now)
        _fail_map[client_ip] = hist


def _clear_failures(client_ip: str) -> None:
    with _lock:
        _fail_map.pop(client_ip, None)


def redeem_key_for_device(raw_key: str, device_name: str, client_ip: str) -> Optional[Dict[str, Any]]:
    """Validate Kasa key and mint a permanent 256-bit device session token."""
    norm = normalize_key(raw_key)
    if len(norm) < 8:
        _record_failure(client_ip)
        return None

    candidate_hash = hash_key(raw_key)
    with _lock:
        data = _load_unlocked()
        matched = None
        for rec in data["keys"]:
            if hmac.compare_digest(str(rec.get("hash") or ""), candidate_hash):
                if rec.get("reusable") or not rec.get("used"):
                    matched = rec
                break

        if matched is None:
            # Record failure outside lock? Avoid re-entrant lock by updating inline
            now = time.monotonic()
            hist = [ts for ts in _fail_map.get(client_ip, []) if (now - ts) < FAIL_WINDOW_SEC]
            hist.append(now)
            _fail_map[client_ip] = hist
            return None

        dev_token = secrets.token_urlsafe(32)
        dev_id = f"dev_{secrets.token_hex(4)}"
        now_iso = _now_iso()
        clean_dev = (device_name or "").strip()[:64]
        key_lbl = str(matched.get("label") or "").strip()
        full_label = f"{key_lbl} ({clean_dev})" if (key_lbl and clean_dev and key_lbl.lower() != clean_dev.lower()) else (clean_dev or key_lbl or "Yetkili Cihaz")

        dev_rec = {
            "id": dev_id,
            "label": full_label[:80],
            "token_hash": hash_device_token(dev_token),
            "key_id": matched["id"],
            "created_at": now_iso,
            "last_seen": now_iso,
            "last_seen_ts": time.time(),
            "last_ip": client_ip[:64],
        }
        data["devices"].append(dev_rec)
        if not matched.get("reusable"):
            matched["used"] = True
            matched["used_by"] = dev_id
            matched["used_at"] = now_iso
        _save_unlocked(data)
        _fail_map.pop(client_ip, None)

        return {
            "device_id": dev_id,
            "device_name": full_label[:80],
            "device_token": dev_token,
            "created_at": now_iso,
        }


def verify_device_token(token: Optional[str], client_ip: str = "") -> Optional[Dict[str, Any]]:
    """Verify a 256-bit device token (from HttpOnly cookie or Bearer header)."""
    if not token or len(token) < 20:
        return None
    cand_hash = hash_device_token(token)
    with _lock:
        data = _load_unlocked()
        for dev in data["devices"]:
            if hmac.compare_digest(str(dev.get("token_hash") or ""), cand_hash):
                now_ts = time.time()
                # Throttle disk write of last_seen to once every 10 minutes
                if now_ts - float(dev.get("last_seen_ts") or 0) > 600.0:
                    dev["last_seen"] = _now_iso()
                    dev["last_seen_ts"] = now_ts
                    if client_ip:
                        dev["last_ip"] = client_ip[:64]
                    try:
                        _save_unlocked(data)
                    except Exception:
                        pass
                return {
                    "device_id": dev["id"],
                    "device_name": dev["label"],
                    "created_at": dev.get("created_at"),
                    "last_seen": dev.get("last_seen"),
                }
    return None


def revoke_device_by_token(token: Optional[str]) -> bool:
    """Revoke the device associated with token (used by /api/auth/logout)."""
    if not token or len(token) < 20:
        return False
    cand_hash = hash_device_token(token)
    with _lock:
        data = _load_unlocked()
        before = len(data["devices"])
        data["devices"] = [
            d for d in data["devices"]
            if not hmac.compare_digest(str(d.get("token_hash") or ""), cand_hash)
        ]
        if len(data["devices"]) != before:
            _save_unlocked(data)
            return True
    return False


def revoke_target(target_id: str) -> Tuple[int, int]:
    """Revoke a device ID, key ID, or 'all'. Returns (devices_removed, keys_removed)."""
    t = target_id.strip()
    with _lock:
        data = _load_unlocked()
        if t.lower() == "all":
            d_n = len(data["devices"])
            k_n = len(data["keys"])
            data["devices"] = []
            data["keys"] = []
            _save_unlocked(data)
            return d_n, k_n

        d_before = len(data["devices"])
        k_before = len(data["keys"])
        data["devices"] = [d for d in data["devices"] if d.get("id") != t]
        data["keys"] = [k for k in data["keys"] if k.get("id") != t]
        d_rm = d_before - len(data["devices"])
        k_rm = k_before - len(data["keys"])
        if d_rm or k_rm:
            _save_unlocked(data)
        return d_rm, k_rm


def list_devices() -> List[Dict[str, Any]]:
    with _lock:
        data = _load_unlocked()
        return [
            {
                "id": d["id"],
                "label": d.get("label", ""),
                "created_at": d.get("created_at", ""),
                "last_seen": d.get("last_seen", ""),
                "last_ip": d.get("last_ip", ""),
            }
            for d in data["devices"]
        ]


def list_keys() -> List[Dict[str, Any]]:
    with _lock:
        data = _load_unlocked()
        return [
            {
                "id": k["id"],
                "label": k.get("label", ""),
                "reusable": bool(k.get("reusable")),
                "used": bool(k.get("used")),
                "used_by": k.get("used_by"),
                "created_at": k.get("created_at", ""),
            }
            for k in data["keys"]
        ]


def _cli() -> None:
    p = argparse.ArgumentParser(prog="scan3d-auth", description="Scan3D Kasa Anahtar ve Cihaz Yönetimi")
    sub = p.add_subparsers(dest="cmd", required=True)

    ck = sub.add_parser("create-key", help="Yeni erişim anahtarı oluştur")
    ck.add_argument("--label", "-l", default="", help="Cihaz etiketi (ör: Telefonum)")
    ck.add_argument("--reusable", action="store_true", help="Birden fazla cihazda kullanılabilir yap")
    ck.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("list-devices", help="Yetkili cihazları listele")
    sub.add_parser("list-keys", help="Oluşturulmuş anahtarları listele")

    rv = sub.add_parser("revoke", help="Cihazı veya anahtarı iptal et (id veya 'all')")
    rv.add_argument("target", help="dev_..., key_... veya all")

    args = p.parse_args()
    if args.cmd == "create-key":
        res = create_access_key(label=args.label, reusable=args.reusable)
        if args.as_json:
            print(json.dumps(res, ensure_ascii=False))
        else:
            mode = "Çoklu Kullanım" if res["reusable"] else "Tek Kullanımlık (Cihaza Sabit Oturum Açar)"
            print("============================================================")
            print("  Scan3D Kasa Erişim Anahtarı Oluşturuldu")
            print("============================================================")
            print(f"  Anahtar  : {res['key']}")
            print(f"  Etiket   : {res['label']} ({res['id']})")
            print(f"  Tip      : {mode}")
            print(f"  Hızlı Link: {res['pair_link']}")
            print("============================================================")
            print("  Not: Cihaz bu anahtarı 1 kez girdiğinde kalıcı oturum")
            print("  (cookie + cihaz anahtarı) alır; tünel değişse de düşmez.")
    elif args.cmd == "list-devices":
        devs = list_devices()
        if not devs:
            print("Henüz yetkili cihaz yok. 'scan3d key' ile anahtar oluşturun.")
            return
        print(f"Yetkili Cihazlar ({len(devs)}):")
        for d in devs:
            print(f"  - {d['id']} | {d['label']} | IP: {d['last_ip'] or '-'} | Son: {d['last_seen'][:19]}")
    elif args.cmd == "list-keys":
        keys = list_keys()
        if not keys:
            print("Henüz anahtar oluşturulmamış.")
            return
        print(f"Erişim Anahtarları ({len(keys)}):")
        for k in keys:
            st = "KULLANILDI" if k["used"] else ("ÇOKLU" if k["reusable"] else "BEKLİYOR")
            print(f"  - {k['id']} | {k['label']} | {st} | {k['created_at'][:19]}")
    elif args.cmd == "revoke":
        d_rm, k_rm = revoke_target(args.target)
        if d_rm == 0 and k_rm == 0:
            print(f"Bulunamadı: {args.target}", file=sys.stderr)
            sys.exit(1)
        print(f"İptal edildi: {d_rm} cihaz, {k_rm} anahtar.")


if __name__ == "__main__":
    _cli()
