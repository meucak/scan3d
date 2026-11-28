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


APP_VERSION = "2.7.0"

# --- Zero-dependency ISO/IEC 18004 QR Code Generator (Byte Mode, ECC Level L, Versions 1..10) ---
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]

_QR_VERSION_L = [
    None,
    (1, 26, 7, 1, 19, 0, 0, ()),
    (2, 44, 10, 1, 34, 0, 0, (6, 18)),
    (3, 70, 15, 1, 55, 0, 0, (6, 22)),
    (4, 100, 20, 1, 80, 0, 0, (6, 26)),
    (5, 134, 26, 1, 108, 0, 0, (6, 30)),
    (6, 172, 18, 2, 68, 0, 0, (6, 34)),
    (7, 196, 20, 2, 78, 0, 0, (6, 22, 38)),
    (8, 242, 24, 2, 97, 0, 0, (6, 24, 42)),
    (9, 292, 30, 2, 116, 0, 0, (6, 26, 46)),
    (10, 346, 18, 2, 68, 2, 69, (6, 28, 50)),
]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_encode(data: bytes, ec_count: int) -> bytes:
    poly = [1]
    for i in range(ec_count):
        nxt = [0] * (len(poly) + 1)
        factor = _GF_EXP[i]
        for j, c in enumerate(poly):
            nxt[j] ^= c
            nxt[j + 1] ^= _gf_mul(c, factor)
        poly = nxt
    res = list(data) + [0] * ec_count
    for i in range(len(data)):
        coef = res[i]
        if coef:
            for j, g in enumerate(poly):
                res[i + j] ^= _gf_mul(g, coef)
    return bytes(res[len(data) :])


def _qr_format_bits(ec_bits: int, mask: int) -> int:
    data = (ec_bits << 3) | mask
    rem = data << 10
    for i in range(14, 9, -1):
        if (rem >> i) & 1:
            rem ^= 0x537 << (i - 10)
    return ((data << 10) | rem) ^ 0x5412


def _qr_version_bits(ver: int) -> int:
    rem = ver << 12
    for i in range(17, 11, -1):
        if (rem >> i) & 1:
            rem ^= 0x1F25 << (i - 12)
    return (ver << 12) | rem


def encode_qr_matrix(text: str) -> List[List[int]]:
    """Encode UTF-8 string into an ISO/IEC 18004 QR boolean matrix (1=dark, 0=light)."""
    payload = text.encode("utf-8")
    spec = None
    for v in range(1, len(_QR_VERSION_L)):
        s = _QR_VERSION_L[v]
        assert s is not None
        data_cap = s[3] * s[4] + s[5] * s[6]
        hdr = 2 if v <= 9 else 3
        if len(payload) + hdr <= data_cap:
            spec = s
            break
    if spec is None:
        raise ValueError("QR payload too long")

    ver, _, ec_per_blk, b1, d1, b2, d2, align = spec
    data_cap = b1 * d1 + b2 * d2
    size = ver * 4 + 17

    bits: List[int] = []

    def push(val: int, length: int) -> None:
        for i in range(length - 1, -1, -1):
            bits.append((val >> i) & 1)

    push(0b0100, 4)  # Byte mode
    push(len(payload), 8 if ver <= 9 else 16)
    for b in payload:
        push(b, 8)
    total_data_bits = data_cap * 8
    for _ in range(min(4, total_data_bits - len(bits))):
        bits.append(0)
    while len(bits) % 8 != 0:
        bits.append(0)
    pad_bytes = (0xEC, 0x11)
    p_idx = 0
    while len(bits) < total_data_bits:
        push(pad_bytes[p_idx & 1], 8)
        p_idx += 1

    data_cw = bytearray(data_cap)
    for i in range(data_cap):
        v_byte = 0
        for b in range(8):
            v_byte = (v_byte << 1) | bits[i * 8 + b]
        data_cw[i] = v_byte

    data_blocks: List[bytes] = []
    ec_blocks: List[bytes] = []
    off = 0
    for _ in range(b1):
        blk = bytes(data_cw[off : off + d1])
        off += d1
        data_blocks.append(blk)
        ec_blocks.append(_rs_encode(blk, ec_per_blk))
    for _ in range(b2):
        blk = bytes(data_cw[off : off + d2])
        off += d2
        data_blocks.append(blk)
        ec_blocks.append(_rs_encode(blk, ec_per_blk))

    final_cw: List[int] = []
    for i in range(max(d1, d2)):
        for blk in data_blocks:
            if i < len(blk):
                final_cw.append(blk[i])
    for i in range(ec_per_blk):
        for blk in ec_blocks:
            final_cw.append(blk[i])

    mat = [[0] * size for _ in range(size)]
    is_fn = [[0] * size for _ in range(size)]

    def set_mod(r: int, c: int, val: int, fn: bool = False) -> None:
        if 0 <= r < size and 0 <= c < size:
            mat[r][c] = 1 if val else 0
            if fn:
                is_fn[r][c] = 1

    def draw_finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < size and 0 <= c < size:
                    on = (
                        (0 <= dr <= 6 and dc in (0, 6))
                        or (0 <= dc <= 6 and dr in (0, 6))
                        or (2 <= dr <= 4 and 2 <= dc <= 4)
                    )
                    set_mod(r, c, 1 if on else 0, True)

    draw_finder(0, 0)
    draw_finder(0, size - 7)
    draw_finder(size - 7, 0)

    for i in range(8, size - 8):
        set_mod(6, i, 1 if (i & 1) == 0 else 0, True)
        set_mod(i, 6, 1 if (i & 1) == 0 else 0, True)

    for r in align:
        for c in align:
            if is_fn[r][c]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    d = max(abs(dr), abs(dc))
                    set_mod(r + dr, c + dc, 1 if d != 1 else 0, True)

    for i in range(9):
        if i != 6:
            is_fn[8][i] = 1
            is_fn[i][8] = 1
    for i in range(size - 8, size):
        is_fn[8][i] = 1
        is_fn[i][8] = 1
    set_mod(size - 8, 8, 1, True)

    if ver >= 7:
        vb = _qr_version_bits(ver)
        for i in range(18):
            bit = (vb >> i) & 1
            a = i // 3
            b = size - 11 + (i % 3)
            set_mod(a, b, bit, True)
            set_mod(b, a, bit, True)

    bit_idx = 0
    total_bits = len(final_cw) * 8
    right = size - 1
    while right >= 1:
        if right == 6:
            right = 5
        upward = (((size - 1 - right) >> 1) & 1) == 0
        for vert in range(size):
            r = (size - 1 - vert) if upward else vert
            for j in range(2):
                c = right - j
                if is_fn[r][c]:
                    continue
                bit = 0
                if bit_idx < total_bits:
                    bit = (final_cw[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1
                bit_idx += 1
                if ((r + c) & 1) == 0:
                    bit ^= 1
                mat[r][c] = bit
        right -= 2

    fmt = _qr_format_bits(0b01, 0)
    for i in range(6):
        set_mod(8, i, (fmt >> (14 - i)) & 1, True)
    set_mod(8, 7, (fmt >> 8) & 1, True)
    set_mod(8, 8, (fmt >> 7) & 1, True)
    set_mod(7, 8, (fmt >> 6) & 1, True)
    for i in range(9, 15):
        set_mod(14 - i, 8, (fmt >> (14 - i)) & 1, True)
    for i in range(8):
        set_mod(8, size - 1 - i, (fmt >> i) & 1, True)
    for i in range(7):
        set_mod(size - 1 - i, 8, (fmt >> (14 - i)) & 1, True)

    return mat


def render_terminal_qr(text: str, ansi: bool = True, border: int = 2) -> str:
    """Render scannable compact UTF-8 half-block QR code (2 QR rows per terminal line)."""
    mat = encode_qr_matrix(text)
    n = len(mat)
    full = n + border * 2

    def dark(r: int, c: int) -> bool:
        mr = r - border
        mc = c - border
        if 0 <= mr < n and 0 <= mc < n:
            return bool(mat[mr][mc])
        return False

    # With ANSI black-on-white (\x1b[30;47m), dark modules use foreground block glyphs.
    # Without ANSI (plain dark terminal fallback), invert so white blocks form the quiet zone.
    lines: List[str] = []
    for r in range(0, full, 2):
        row_chars: List[str] = []
        for c in range(full):
            top = dark(r, c)
            bot = dark(r + 1, c) if (r + 1) < full else False
            if ansi:
                if top and bot:
                    row_chars.append("█")
                elif top:
                    row_chars.append("▀")
                elif bot:
                    row_chars.append("▄")
                else:
                    row_chars.append(" ")
            else:
                if not top and not bot:
                    row_chars.append("█")
                elif not top:
                    row_chars.append("▀")
                elif not bot:
                    row_chars.append("▄")
                else:
                    row_chars.append(" ")
        line = "".join(row_chars)
        if ansi:
            lines.append(f"  \x1b[30;47m{line}\x1b[0m")
        else:
            lines.append(f"  {line}")
    return "\n".join(lines)


def create_access_key(label: str = "", reusable: bool = False) -> Dict[str, Any]:
    """Generate a strong 120-bit Kasa pairing key (SC3D-XXXX-XXXX-XXXX-XXXX-XXXX-XXXX) storing ONLY its SHA-256 hash."""
    chars = "".join(secrets.choice(_KEY_ALPHABET) for _ in range(24))
    plain = (
        f"SC3D-{chars[0:4]}-{chars[4:8]}-{chars[8:12]}"
        f"-{chars[12:16]}-{chars[16:20]}-{chars[20:24]}"
    )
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
        "pair_link": f"{PAGES_URL}?key={plain}&v={APP_VERSION}",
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
    ck.add_argument("--no-qr", action="store_true", help="Terminal QR kodunu gizle")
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
            mode = "Çoklu Kullanım" if res["reusable"] else "Tek Kullanımlık (Cihaza 1 Yıllık Sabit Oturum Açar)"
            use_ansi = not bool(os.environ.get("NO_COLOR"))
            print("==================================================================")
            print("  Scan3D Kasa Erişim Anahtarı Oluşturuldu (120-bit)")
            print("==================================================================")
            print(f"  Anahtar   : {res['key']}")
            print(f"  Etiket    : {res['label']} ({res['id']})")
            print(f"  Tip       : {mode}")
            print(f"  Hızlı Link: {res['pair_link']}")
            print("==================================================================")
            if not args.no_qr:
                print("  Telefon kameranızla QR kodu okutun (otomatik kalıcı giriş):")
                print()
                print(render_terminal_qr(res["pair_link"], ansi=use_ansi))
                print()
            print("  Veya yukarıdaki uzun anahtarı uygulamadaki Kasa Kilitli şeridine /")
            print("  Telefon & Ayarlar menüsüne yapıştırın (1 kez girmeniz yeterli).")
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
