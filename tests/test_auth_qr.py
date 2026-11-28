"""TDD tests for Scan3D long Kasa access keys and ISO/IEC 18004 terminal QR output."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Use isolated temporary DATA_DIR so unit tests NEVER pollute production .auth.json
_TMP_DIR = tempfile.mkdtemp(prefix="scan3d_auth_test_")
os.environ["DATA_DIR"] = _TMP_DIR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import auth  # noqa: E402


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_long_key_format_and_backcompat() -> None:
    res = auth.create_access_key(label="TestPhone")
    key = res["key"]
    # Must be long 24-char Crockford base32 payload: SC3D-XXXX-XXXX-XXXX-XXXX-XXXX-XXXX
    _assert(
        re.fullmatch(r"SC3D(?:-[A-HJ-NP-Z2-9]{4}){6}", key) is not None,
        f"Expected long 6x4 key format SC3D-XXXX-...-XXXX, got: {key}",
    )
    _assert(len(auth.normalize_key(key)) == 24, f"Expected 24 normalized chars, got {len(auth.normalize_key(key))}")
    _assert(key in res["pair_link"], f"pair_link missing key: {res['pair_link']}")

    # Redeem long key works cleanly
    sess = auth.redeem_key_for_device(key, "Pixel", "198.51.100.1")
    _assert(sess is not None and len(sess["device_token"]) >= 32, "Failed to redeem long key")

    # Legacy 12-char key format MUST remain accepted (no regressions on existing keys)
    legacy_plain = "SC3D-ABCD-EFGH-2345"
    with auth._lock:
        data = auth._load_unlocked()
        data["keys"].append(
            {
                "id": "key_legacy01",
                "label": "Legacy",
                "hash": auth.hash_key(legacy_plain),
                "reusable": False,
                "used": False,
                "used_by": None,
                "used_at": None,
                "created_at": auth._now_iso(),
            }
        )
        auth._save_unlocked(data)
    sess_legacy = auth.redeem_key_for_device(legacy_plain, "OldPhone", "198.51.100.2")
    _assert(sess_legacy is not None, "Legacy 12-char key should still be redeemable")
    print(f"[PASS] Long key format verified ({key}) + legacy 12-char back-compat OK")


def test_qr_matrix_decodes_with_opencv() -> None:
    _assert(hasattr(auth, "encode_qr_matrix"), "backend.auth.encode_qr_matrix is missing")
    _assert(hasattr(auth, "render_terminal_qr"), "backend.auth.render_terminal_qr is missing")

    res = auth.create_access_key(label="QRPhone")
    url = res["pair_link"]
    mat = auth.encode_qr_matrix(url)
    n = len(mat)
    _assert(n >= 21 and n == len(mat[0]), f"Invalid QR matrix dimensions: {n}")

    # Render matrix into a crisp grayscale PNG image with 4-module quiet zone & decode with real OpenCV QRCodeDetector
    quiet = 4
    scale = 10
    img = np.full(((n + 2 * quiet) * scale, (n + 2 * quiet) * scale), 255, dtype=np.uint8)
    for r in range(n):
        for c in range(n):
            if mat[r][c]:
                y0 = (r + quiet) * scale
                x0 = (c + quiet) * scale
                img[y0 : y0 + scale, x0 : x0 + scale] = 0

    det = cv2.QRCodeDetector()
    decoded, pts, _ = det.detectAndDecode(img)
    _assert(decoded == url, f"OpenCV QR decode mismatch! expected={url!r}, got={decoded!r}")

    term_qr = auth.render_terminal_qr(url, ansi=True)
    _assert(any(ch in term_qr for ch in ("▀", "▄", "█")), "Terminal QR must contain Unicode half-block glyphs")
    _assert("\x1b[30;47m" in term_qr, "ANSI terminal QR should render crisp dark-on-white for dark terminals")
    plain_qr = auth.render_terminal_qr(url, ansi=False)
    _assert("\x1b[" not in plain_qr and any(ch in plain_qr for ch in ("▀", "▄", "█")), "Plain terminal QR failed")
    print(f"[PASS] ISO/IEC 18004 QR ({n}x{n}) decoded identically by OpenCV: {decoded}")


def test_cli_outputs_long_key_and_qr() -> None:
    env = dict(os.environ)
    env["DATA_DIR"] = _TMP_DIR
    proc = subprocess.run(
        [sys.executable, "-m", "backend.auth", "create-key", "--label", "CLITest"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
    )
    out = proc.stdout
    m = re.search(r"SC3D(?:-[A-HJ-NP-Z2-9]{4}){6}", out)
    _assert(m is not None, f"CLI output missing long SC3D key:\n{out}")
    _assert("https://meucak.github.io/scan3d/?key=" in out, f"CLI output missing pair_link:\n{out}")
    _assert(any(ch in out for ch in ("▀", "▄", "█")), f"CLI output missing rendered QR code:\n{out}")
    print(f"[PASS] CLI create-key outputs long key ({m.group(0)}), link, and terminal QR")


if __name__ == "__main__":
    test_long_key_format_and_backcompat()
    test_qr_matrix_decodes_with_opencv()
    test_cli_outputs_long_key_and_qr()
    print("\nALL AUTH & TERMINAL QR UNIT TESTS PASSED!")
