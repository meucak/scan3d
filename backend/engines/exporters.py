"""Spec-compliant binary STL, 3MF (with vertex colors), OBJ, PLY, GLB, and compact preview exporters."""
from __future__ import annotations

import io
import json
import struct
import zipfile
from datetime import datetime, timezone
from typing import Tuple
import numpy as np

from .mesh_ops import MeshData, compute_face_normals, compute_vertex_normals


def export_stl_binary(mesh: MeshData, header_text: str = "Scan3D Metric Mesh (mm)") -> bytes:
    """Export IEEE-754 little-endian Binary STL using vectorized NumPy packing."""
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    n_faces = len(f)
    header = header_text.encode("ascii", errors="replace")[:80].ljust(80, b"\x00")
    # Ensure binary header never accidentally starts with "solid " (classic parser trap)
    if header.startswith(b"solid"):
        header = b"Scan3D" + header[6:]

    if n_faces == 0:
        return header + struct.pack("<I", 0)

    fn = compute_face_normals(v, f)
    stl_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    records = np.empty(n_faces, dtype=stl_dtype)
    records["normal"] = fn
    records["v0"] = v[f[:, 0]]
    records["v1"] = v[f[:, 1]]
    records["v2"] = v[f[:, 2]]
    records["attr"] = 0
    return header + struct.pack("<I", n_faces) + records.tobytes()


def _quantize_color_palette(colors: np.ndarray, max_colors: int = 240) -> Tuple[np.ndarray, np.ndarray]:
    """Fast RGB 5-5-5 -> compact palette quantization for 3MF colorgroup."""
    # Quantize to 6 levels per channel (216 web-safe/uniform cube) for O(N) zero-stall speed
    levels = 6
    q = np.round(colors.astype(np.float32) * ((levels - 1) / 255.0)).astype(np.int32)
    codes = q[:, 0] * (levels * levels) + q[:, 1] * levels + q[:, 2]
    uniq, inv = np.unique(codes, return_inverse=True)
    # Average actual RGB per used bin for much smoother true-to-photo colors
    palette = np.zeros((len(uniq), 3), dtype=np.uint8)
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)[:, None]
    acc = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(acc, inv, colors.astype(np.float64))
    palette[:] = np.clip(np.round(acc / np.maximum(counts, 1.0)), 0, 255).astype(np.uint8)
    return palette, inv.astype(np.int32)


def export_3mf(mesh: MeshData, title: str = "Scan3D Model") -> bytes:
    """Export ISO/3MF OPC ZIP package with millimeter units and 3MF Materials colorgroup."""
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    has_colors = mesh.colors is not None and len(mesh.colors) == len(v) and len(v) > 0

    safe_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">\n',
        f'  <metadata name="Title">{safe_title}</metadata>\n',
        '  <metadata name="Application">Scan3D Studio</metadata>\n',
        f'  <metadata name="CreationDate">{created}</metadata>\n',
        '  <resources>\n',
    ]

    vert_color_idx = None
    if has_colors:
        palette, vert_color_idx = _quantize_color_palette(mesh.colors)
        parts.append('    <m:colorgroup id="2">\n')
        parts.extend(f'      <m:color color="#{r:02X}{g:02X}{b:02X}FF"/>\n' for r, g, b in palette)
        parts.append('    </m:colorgroup>\n')

    obj_attr = ' pid="2" pindex="0"' if has_colors else ""
    parts.append(f'    <object id="1" type="model" name="{safe_title}"{obj_attr}>\n')
    parts.append('      <mesh>\n')
    parts.append('        <vertices>\n')
    parts.extend(
        f'          <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>\n'
        for x, y, z in v.tolist()
    )
    parts.append('        </vertices>\n')
    parts.append('        <triangles>\n')
    if has_colors and vert_color_idx is not None:
        c_idx = vert_color_idx
        parts.extend(
            f'          <triangle v1="{a}" v2="{b}" v3="{c}" pid="2" p1="{c_idx[a]}" p2="{c_idx[b]}" p3="{c_idx[c]}"/>\n'
            for a, b, c in f.tolist()
        )
    else:
        parts.extend(
            f'          <triangle v1="{a}" v2="{b}" v3="{c}"/>\n'
            for a, b, c in f.tolist()
        )
    parts.append('        </triangles>\n')
    parts.append('      </mesh>\n')
    parts.append('    </object>\n')
    parts.append('  </resources>\n')
    parts.append('  <build>\n')
    parts.append('    <item objectid="1"/>\n')
    parts.append('  </build>\n')
    parts.append('</model>\n')
    model_xml = "".join(parts).encode("utf-8")

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        '</Types>\n'
    ).encode("utf-8")

    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        '</Relationships>\n'
    ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)
    return buf.getvalue()


def export_obj(mesh: MeshData, name: str = "Scan3DModel") -> bytes:
    """Export Wavefront OBJ with millimeter vertices, RGB vertex colors, and vertex normals."""
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    vn = compute_vertex_normals(v, f)
    has_colors = mesh.colors is not None and len(mesh.colors) == len(v)

    lines = [
        "# Scan3D Studio Wavefront OBJ (units: millimeters)\n",
        f"o {name}\n",
    ]
    if has_colors:
        c = (mesh.colors.astype(np.float32) / 255.0).tolist()
        for (x, y, z), (r, g, b) in zip(v.tolist(), c):
            lines.append(f"v {x:.4f} {y:.4f} {z:.4f} {r:.4f} {g:.4f} {b:.4f}\n")
    else:
        for x, y, z in v.tolist():
            lines.append(f"v {x:.4f} {y:.4f} {z:.4f}\n")

    for nx, ny, nz in vn.tolist():
        lines.append(f"vn {nx:.4f} {ny:.4f} {nz:.4f}\n")

    for a, b, c_i in (f + 1).tolist():
        lines.append(f"f {a}//{a} {b}//{b} {c_i}//{c_i}\n")

    return "".join(lines).encode("utf-8")


def export_ply_binary(mesh: MeshData) -> bytes:
    """Export binary little-endian PLY with vertex positions, normals, colors, and faces."""
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    vn = compute_vertex_normals(v, f)
    n_v = len(v)
    n_f = len(f)
    has_colors = mesh.colors is not None and len(mesh.colors) == n_v

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment Scan3D Studio Metric Mesh (mm)",
        f"element vertex {n_v}",
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
    ]
    if has_colors:
        header_lines.extend([
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ])
    header_lines.extend([
        f"element face {n_f}",
        "property list uchar int vertex_indices",
        "end_header\n",
    ])
    header = "\n".join(header_lines).encode("ascii")

    if has_colors:
        v_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1"),
        ])
        v_arr = np.empty(n_v, dtype=v_dtype)
        v_arr["x"], v_arr["y"], v_arr["z"] = v[:, 0], v[:, 1], v[:, 2]
        v_arr["nx"], v_arr["ny"], v_arr["nz"] = vn[:, 0], vn[:, 1], vn[:, 2]
        v_arr["r"], v_arr["g"], v_arr["b"] = mesh.colors[:, 0], mesh.colors[:, 1], mesh.colors[:, 2]
    else:
        v_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ])
        v_arr = np.empty(n_v, dtype=v_dtype)
        v_arr["x"], v_arr["y"], v_arr["z"] = v[:, 0], v[:, 1], v[:, 2]
        v_arr["nx"], v_arr["ny"], v_arr["nz"] = vn[:, 0], vn[:, 1], vn[:, 2]

    f_dtype = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_arr = np.empty(n_f, dtype=f_dtype)
    f_arr["cnt"] = 3
    if n_f > 0:
        f_arr["i0"], f_arr["i1"], f_arr["i2"] = f[:, 0], f[:, 1], f[:, 2]

    return header + v_arr.tobytes() + f_arr.tobytes()


def export_glb(mesh: MeshData, name: str = "Scan3DModel") -> bytes:
    """Export single-file glTF 2.0 Binary (.glb) in meters (glTF spec, Y-up)."""
    # Convert Z-up mm -> Y-up meters (standard glTF 2.0 coordinate convention)
    v_mm = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    vn_z = compute_vertex_normals(v_mm, f)

    v = np.empty_like(v_mm)
    v[:, 0] = v_mm[:, 0] * 0.001
    v[:, 1] = v_mm[:, 2] * 0.001
    v[:, 2] = -v_mm[:, 1] * 0.001

    vn = np.empty_like(vn_z)
    vn[:, 0] = vn_z[:, 0]
    vn[:, 1] = vn_z[:, 2]
    vn[:, 2] = -vn_z[:, 1]

    n_v = len(v)
    n_idx = len(f) * 3
    has_colors = mesh.colors is not None and len(mesh.colors) == n_v

    def pad4(b: bytes) -> bytes:
        rem = len(b) & 3
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    pos_bytes = pad4(v.astype("<f4").tobytes())
    norm_bytes = pad4(vn.astype("<f4").tobytes())
    if n_v < 65536:
        idx_arr = f.ravel().astype("<u2")
        idx_comp_type = 5123  # UNSIGNED_SHORT
    else:
        idx_arr = f.ravel().astype("<u4")
        idx_comp_type = 5125  # UNSIGNED_INT
    idx_bytes = pad4(idx_arr.tobytes())

    bin_chunks = [pos_bytes, norm_bytes]
    buffer_views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(v) * 12, "target": 34962},
        {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(vn) * 12, "target": 34962},
    ]
    offset = len(pos_bytes) + len(norm_bytes)

    vmin = [float(x) for x in (v.min(axis=0) if n_v else [0.0, 0.0, 0.0])]
    vmax = [float(x) for x in (v.max(axis=0) if n_v else [0.0, 0.0, 0.0])]

    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": n_v, "type": "VEC3", "min": vmin, "max": vmax},
        {"bufferView": 1, "componentType": 5126, "count": n_v, "type": "VEC3"},
    ]
    attributes = {"POSITION": 0, "NORMAL": 1}

    if has_colors:
        rgba = np.empty((n_v, 4), dtype=np.uint8)
        rgba[:, :3] = mesh.colors
        rgba[:, 3] = 255
        col_bytes = pad4(rgba.tobytes())
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": n_v * 4, "target": 34962})
        accessors.append({"bufferView": len(buffer_views) - 1, "componentType": 5121, "normalized": True, "count": n_v, "type": "VEC4"})
        attributes["COLOR_0"] = len(accessors) - 1
        bin_chunks.append(col_bytes)
        offset += len(col_bytes)

    buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(idx_arr) * idx_arr.itemsize, "target": 34963})
    accessors.append({"bufferView": len(buffer_views) - 1, "componentType": idx_comp_type, "count": n_idx, "type": "SCALAR"})
    idx_accessor = len(accessors) - 1
    bin_chunks.append(idx_bytes)
    bin_blob = b"".join(bin_chunks)

    gltf = {
        "asset": {"version": "2.0", "generator": "Scan3D Studio"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "materials": [{
            "name": "ScannedSurface",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.72,
            },
            "doubleSided": False,
        }],
        "meshes": [{
            "name": name,
            "primitives": [{
                "attributes": attributes,
                "indices": idx_accessor,
                "material": 0,
                "mode": 4,
            }],
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    rem = len(json_bytes) & 3
    if rem:
        json_bytes += b" " * (4 - rem)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes  # JSON
    chunk1 = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob      # BIN
    return header + chunk0 + chunk1


def export_preview_bin(mesh: MeshData) -> bytes:
    """
    Ultra-compact GPU-ready binary wire format (SC3D v1) for instant WebGL2 upload:
      Header (16 bytes): magic 'SC3D', uint32 n_verts, uint32 n_faces, uint32 flags (bit0=colors)
      positions: n_verts * 3 * float32 (Z-up mm)
      normals:   n_verts * 3 * int16 (SNORM16 -> 50% smaller than float32)
      colors:    n_verts * 3 * uint8 (if bit0 set)
      indices:   n_faces * 3 * uint32
    """
    v = np.asarray(mesh.vertices, dtype="<f4")
    f = np.asarray(mesh.faces, dtype="<u4")
    vn = compute_vertex_normals(v, f.astype(np.int32))
    vn_i16 = np.clip(np.round(vn * 32767.0), -32767, 32767).astype("<i2")
    has_colors = mesh.colors is not None and len(mesh.colors) == len(v)
    flags = 1 if has_colors else 0
    header = struct.pack("<4sIII", b"SC3D", len(v), len(f), flags)
    parts = [header, v.tobytes(), vn_i16.tobytes()]
    if has_colors:
        parts.append(np.asarray(mesh.colors, dtype=np.uint8).tobytes())
    parts.append(f.tobytes())
    return b"".join(parts)
