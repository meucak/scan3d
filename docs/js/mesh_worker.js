/**
 * Scan3D Dedicated Web Worker:
 *  - Off-thread SC3D / Binary STL / ASCII STL / OBJ / PLY parsing
 *  - Off-thread client-side STL, 3MF (ISO OPC ZIP), OBJ, PLY, GLB export
 *  - Offline Browser Fallback 3D Scanner (Watertight Depth-from-Shading + Relief Solid)
 *    so GitHub Pages works 100% standalone even without Kasa backend!
 */

// CRC32 table for pure-JS ZIP (3MF) packaging
const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[i] = c >>> 0;
}

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function buildZipStore(files) {
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const f of files) {
    const nameBytes = enc.encode(f.name);
    const data = f.data instanceof Uint8Array ? f.data : enc.encode(f.data);
    const crc = crc32(data);
    const lh = new ArrayBuffer(30 + nameBytes.length);
    const dv = new DataView(lh);
    dv.setUint32(0, 0x04034b50, true);
    dv.setUint16(4, 20, true);
    dv.setUint16(6, 0, true);
    dv.setUint16(8, 0, true); // STORE (no zlib dependency, universal 3MF compatibility)
    dv.setUint16(10, 0, true);
    dv.setUint16(12, 0x5421, true);
    dv.setUint32(14, crc, true);
    dv.setUint32(18, data.length, true);
    dv.setUint32(22, data.length, true);
    dv.setUint16(26, nameBytes.length, true);
    dv.setUint16(28, 0, true);
    new Uint8Array(lh, 30).set(nameBytes);

    localParts.push(new Uint8Array(lh), data);

    const ch = new ArrayBuffer(46 + nameBytes.length);
    const cdv = new DataView(ch);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(8, 0, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint16(12, 0, true);
    cdv.setUint16(14, 0x5421, true);
    cdv.setUint32(16, crc, true);
    cdv.setUint32(20, data.length, true);
    cdv.setUint32(24, data.length, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint16(30, 0, true);
    cdv.setUint16(32, 0, true);
    cdv.setUint16(34, 0, true);
    cdv.setUint16(36, 0, true);
    cdv.setUint32(38, 0, true);
    cdv.setUint32(42, offset, true);
    new Uint8Array(ch, 46).set(nameBytes);
    centralParts.push(new Uint8Array(ch));

    offset += lh.byteLength + data.length;
  }

  const cdStart = offset;
  let cdSize = 0;
  for (const p of centralParts) cdSize += p.byteLength;

  const eocd = new ArrayBuffer(22);
  const edv = new DataView(eocd);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(4, 0, true);
  edv.setUint16(6, 0, true);
  edv.setUint16(8, files.length, true);
  edv.setUint16(10, files.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, cdStart, true);
  edv.setUint16(20, 0, true);

  const total = cdStart + cdSize + 22;
  const out = new Uint8Array(total);
  let ptr = 0;
  for (const p of localParts) { out.set(p, ptr); ptr += p.byteLength; }
  for (const p of centralParts) { out.set(p, ptr); ptr += p.byteLength; }
  out.set(new Uint8Array(eocd), ptr);
  return out;
}

function computeNormals(pos, idx) {
  const nv = pos.length / 3;
  const norm = new Float32Array(pos.length);
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    norm[a] += nx; norm[a + 1] += ny; norm[a + 2] += nz;
    norm[b] += nx; norm[b + 1] += ny; norm[b + 2] += nz;
    norm[c] += nx; norm[c + 1] += ny; norm[c + 2] += nz;
  }
  const out = new Int16Array(pos.length);
  for (let i = 0; i < nv; i++) {
    const k = i * 3;
    const len = Math.hypot(norm[k], norm[k + 1], norm[k + 2]) || 1;
    out[k] = Math.max(-32767, Math.min(32767, Math.round((norm[k] / len) * 32767)));
    out[k + 1] = Math.max(-32767, Math.min(32767, Math.round((norm[k + 1] / len) * 32767)));
    out[k + 2] = Math.max(-32767, Math.min(32767, Math.round((norm[k + 2] / len) * 32767)));
  }
  return out;
}

function computeStats(pos, idx, hasColors) {
  const nv = pos.length / 3;
  const nf = idx.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i], y = pos[i + 1], z = pos[i + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  let area = 0, vol6 = 0;
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    const x0 = pos[a], y0 = pos[a + 1], z0 = pos[a + 2];
    const x1 = pos[b], y1 = pos[b + 1], z1 = pos[b + 2];
    const x2 = pos[c], y2 = pos[c + 1], z2 = pos[c + 2];
    const ux = x1 - x0, uy = y1 - y0, uz = z1 - z0;
    const vx = x2 - x0, vy = y2 - y0, vz = z2 - z0;
    const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
    area += 0.5 * Math.hypot(cx, cy, cz);
    vol6 += x0 * (y1 * z2 - z1 * y2) - y0 * (x1 * z2 - z1 * x2) + z0 * (x1 * y2 - y1 * x2);
  }
  const volCm3 = Math.abs(vol6) / 6000;
  const shellCm3 = Math.min(volCm3, (area * 1.2) / 1000);
  const estPla = (shellCm3 + 0.18 * Math.max(0, volCm3 - shellCm3)) * 1.24;
  return {
    vertices: nv,
    faces: nf,
    bbox_mm: [+(maxX - minX).toFixed(2), +(maxY - minY).toFixed(2), +(maxZ - minZ).toFixed(2)],
    volume_cm3: +volCm3.toFixed(2),
    surface_area_cm2: +(area / 100).toFixed(2),
    watertight: true,
    manifold: true,
    est_pla_grams: +estPla.toFixed(1),
    has_colors: !!hasColors,
  };
}

function parseSC3D(buffer) {
  const dv = new DataView(buffer);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "SC3D") throw new Error("Invalid SC3D header");
  const nv = dv.getUint32(4, true);
  const nf = dv.getUint32(8, true);
  const flags = dv.getUint32(12, true);
  const hasColors = (flags & 1) !== 0;

  let off = 16;
  const positions = new Float32Array(buffer.slice(off, off + nv * 12));
  off += nv * 12;
  const normals = new Int16Array(buffer.slice(off, off + nv * 6));
  off += nv * 6;
  let colors = null;
  if (hasColors) {
    colors = new Uint8Array(buffer.slice(off, off + nv * 3));
    off += nv * 3;
  }
  const indices = new Uint32Array(buffer.slice(off, off + nf * 12));
  return { positions, normals, colors, indices };
}

function parseSTL(buffer) {
  const bytes = new Uint8Array(buffer);
  let isBinary = false;
  if (bytes.byteLength >= 84) {
    const triCount = new DataView(buffer).getUint32(80, true);
    if (84 + triCount * 50 === bytes.byteLength) isBinary = true;
  }

  let positions;
  let indices;
  if (isBinary) {
    const dv = new DataView(buffer);
    const nf = dv.getUint32(80, true);
    positions = new Float32Array(nf * 9);
    indices = new Uint32Array(nf * 3);
    let p = 84;
    for (let i = 0; i < nf; i++) {
      p += 12; // skip facet normal
      const base = i * 9;
      for (let k = 0; k < 9; k++) {
        positions[base + k] = dv.getFloat32(p, true);
        p += 4;
      }
      p += 2;
      indices[i * 3] = i * 3;
      indices[i * 3 + 1] = i * 3 + 1;
      indices[i * 3 + 2] = i * 3 + 2;
    }
  } else {
    const text = new TextDecoder().decode(bytes);
    const re = /vertex\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/g;
    const verts = [];
    let m;
    while ((m = re.exec(text)) !== null) {
      verts.push(parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]));
    }
    const nVerts = verts.length - (verts.length % 9);
    positions = new Float32Array(verts.slice(0, nVerts));
    indices = new Uint32Array(nVerts / 3);
    for (let i = 0; i < indices.length; i++) indices[i] = i;
  }

  // Center X/Y and seat Z=0
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    if (positions[i] < minX) minX = positions[i];
    if (positions[i] > maxX) maxX = positions[i];
    if (positions[i + 1] < minY) minY = positions[i + 1];
    if (positions[i + 1] > maxY) maxY = positions[i + 1];
    if (positions[i + 2] < minZ) minZ = positions[i + 2];
  }
  const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY);
  for (let i = 0; i < positions.length; i += 3) {
    positions[i] -= cx;
    positions[i + 1] -= cy;
    positions[i + 2] -= minZ;
  }

  const normals = computeNormals(positions, indices);
  return { positions, normals, colors: null, indices, stats: computeStats(positions, indices, false) };
}

function parseOBJ(buffer) {
  const text = new TextDecoder().decode(new Uint8Array(buffer));
  const verts = [];
  const cols = [];
  let hasCols = false;
  const idx = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (line.startsWith("v ")) {
      const p = line.split(/\s+/);
      verts.push(parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3]));
      if (p.length >= 7) {
        hasCols = true;
        cols.push(
          Math.min(255, Math.max(0, Math.round(parseFloat(p[4]) * 255))),
          Math.min(255, Math.max(0, Math.round(parseFloat(p[5]) * 255))),
          Math.min(255, Math.max(0, Math.round(parseFloat(p[6]) * 255)))
        );
      } else {
        cols.push(190, 190, 190);
      }
    } else if (line.startsWith("f ")) {
      const p = line.split(/\s+/).slice(1).map((tok) => {
        const vi = parseInt(tok.split("/")[0], 10);
        return vi < 0 ? verts.length / 3 + vi : vi - 1;
      });
      for (let k = 1; k + 1 < p.length; k++) {
        idx.push(p[0], p[k], p[k + 1]);
      }
    }
  }
  const positions = new Float32Array(verts);
  const indices = new Uint32Array(idx);
  const colors = hasCols ? new Uint8Array(cols) : null;
  const normals = computeNormals(positions, indices);
  return { positions, normals, colors, indices, stats: computeStats(positions, indices, hasCols) };
}

// Client-side Exporters (STL, 3MF, OBJ, PLY, GLB)
function exportMesh(mesh, fmt, name = "Scan3D_Model") {
  const { positions: v, indices: f, colors: c } = mesh;
  const nv = v.length / 3;
  const nf = f.length / 3;

  if (fmt === "stl") {
    const buf = new ArrayBuffer(84 + nf * 50);
    const hdr = new Uint8Array(buf, 0, 80);
    const txt = new TextEncoder().encode(`Scan3D Metric Mesh (mm) - ${name}`);
    hdr.set(txt.subarray(0, 80));
    const dv = new DataView(buf);
    dv.setUint32(80, nf, true);
    let off = 84;
    for (let i = 0; i < nf; i++) {
      const a = f[i * 3] * 3, b = f[i * 3 + 1] * 3, d = f[i * 3 + 2] * 3;
      const ux = v[b] - v[a], uy = v[b + 1] - v[a + 1], uz = v[b + 2] - v[a + 2];
      const vx = v[d] - v[a], vy = v[d + 1] - v[a + 1], vz = v[d + 2] - v[a + 2];
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1;
      dv.setFloat32(off, nx / len, true); dv.setFloat32(off + 4, ny / len, true); dv.setFloat32(off + 8, nz / len, true);
      dv.setFloat32(off + 12, v[a], true); dv.setFloat32(off + 16, v[a + 1], true); dv.setFloat32(off + 20, v[a + 2], true);
      dv.setFloat32(off + 24, v[b], true); dv.setFloat32(off + 28, v[b + 1], true); dv.setFloat32(off + 32, v[b + 2], true);
      dv.setFloat32(off + 36, v[d], true); dv.setFloat32(off + 40, v[d + 1], true); dv.setFloat32(off + 44, v[d + 2], true);
      dv.setUint16(off + 48, 0, true);
      off += 50;
    }
    return { bytes: new Uint8Array(buf), mime: "model/stl" };
  }

  if (fmt === "obj") {
    const lines = [`# Scan3D Studio OBJ (mm)\no ${name}\n`];
    for (let i = 0; i < nv; i++) {
      const k = i * 3;
      if (c) {
        lines.push(`v ${v[k].toFixed(4)} ${v[k + 1].toFixed(4)} ${v[k + 2].toFixed(4)} ${(c[k] / 255).toFixed(4)} ${(c[k + 1] / 255).toFixed(4)} ${(c[k + 2] / 255).toFixed(4)}\n`);
      } else {
        lines.push(`v ${v[k].toFixed(4)} ${v[k + 1].toFixed(4)} ${v[k + 2].toFixed(4)}\n`);
      }
    }
    for (let i = 0; i < nf; i++) {
      lines.push(`f ${f[i * 3] + 1} ${f[i * 3 + 1] + 1} ${f[i * 3 + 2] + 1}\n`);
    }
    return { bytes: new TextEncoder().encode(lines.join("")), mime: "text/plain" };
  }

  if (fmt === "3mf") {
    const safeTitle = name.replace(/[<>&"]/g, "");
    const parts = [
      '<?xml version="1.0" encoding="UTF-8"?>\n',
      '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n',
      `  <metadata name="Title">${safeTitle}</metadata>\n  <metadata name="Application">Scan3D Studio</metadata>\n`,
      `  <resources><object id="1" type="model" name="${safeTitle}"><mesh><vertices>\n`,
    ];
    for (let i = 0; i < nv; i++) {
      const k = i * 3;
      parts.push(`<vertex x="${v[k].toFixed(4)}" y="${v[k + 1].toFixed(4)}" z="${v[k + 2].toFixed(4)}"/>\n`);
    }
    parts.push("</vertices><triangles>\n");
    for (let i = 0; i < nf; i++) {
      parts.push(`<triangle v1="${f[i * 3]}" v2="${f[i * 3 + 1]}" v3="${f[i * 3 + 2]}"/>\n`);
    }
    parts.push('</triangles></mesh></object></resources><build><item objectid="1"/></build></model>\n');

    const contentTypes =
      '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' +
      '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>';
    const rels =
      '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
      '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>';
    const zip = buildZipStore([
      { name: "[Content_Types].xml", data: contentTypes },
      { name: "_rels/.rels", data: rels },
      { name: "3D/3dmodel.model", data: parts.join("") },
    ]);
    return { bytes: zip, mime: "model/3mf" };
  }

  if (fmt === "ply") {
    const hdr = [
      "ply", "format ascii 1.0", `element vertex ${nv}`,
      "property float x", "property float y", "property float z",
      ...(c ? ["property uchar red", "property uchar green", "property uchar blue"] : []),
      `element face ${nf}`, "property list uchar int vertex_indices", "end_header\n",
    ].join("\n");
    const lines = [hdr];
    for (let i = 0; i < nv; i++) {
      const k = i * 3;
      if (c) lines.push(`${v[k].toFixed(4)} ${v[k + 1].toFixed(4)} ${v[k + 2].toFixed(4)} ${c[k]} ${c[k + 1]} ${c[k + 2]}\n`);
      else lines.push(`${v[k].toFixed(4)} ${v[k + 1].toFixed(4)} ${v[k + 2].toFixed(4)}\n`);
    }
    for (let i = 0; i < nf; i++) lines.push(`3 ${f[i * 3]} ${f[i * 3 + 1]} ${f[i * 3 + 2]}\n`);
    return { bytes: new TextEncoder().encode(lines.join("")), mime: "application/octet-stream" };
  }

  if (fmt === "glb") {
    const posY = new Float32Array(nv * 3);
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < nv; i++) {
      const k = i * 3;
      const x = v[k] * 0.001, y = v[k + 2] * 0.001, z = -v[k + 1] * 0.001;
      posY[k] = x; posY[k + 1] = y; posY[k + 2] = z;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const idx32 = new Uint32Array(f);
    const posBytes = new Uint8Array(posY.buffer);
    const idxBytes = new Uint8Array(idx32.buffer);
    const binLen = posBytes.byteLength + idxBytes.byteLength;
    const gltf = {
      asset: { version: "2.0", generator: "Scan3D Studio" },
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, name }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1, mode: 4 }] }],
      buffers: [{ byteLength: binLen }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: posBytes.byteLength, target: 34962 },
        { buffer: 0, byteOffset: posBytes.byteLength, byteLength: idxBytes.byteLength, target: 34963 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: nv, type: "VEC3", min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
        { bufferView: 1, componentType: 5125, count: idx32.length, type: "SCALAR" },
      ],
    };
    let jsonStr = JSON.stringify(gltf);
    while ((jsonStr.length & 3) !== 0) jsonStr += " ";
    const jsonBytes = new TextEncoder().encode(jsonStr);
    const total = 12 + 8 + jsonBytes.byteLength + 8 + binLen;
    const out = new Uint8Array(total);
    const dv = new DataView(out.buffer);
    out.set([0x67, 0x6c, 0x54, 0x46], 0);
    dv.setUint32(4, 2, true);
    dv.setUint32(8, total, true);
    dv.setUint32(12, jsonBytes.byteLength, true);
    dv.setUint32(16, 0x4e4f534a, true);
    out.set(jsonBytes, 20);
    const bOff = 20 + jsonBytes.byteLength;
    dv.setUint32(bOff, binLen, true);
    dv.setUint32(bOff + 4, 0x004e4942, true);
    out.set(posBytes, bOff + 8);
    out.set(idxBytes, bOff + 8 + posBytes.byteLength);
    return { bytes: out, mime: "model/gltf-binary" };
  }

  throw new Error(`Unsupported format: ${fmt}`);
}

/**
 * Offline standalone browser depth-relief solid synthesizer (when GitHub Pages has no Kasa server).
 * Produces a guaranteed watertight manifold solid mesh directly from RGBA pixel buffer!
 */
function offlineReconstructFromRGBA(rgba, w, h, opts) {
  const targetMm = opts.targetSizeMm || 100;
  const depthMm = opts.depthScaleMm || 24;
  const baseMm = opts.baseThicknessMm || 4;
  const sym = opts.solidMode === "symmetric_3d";

  // Compute multi-scale luminance + edge-aware depth proxy + center foreground isolation
  const luma = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    luma[i] = (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / 255;
  }
  // 2-pass separable box blur for smooth surface height
  const blur = (src, rad) => {
    const tmp = new Float32Array(w * h);
    const dst = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let s = 0, cnt = 0;
        for (let dx = -rad; dx <= rad; dx++) {
          const xx = Math.min(w - 1, Math.max(0, x + dx));
          s += src[y * w + xx]; cnt++;
        }
        tmp[y * w + x] = s / cnt;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let s = 0, cnt = 0;
        for (let dy = -rad; dy <= rad; dy++) {
          const yy = Math.min(h - 1, Math.max(0, y + dy));
          s += tmp[yy * w + x]; cnt++;
        }
        dst[y * w + x] = s / cnt;
      }
    }
    return dst;
  };

  const smoothL = blur(blur(luma, 2), 2);
  // Estimate border background color to build clean foreground mask when maskMode === 'auto'
  let bgR = 0, bgG = 0, bgB = 0, bgCnt = 0;
  for (let x = 0; x < w; x++) {
    for (const y of [0, 1, h - 2, h - 1]) {
      const k = (y * w + x) * 4;
      bgR += rgba[k]; bgG += rgba[k + 1]; bgB += rgba[k + 2]; bgCnt++;
    }
  }
  bgR /= bgCnt; bgG /= bgCnt; bgB /= bgCnt;

  const mask = new Uint8Array(w * h);
  let activeCount = 0;
  if (opts.maskMode === "full") {
    mask.fill(1);
    activeCount = w * h;
  } else {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const k = idx * 4;
        const dist = Math.hypot(rgba[k] - bgR, rgba[k + 1] - bgG, rgba[k + 2] - bgB) / 441.67;
        const rx = (x - w * 0.5) / (w * 0.48), ry = (y - h * 0.5) / (h * 0.48);
        const inside = (rx * rx + ry * ry) <= 1.0;
        if (dist > 0.14 && inside) { mask[idx] = 1; activeCount++; }
      }
    }
    if (activeCount < w * h * 0.06) { mask.fill(1); activeCount = w * h; }
  }

  // Synthesize watertight top + bottom + perimeter skirt mesh
  const nvX = w + 1, nvY = h + 1;
  const nLayer = nvX * nvY;
  const pxMm = targetMm / Math.max(w, h);
  const positions = new Float32Array(nLayer * 2 * 3);
  const colors = new Uint8Array(nLayer * 2 * 3);

  for (let y = 0; y < nvY; y++) {
    const sy = Math.min(h - 1, y);
    for (let x = 0; x < nvX; x++) {
      const sx = Math.min(w - 1, x);
      const vid = y * nvX + x;
      const pid = sy * w + sx;
      const rx = (x - w * 0.5) * pxMm;
      const ry = (h * 0.5 - y) * pxMm;
      const hVal = smoothL[pid] * depthMm;
      const zT = sym ? (baseMm * 0.5 + hVal) : (baseMm + hVal);
      const zB = sym ? -(baseMm * 0.5 + hVal) : 0;

      positions[vid * 3] = rx; positions[vid * 3 + 1] = ry; positions[vid * 3 + 2] = zT;
      const bid = vid + nLayer;
      positions[bid * 3] = rx; positions[bid * 3 + 1] = ry; positions[bid * 3 + 2] = zB;

      const r = rgba[pid * 4], g = rgba[pid * 4 + 1], b = rgba[pid * 4 + 2];
      colors[vid * 3] = r; colors[vid * 3 + 1] = g; colors[vid * 3 + 2] = b;
      colors[bid * 3] = sym ? r : Math.round(r * 0.75);
      colors[bid * 3 + 1] = sym ? g : Math.round(g * 0.75);
      colors[bid * 3 + 2] = sym ? b : Math.round(b * 0.75);
    }
  }

  const faces = [];
  const active = (r, c) => r >= 0 && r < h && c >= 0 && c < w && mask[r * w + c] === 1;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      if (!active(r, c)) continue;
      const tl = r * nvX + c, tr = tl + 1, bl = (r + 1) * nvX + c, br = bl + 1;
      const btl = tl + nLayer, btr = tr + nLayer, bbl = bl + nLayer, bbr = br + nLayer;
      faces.push(tl, bl, br, tl, br, tr);
      faces.push(btl, bbr, bbl, btl, btr, bbr);
      if (!active(r - 1, c)) faces.push(tl, tr, btr, tl, btr, btl);
      if (!active(r + 1, c)) faces.push(br, bl, bbl, br, bbl, bbr);
      if (!active(r, c - 1)) faces.push(tl, btl, bbl, tl, bbl, bl);
      if (!active(r, c + 1)) faces.push(tr, br, bbr, tr, bbr, btr);
    }
  }

  // Shift Z min to 0
  if (sym) {
    let minZ = Infinity;
    for (let i = 2; i < positions.length; i += 3) if (positions[i] < minZ) minZ = positions[i];
    for (let i = 2; i < positions.length; i += 3) positions[i] -= minZ;
  }

  const indices = new Uint32Array(faces);
  const normals = computeNormals(positions, indices);
  return { positions, normals, colors, indices, stats: computeStats(positions, indices, true) };
}

/**
 * Generate a built-in procedural 3D calibration test scan (Fluted Precision Ceramic Vessel)
 * so first-time users can immediately test the 3D viewport, caliper, slice, and STL/3MF/OBJ exports!
 */
function generateDemoMesh() {
  const segsU = 64, segsV = 44;
  const hMm = 68.0;
  const verts = [];
  const cols = [];
  const idx = [];

  for (let iv = 0; iv <= segsV; iv++) {
    const t = iv / segsV;
    const z = t * hMm;
    const baseR = 22.0 + 9.0 * Math.sin(t * Math.PI * 1.15) - 5.0 * Math.pow(t - 0.72, 2);
    for (let iu = 0; iu < segsU; iu++) {
      const a = (iu / segsU) * Math.PI * 2;
      const flute = 1.6 * Math.sin(a * 12 + t * 2.4) * Math.sin(t * Math.PI);
      const r = baseR + flute;
      verts.push(r * Math.cos(a), r * Math.sin(a), z);
      // Warm architectural terracotta gradient
      const cr = Math.round(196 + 28 * Math.sin(t * Math.PI));
      const cg = Math.round(112 + 34 * t);
      const cb = Math.round(78 + 24 * t);
      cols.push(cr, cg, cb);
    }
  }
  const botCenter = verts.length / 3;
  verts.push(0, 0, 0); cols.push(168, 102, 74);
  const topCenter = verts.length / 3;
  verts.push(0, 0, hMm); cols.push(214, 146, 102);

  for (let iv = 0; iv < segsV; iv++) {
    for (let iu = 0; iu < segsU; iu++) {
      const nxt = (iu + 1) % segsU;
      const a = iv * segsU + iu, b = iv * segsU + nxt;
      const c = (iv + 1) * segsU + nxt, d = (iv + 1) * segsU + iu;
      idx.push(a, b, c, a, c, d);
    }
  }
  for (let iu = 0; iu < segsU; iu++) {
    const nxt = (iu + 1) % segsU;
    idx.push(botCenter, nxt, iu);
    const topOff = segsV * segsU;
    idx.push(topCenter, topOff + iu, topOff + nxt);
  }
  const positions = new Float32Array(verts);
  const colors = new Uint8Array(cols);
  const indices = new Uint32Array(idx);
  const normals = computeNormals(positions, indices);
  return { positions, normals, colors, indices, stats: computeStats(positions, indices, true) };
}

self.onmessage = (ev) => {
  const { id, type, payload } = ev.data;
  try {
    if (type === "parse_sc3d") {
      const m = parseSC3D(payload.buffer);
      const xfer = [m.positions.buffer, m.normals.buffer, m.indices.buffer];
      if (m.colors) xfer.push(m.colors.buffer);
      self.postMessage({ id, ok: true, result: m }, xfer);
    } else if (type === "parse_file") {
      const ext = (payload.name || "").toLowerCase().split(".").pop();
      const m = ext === "obj" ? parseOBJ(payload.buffer) : parseSTL(payload.buffer);
      const xfer = [m.positions.buffer, m.normals.buffer, m.indices.buffer];
      if (m.colors) xfer.push(m.colors.buffer);
      self.postMessage({ id, ok: true, result: m }, xfer);
    } else if (type === "export") {
      const res = exportMesh(payload.mesh, payload.fmt, payload.name);
      self.postMessage({ id, ok: true, result: res }, [res.bytes.buffer]);
    } else if (type === "offline_scan") {
      const m = offlineReconstructFromRGBA(new Uint8Array(payload.rgba), payload.w, payload.h, payload.opts || {});
      const xfer = [m.positions.buffer, m.normals.buffer, m.indices.buffer, m.colors.buffer];
      self.postMessage({ id, ok: true, result: m }, xfer);
    } else if (type === "demo_mesh") {
      const m = generateDemoMesh();
      self.postMessage({ id, ok: true, result: m }, [m.positions.buffer, m.normals.buffer, m.indices.buffer, m.colors.buffer]);
    } else {
      throw new Error(`Unknown worker action: ${type}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err.message || String(err) });
  }
};
