/**
 * Zero-dependency ISO/IEC 18004 QR Code Generator (Byte Mode, ECC Level L/M, Versions 1..10).
 * Generates crisp vector SVG for instant phone-to-Kasa HTTPS pairing without external requests.
 */

const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
(() => {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) GF_EXP[i] = GF_EXP[i - 255];
})();

function gfMul(a, b) {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function rsGeneratorPoly(degree) {
  let poly = new Uint8Array([1]);
  for (let i = 0; i < degree; i++) {
    const next = new Uint8Array(poly.length + 1);
    const factor = GF_EXP[i];
    for (let j = 0; j < poly.length; j++) {
      next[j] ^= poly[j];
      next[j + 1] ^= gfMul(poly[j], factor);
    }
    poly = next;
  }
  return poly;
}

function rsEncode(data, ecCount) {
  const gen = rsGeneratorPoly(ecCount);
  const res = new Uint8Array(data.length + ecCount);
  res.set(data);
  for (let i = 0; i < data.length; i++) {
    const coef = res[i];
    if (coef !== 0) {
      for (let j = 0; j < gen.length; j++) {
        res[i + j] ^= gfMul(gen[j], coef);
      }
    }
  }
  return res.slice(data.length);
}

// Version table for ECC Level L (handles up to 271 UTF-8 bytes comfortably for any HTTPS URL)
// [version, totalCodewords, ecPerBlock, numBlocksG1, dataPerG1, numBlocksG2, dataPerG2, alignCoords]
const VERSION_L = [
  null,
  [1, 26, 7, 1, 19, 0, 0, []],
  [2, 44, 10, 1, 34, 0, 0, [6, 18]],
  [3, 70, 15, 1, 55, 0, 0, [6, 22]],
  [4, 100, 20, 1, 80, 0, 0, [6, 26]],
  [5, 134, 26, 1, 108, 0, 0, [6, 30]],
  [6, 172, 18, 2, 68, 0, 0, [6, 34]],
  [7, 196, 20, 2, 78, 0, 0, [6, 22, 38]],
  [8, 242, 24, 2, 97, 0, 0, [6, 24, 42]],
  [9, 292, 30, 2, 116, 0, 0, [6, 26, 46]],
  [10, 346, 18, 2, 68, 2, 69, [6, 28, 50]],
];

function computeFormatBits(ecLevelBits, mask) {
  const data = (ecLevelBits << 3) | mask;
  let rem = data << 10;
  for (let i = 14; i >= 10; i--) {
    if ((rem >> i) & 1) rem ^= 0x537 << (i - 10);
  }
  return ((data << 10) | rem) ^ 0x5412;
}

function computeVersionBits(ver) {
  let rem = ver << 12;
  for (let i = 17; i >= 12; i--) {
    if ((rem >> i) & 1) rem ^= 0x1f25 << (i - 12);
  }
  return (ver << 12) | rem;
}

export function encodeQrMatrix(text) {
  const bytes = new TextEncoder().encode(text);
  let spec = null;
  for (let v = 1; v < VERSION_L.length; v++) {
    const s = VERSION_L[v];
    const dataCap = s[3] * s[4] + s[5] * s[6];
    const hdrBytes = v <= 9 ? 2 : 3;
    if (bytes.length + hdrBytes <= dataCap) {
      spec = s;
      break;
    }
  }
  if (!spec) throw new Error("URL too long for QR code");

  const [ver, , ecPerBlock, b1, d1, b2, d2, align] = spec;
  const dataCap = b1 * d1 + b2 * d2;
  const size = ver * 4 + 17;

  // Pack bit buffer: Mode 0100 (Byte), Char count (8 bits for v<=9, 16 for v>=10), payload, terminator
  const bits = [];
  const pushBits = (val, len) => {
    for (let i = len - 1; i >= 0; i--) bits.push((val >> i) & 1);
  };
  pushBits(0b0100, 4);
  pushBits(bytes.length, ver <= 9 ? 8 : 16);
  for (const b of bytes) pushBits(b, 8);
  const totalDataBits = dataCap * 8;
  for (let i = 0; i < 4 && bits.length < totalDataBits; i++) bits.push(0);
  while (bits.length % 8 !== 0) bits.push(0);
  const padBytes = [0xec, 0x11];
  let pIdx = 0;
  while (bits.length < totalDataBits) {
    pushBits(padBytes[pIdx++ & 1], 8);
  }

  const dataCW = new Uint8Array(dataCap);
  for (let i = 0; i < dataCap; i++) {
    let v = 0;
    for (let b = 0; b < 8; b++) v = (v << 1) | bits[i * 8 + b];
    dataCW[i] = v;
  }

  // Split blocks & compute RS ECC
  const dataBlocks = [];
  const ecBlocks = [];
  let off = 0;
  for (let i = 0; i < b1; i++) {
    const blk = dataCW.slice(off, off + d1);
    off += d1;
    dataBlocks.push(blk);
    ecBlocks.push(rsEncode(blk, ecPerBlock));
  }
  for (let i = 0; i < b2; i++) {
    const blk = dataCW.slice(off, off + d2);
    off += d2;
    dataBlocks.push(blk);
    ecBlocks.push(rsEncode(blk, ecPerBlock));
  }

  const finalCW = [];
  const maxD = Math.max(d1, d2);
  for (let i = 0; i < maxD; i++) {
    for (const blk of dataBlocks) if (i < blk.length) finalCW.push(blk[i]);
  }
  for (let i = 0; i < ecPerBlock; i++) {
    for (const blk of ecBlocks) finalCW.push(blk[i]);
  }

  const mat = Array.from({ length: size }, () => new Uint8Array(size));
  const isFn = Array.from({ length: size }, () => new Uint8Array(size));

  const setMod = (r, c, val, fn = false) => {
    if (r < 0 || r >= size || c < 0 || c >= size) return;
    mat[r][c] = val ? 1 : 0;
    if (fn) isFn[r][c] = 1;
  };

  const drawFinder = (r0, c0) => {
    for (let dr = -1; dr <= 7; dr++) {
      for (let dc = -1; dc <= 7; dc++) {
        const r = r0 + dr;
        const c = c0 + dc;
        if (r < 0 || r >= size || c < 0 || c >= size) continue;
        const on =
          (dr >= 0 && dr <= 6 && (dc === 0 || dc === 6)) ||
          (dc >= 0 && dc <= 6 && (dr === 0 || dr === 6)) ||
          (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4);
        setMod(r, c, on, true);
      }
    }
  };
  drawFinder(0, 0);
  drawFinder(0, size - 7);
  drawFinder(size - 7, 0);

  // Timing patterns
  for (let i = 8; i < size - 8; i++) {
    setMod(6, i, (i & 1) === 0, true);
    setMod(i, 6, (i & 1) === 0, true);
  }

  // Alignment patterns
  for (const r of align) {
    for (const c of align) {
      if (isFn[r][c]) continue;
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const d = Math.max(Math.abs(dr), Math.abs(dc));
          setMod(r + dr, c + dc, d !== 1, true);
        }
      }
    }
  }

  // Reserve format & version info areas
  for (let i = 0; i <= 8; i++) {
    if (i !== 6) {
      isFn[8][i] = 1;
      isFn[i][8] = 1;
    }
  }
  for (let i = size - 8; i < size; i++) {
    isFn[8][i] = 1;
    isFn[i][8] = 1;
  }
  setMod(size - 8, 8, 1, true); // Dark module

  if (ver >= 7) {
    const vBits = computeVersionBits(ver);
    for (let i = 0; i < 18; i++) {
      const bit = (vBits >> i) & 1;
      const a = Math.floor(i / 3);
      const b = size - 11 + (i % 3);
      setMod(a, b, bit, true);
      setMod(b, a, bit, true);
    }
  }

  // Place data bits in zigzag columns
  let bitIdx = 0;
  const totalBits = finalCW.length * 8;
  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    const upward = (((size - 1 - right) >> 1) & 1) === 0;
    for (let vert = 0; vert < size; vert++) {
      const r = upward ? size - 1 - vert : vert;
      for (let j = 0; j < 2; j++) {
        const c = right - j;
        if (isFn[r][c]) continue;
        let bit = 0;
        if (bitIdx < totalBits) {
          bit = (finalCW[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1;
        }
        bitIdx++;
        // Mask 0: (r + c) % 2 === 0
        if (((r + c) & 1) === 0) bit ^= 1;
        mat[r][c] = bit;
      }
    }
  }

  // Write format bits (ECC L = 01, Mask 0 = 000) — ISO/IEC 18004 Fig. 25 (both copies!)
  const fmt = computeFormatBits(0b01, 0);
  for (let i = 0; i <= 5; i++) setMod(8, i, (fmt >> (14 - i)) & 1, true);
  setMod(8, 7, (fmt >> 8) & 1, true);
  setMod(8, 8, (fmt >> 7) & 1, true);
  setMod(7, 8, (fmt >> 6) & 1, true);
  for (let i = 9; i < 15; i++) setMod(14 - i, 8, (fmt >> (14 - i)) & 1, true);
  for (let i = 0; i < 8; i++) setMod(8, size - 1 - i, (fmt >> i) & 1, true);
  for (let i = 0; i < 7; i++) setMod(size - 1 - i, 8, (fmt >> (14 - i)) & 1, true);

  return mat;
}

export function renderQrSvg(text, sizePx = 220) {
  const mat = encodeQrMatrix(text);
  const n = mat.length;
  const quiet = 4;
  const full = n + quiet * 2;
  const rects = [];
  for (let r = 0; r < n; r++) {
    let runStart = -1;
    for (let c = 0; c <= n; c++) {
      const on = c < n && mat[r][c] === 1;
      if (on && runStart === -1) runStart = c;
      else if (!on && runStart !== -1) {
        rects.push(`<rect x="${runStart + quiet}" y="${r + quiet}" width="${c - runStart}" height="1"/>`);
        runStart = -1;
      }
    }
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${sizePx}" height="${sizePx}" viewBox="0 0 ${full} ${full}" shape-rendering="crispEdges" role="img" aria-label="QR Code"><rect width="${full}" height="${full}" fill="#FFFFFF"/><g fill="#111315">${rects.join("")}</g></svg>`;
}
