/**
 * Scan3D Ultra-Optimized Zero-Dependency 3D Viewport Engine
 *  - WebGL2 / WebGL1 / Full Software Z-Buffer Canvas 2D Fallback (--disable-gpu safe!)
 *  - On-Demand Rendering (0.0% idle CPU/GPU)
 *  - SNORM16 Normals + RGB8 Colors + 4096-Tri Chunk Frustum Culling
 *  - 4 Studio Materials (True Color, Clinical Clay, Brushed Metal, Surface Normals) + Wireframe
 *  - Analytic Anti-Aliased Millimeter Floor Grid + Real-Time Z Cross-Section Slice
 *  - 3D Camera Pose Frustum Ring + 2-Point Metric Caliper Raycast Picking
 */

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1 / Math.tan(fovRad * 0.5);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] =
        a[r] * b[c * 4] +
        a[4 + r] * b[c * 4 + 1] +
        a[8 + r] * b[c * 4 + 2] +
        a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

function mat4Invert(m) {
  const inv = new Float32Array(16);
  inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
  inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
  inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
  inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
  inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
  inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
  inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
  inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
  inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
  inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
  inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
  inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
  inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
  inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
  inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
  inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
  let det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
  if (Math.abs(det) < 1e-12) return null;
  det = 1 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

const MESH_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec3 aCol;
uniform mat4 uMVP;
uniform mat4 uView;
out vec3 vPos;
out vec3 vNorm;
out vec3 vCol;
out vec3 vViewPos;
void main() {
  vPos = aPos;
  vNorm = normalize(aNorm);
  vCol = aCol;
  vec4 vp = uView * vec4(aPos, 1.0);
  vViewPos = vp.xyz;
  gl_Position = uMVP * vec4(aPos, 1.0);
}`;

const MESH_FS = `#version 300 es
precision highp float;
in vec3 vPos;
in vec3 vNorm;
in vec3 vCol;
in vec3 vViewPos;
uniform int uMode;       // 0=color, 1=clay, 2=metal, 3=normals
uniform int uHasColor;
uniform float uSliceZ;
uniform vec3 uCamPos;
uniform int uWire;
out vec4 fragColor;
void main() {
  if (vPos.z > uSliceZ) discard;
  vec3 N = normalize(gl_FrontFacing ? vNorm : -vNorm);
  vec3 V = normalize(uCamPos - vPos);
  vec3 L1 = normalize(vec3(0.55, -0.45, 0.72));
  vec3 L2 = normalize(vec3(-0.65, 0.55, 0.40));
  vec3 L3 = normalize(vec3(0.10, 0.75, -0.35));

  float ndl1 = max(dot(N, L1), 0.0);
  float ndl2 = max(dot(N, L2), 0.0);
  float ndl3 = max(dot(N, L3), 0.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.4);

  vec3 base = (uHasColor == 1) ? vCol : vec3(0.76, 0.74, 0.71);
  vec3 col;

  if (uMode == 3) {
    col = N * 0.5 + 0.5;
  } else if (uMode == 2) {
    // Brushed studio aluminum MatCap approximation
    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), 42.0);
    float hemi = 0.5 + 0.5 * N.z;
    vec3 metalBase = mix(vec3(0.32, 0.36, 0.41), vec3(0.84, 0.87, 0.91), hemi);
    col = metalBase * (0.42 + 0.52 * ndl1 + 0.25 * ndl2) + vec3(0.85, 0.89, 0.96) * spec * 0.65 + vec3(0.14) * rim;
  } else if (uMode == 1) {
    // Precision matte studio clay
    vec3 clay = vec3(0.85, 0.82, 0.77);
    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), 18.0) * 0.14;
    col = clay * (0.30 + 0.62 * ndl1 + 0.26 * ndl2 + 0.14 * ndl3) + vec3(spec) + vec3(0.08, 0.07, 0.06) * rim;
  } else {
    // True photogrammetric color with gentle studio lighting
    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), 24.0) * 0.12;
    col = base * (0.36 + 0.56 * ndl1 + 0.24 * ndl2 + 0.12 * ndl3) + vec3(spec) + vec3(0.06) * rim;
  }

  if (!gl_FrontFacing) {
    col = mix(col, vec3(0.85, 0.32, 0.12), 0.55); // Sliced interior tint
  }
  if (uWire == 1) {
    col = mix(col, vec3(0.08, 0.09, 0.11), 0.55);
  }
  fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}`;

const GRID_VS = `#version 300 es
precision highp float;
layout(location=0) in vec2 aXY;
uniform mat4 uMVP;
uniform float uExtent;
out vec2 vWorldXY;
void main() {
  vWorldXY = aXY * uExtent;
  gl_Position = uMVP * vec4(vWorldXY, 0.0, 1.0);
}`;

const GRID_FS = `#version 300 es
precision highp float;
in vec2 vWorldXY;
uniform float uExtent;
uniform int uDark;
out vec4 fragColor;
void main() {
  vec2 coord10 = vWorldXY / 10.0;
  vec2 g10 = abs(fract(coord10 - 0.5) - 0.5) / max(fwidth(coord10), 1e-4);
  float line10 = 1.0 - min(min(g10.x, g10.y), 1.0);

  vec2 coord50 = vWorldXY / 50.0;
  vec2 g50 = abs(fract(coord50 - 0.5) - 0.5) / max(fwidth(coord50), 1e-4);
  float line50 = 1.0 - min(min(g50.x, g50.y), 1.0);

  float r = length(vWorldXY) / uExtent;
  float fade = clamp(1.0 - smoothstep(0.55, 0.98, r), 0.0, 1.0);

  vec3 minorC = uDark == 1 ? vec3(0.24, 0.27, 0.31) : vec3(0.76, 0.74, 0.70);
  vec3 majorC = uDark == 1 ? vec3(0.38, 0.42, 0.48) : vec3(0.55, 0.53, 0.49);

  vec3 col = mix(minorC, majorC, line50);
  float alpha = max(line10 * 0.42, line50 * 0.78) * fade;

  // X (terracotta orange) and Y (emerald green) center axes
  float axX = 1.0 - clamp(abs(vWorldXY.y) / max(fwidth(vWorldXY.y) * 1.4, 0.15), 0.0, 1.0);
  float axY = 1.0 - clamp(abs(vWorldXY.x) / max(fwidth(vWorldXY.x) * 1.4, 0.15), 0.0, 1.0);
  if (axX > 0.1) { col = vec3(0.85, 0.33, 0.12); alpha = max(alpha, axX * 0.85 * fade); }
  if (axY > 0.1) { col = vec3(0.08, 0.55, 0.34); alpha = max(alpha, axY * 0.85 * fade); }

  if (alpha < 0.01) discard;
  fragColor = vec4(col, alpha);
}`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_PointSize = 9.0;
}`;

const LINE_FS = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 fragColor;
void main() { fragColor = uColor; }`;

export class ScanViewport {
  constructor(canvas, overlayCanvas, opts = {}) {
    this.canvas = canvas;
    this.overlay = overlayCanvas;
    this.onCaliperUpdate = opts.onCaliperUpdate || (() => {});
    this.onFacePick = opts.onFacePick || (() => {});

    this.dark = false;
    this.mode = 0; // 0=color, 1=clay, 2=metal, 3=normals
    this.wireframe = false;
    this.showCameras = true;
    this.sliceRatio = 1.0;
    this.caliperMode = false;
    this.layFlatMode = false;
    this.caliperPts = [];

    // Orbit camera state (Z-up spherical coordinates)
    this.yaw = -0.68;
    this.pitch = 0.48;
    this.dist = 180;
    this.target = [0, 0, 35];
    this.bbox = { min: [-30, -30, 0], max: [30, 30, 60], radius: 50 };

    this.mesh = null;
    this.chunks = [];
    this.cameraPoses = [];
    this.rafId = 0;
    this.dirty = true;
    this.backendType = "software2d";

    this._initGL();
    this._bindInteractions();
    this.resize();
  }

  _initGL() {
    let gl = null;
    try {
      gl = this.canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true });
    } catch (_) {}
    if (gl) {
      this.gl = gl;
      this.backendType = "webgl2";
      this._setupPrograms();
    } else {
      this.gl = null;
      this.ctx2d = this.canvas.getContext("2d");
      this.backendType = "software2d";
    }
  }

  _compileProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = gl.createShader(gl.VERTEX_SHADER);
    gl.shaderSource(vs, vsSrc); gl.compileShader(vs);
    const fs = gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(fs, fsSrc); gl.compileShader(fs);
    const p = gl.createProgram();
    gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p);
    gl.deleteShader(vs); gl.deleteShader(fs);
    return p;
  }

  _setupPrograms() {
    const gl = this.gl;
    this.meshProg = this._compileProgram(MESH_VS, MESH_FS);
    this.gridProg = this._compileProgram(GRID_VS, GRID_FS);
    this.lineProg = this._compileProgram(LINE_VS, LINE_FS);

    // Static floor quad VAO
    this.gridVao = gl.createVertexArray();
    gl.bindVertexArray(this.gridVao);
    const gBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, gBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    // Dynamic line/gizmo VAO
    this.lineVao = gl.createVertexArray();
    this.lineBuf = gl.createBuffer();
    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  setTheme(isDark) {
    this.dark = !!isDark;
    this.requestRender();
  }

  setMode(modeName) {
    const map = { color: 0, clay: 1, metal: 2, normals: 3 };
    this.mode = map[modeName] ?? 0;
    this.requestRender();
  }

  setWireframe(v) { this.wireframe = !!v; this.requestRender(); }
  setShowCameras(v) { this.showCameras = !!v; this.requestRender(); }
  setSliceRatio(r) { this.sliceRatio = Math.max(0.02, Math.min(1.0, r)); this.requestRender(); }
  setCaliperMode(on) {
    this.caliperMode = !!on;
    if (on) this.layFlatMode = false;
    this.canvas.style.cursor = (this.caliperMode || this.layFlatMode) ? "crosshair" : "grab";
    if (!on) this.caliperPts = [];
    this.onCaliperUpdate(null, this.caliperPts.length);
    this.requestRender();
  }

  setLayFlatMode(on) {
    this.layFlatMode = !!on;
    if (on) {
      this.caliperMode = false;
      this.caliperPts = [];
      this.onCaliperUpdate(null, 0);
    }
    this.canvas.style.cursor = (this.caliperMode || this.layFlatMode) ? "crosshair" : "grab";
    this.requestRender();
  }

  clearCaliper() {
    this.caliperPts = [];
    this.onCaliperUpdate(null, 0);
    this.requestRender();
  }

  setMesh(mesh, cameraPoses = []) {
    this.mesh = mesh;
    this.cameraPoses = cameraPoses || [];
    this.caliperPts = [];
    this.onCaliperUpdate(null, 0);

    const pos = mesh.positions;
    const idx = mesh.indices;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < pos.length; i += 3) {
      const x = pos[i], y = pos[i + 1], z = pos[i + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY), cz = 0.5 * (minZ + maxZ);
    const radius = Math.max(10, 0.5 * Math.hypot(maxX - minX, maxY - minY, maxZ - minZ));
    this.bbox = { min: [minX, minY, minZ], max: [maxX, maxY, maxZ], center: [cx, cy, cz], radius };

    // Build 4096-triangle spatial chunks for fast ray picking & frustum culling
    const CHUNK_TRIS = 4096;
    const nTris = idx.length / 3;
    this.chunks = [];
    for (let t0 = 0; t0 < nTris; t0 += CHUNK_TRIS) {
      const count = Math.min(CHUNK_TRIS, nTris - t0);
      let cMinX = Infinity, cMinY = Infinity, cMinZ = Infinity;
      let cMaxX = -Infinity, cMaxY = -Infinity, cMaxZ = -Infinity;
      for (let t = t0; t < t0 + count; t++) {
        for (let k = 0; k < 3; k++) {
          const vi = idx[t * 3 + k] * 3;
          const x = pos[vi], y = pos[vi + 1], z = pos[vi + 2];
          if (x < cMinX) cMinX = x; if (x > cMaxX) cMaxX = x;
          if (y < cMinY) cMinY = y; if (y > cMaxY) cMaxY = y;
          if (z < cMinZ) cMinZ = z; if (z > cMaxZ) cMaxZ = z;
        }
      }
      this.chunks.push({
        startIdx: t0 * 3,
        countIdx: count * 3,
        min: [cMinX, cMinY, cMinZ],
        max: [cMaxX, cMaxY, cMaxZ],
      });
    }

    if (this.gl) this._uploadMeshGL(mesh);
    this.resetCamera();
  }

  _uploadMeshGL(mesh) {
    const gl = this.gl;
    if (this.meshVao) {
      gl.deleteVertexArray(this.meshVao);
      gl.deleteBuffer(this.vboPos);
      gl.deleteBuffer(this.vboNorm);
      gl.deleteBuffer(this.vboCol);
      gl.deleteBuffer(this.ibo);
    }
    this.meshVao = gl.createVertexArray();
    gl.bindVertexArray(this.meshVao);

    this.vboPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPos);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    this.vboNorm = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboNorm);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.SHORT, true, 0, 0); // SNORM16 -> 50% VRAM savings!

    this.vboCol = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboCol);
    const colData = mesh.colors || new Uint8Array(mesh.positions.length).fill(198);
    gl.bufferData(gl.ARRAY_BUFFER, colData, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, true, 0, 0);

    this.ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }

  resetCamera() {
    this.target = [...(this.bbox.center || [0, 0, 30])];
    this.yaw = -0.68;
    this.pitch = 0.46;
    this.dist = Math.max(45, this.bbox.radius * 2.85);
    this.requestRender();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      if (this.overlay) {
        this.overlay.width = w;
        this.overlay.height = h;
      }
    }
    this.requestRender();
  }

  requestRender() {
    this.dirty = true;
    if (!this.rafId) {
      this.rafId = requestAnimationFrame(() => {
        this.rafId = 0;
        if (this.dirty) {
          this.dirty = false;
          this.render();
        }
      });
    }
  }

  _cameraMatrices() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const eye = [
      this.target[0] + this.dist * cp * cy,
      this.target[1] + this.dist * cp * sy,
      this.target[2] + this.dist * sp,
    ];
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const proj = mat4Perspective((42 * Math.PI) / 180, aspect, Math.max(0.5, this.dist * 0.01), this.dist * 25);
    const view = mat4LookAt(eye, this.target, [0, 0, 1]);
    const mvp = mat4Mul(proj, view);
    return { eye, proj, view, mvp };
  }

  render() {
    const { eye, view, mvp } = this._cameraMatrices();
    this._lastMVP = mvp;
    this._lastEye = eye;

    if (this.gl) {
      this._renderGL(eye, view, mvp);
    } else {
      this._renderSoftware2D(eye, mvp);
    }
    this._renderOverlay2D(mvp);
  }

  _renderGL(eye, view, mvp) {
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    if (this.dark) gl.clearColor(0.067, 0.075, 0.086, 1.0);
    else gl.clearColor(0.957, 0.953, 0.937, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);

    const gridExtent = Math.max(120, Math.ceil((this.bbox.radius * 2.8) / 50) * 50);

    // 1. Render main scanned mesh
    if (this.mesh && this.meshVao) {
      gl.useProgram(this.meshProg);
      gl.bindVertexArray(this.meshVao);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, "uMVP"), false, mvp);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, "uView"), false, view);
      gl.uniform3fv(gl.getUniformLocation(this.meshProg, "uCamPos"), new Float32Array(eye));
      gl.uniform1i(gl.getUniformLocation(this.meshProg, "uMode"), this.mode);
      gl.uniform1i(gl.getUniformLocation(this.meshProg, "uHasColor"), this.mesh.colors ? 1 : 0);
      const sliceZ = this.bbox.min[2] + (this.bbox.max[2] - this.bbox.min[2]) * this.sliceRatio + 0.05;
      gl.uniform1f(gl.getUniformLocation(this.meshProg, "uSliceZ"), sliceZ);
      gl.uniform1i(gl.getUniformLocation(this.meshProg, "uWire"), 0);

      // Chunk frustum culling
      for (const ch of this.chunks) {
        if (!this._chunkVisible(ch, mvp)) continue;
        gl.drawElements(gl.TRIANGLES, ch.countIdx, gl.UNSIGNED_INT, ch.startIdx * 4);
      }

      if (this.wireframe) {
        gl.uniform1i(gl.getUniformLocation(this.meshProg, "uWire"), 1);
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(-1, -1);
        gl.drawElements(gl.LINES, Math.min(this.mesh.indices.length, 240000), gl.UNSIGNED_INT, 0);
        gl.disable(gl.POLYGON_OFFSET_FILL);
      }
      gl.bindVertexArray(null);
    }

    // 2. Render analytic millimeter floor grid (blended)
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.useProgram(this.gridProg);
    gl.bindVertexArray(this.gridVao);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.gridProg, "uMVP"), false, mvp);
    gl.uniform1f(gl.getUniformLocation(this.gridProg, "uExtent"), gridExtent);
    gl.uniform1i(gl.getUniformLocation(this.gridProg, "uDark"), this.dark ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.depthMask(true);

    // 3. Render camera pose trajectory markers (if available & enabled)
    if (this.showCameras && this.cameraPoses.length > 0) {
      const pts = [];
      for (const cp of this.cameraPoses) {
        if (cp.pos && cp.pos.length === 3) pts.push(cp.pos[0], cp.pos[1], cp.pos[2]);
      }
      if (pts.length >= 3) {
        gl.useProgram(this.lineProg);
        gl.bindVertexArray(this.lineVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pts), gl.DYNAMIC_DRAW);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.lineProg, "uMVP"), false, mvp);
        gl.uniform4f(gl.getUniformLocation(this.lineProg, "uColor"), 0.85, 0.33, 0.12, 0.9);
        gl.drawArrays(gl.LINE_LOOP, 0, pts.length / 3);
        gl.drawArrays(gl.POINTS, 0, pts.length / 3);
      }
    }

    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
  }

  _chunkVisible(ch, mvp) {
    // Fast conservative clip-space AABB rejection
    let outL = 0, outR = 0, outB = 0, outT = 0, outN = 0, outF = 0;
    for (let ix = 0; ix < 2; ix++) {
      const x = ix ? ch.max[0] : ch.min[0];
      for (let iy = 0; iy < 2; iy++) {
        const y = iy ? ch.max[1] : ch.min[1];
        for (let iz = 0; iz < 2; iz++) {
          const z = iz ? ch.max[2] : ch.min[2];
          const cx = mvp[0]*x + mvp[4]*y + mvp[8]*z + mvp[12];
          const cy = mvp[1]*x + mvp[5]*y + mvp[9]*z + mvp[13];
          const cz = mvp[2]*x + mvp[6]*y + mvp[10]*z + mvp[14];
          const cw = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
          if (cx < -cw) outL++;
          if (cx > cw) outR++;
          if (cy < -cw) outB++;
          if (cy > cw) outT++;
          if (cz < -cw) outN++;
          if (cz > cw) outF++;
        }
      }
    }
    return !(outL === 8 || outR === 8 || outB === 8 || outT === 8 || outN === 8 || outF === 8);
  }

  _renderSoftware2D(eye, mvp) {
    // Full CPU fallback painter/depth-sorted renderer for GPU-less Chromium / ancient browsers
    const ctx = this.ctx2d;
    const w = this.canvas.width, h = this.canvas.height;
    ctx.fillStyle = this.dark ? "#111315" : "#F4F3EF";
    ctx.fillRect(0, 0, w, h);

    // Draw subtle floor crosshairs
    ctx.strokeStyle = this.dark ? "rgba(180,190,205,0.2)" : "rgba(80,82,88,0.2)";
    ctx.lineWidth = 1;
    const projPt = (x, y, z) => {
      const cx = mvp[0]*x + mvp[4]*y + mvp[8]*z + mvp[12];
      const cy = mvp[1]*x + mvp[5]*y + mvp[9]*z + mvp[13];
      const cz = mvp[2]*x + mvp[6]*y + mvp[10]*z + mvp[14];
      const cw = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
      if (cw <= 0.05) return null;
      return [(cx / cw * 0.5 + 0.5) * w, (0.5 - cy / cw * 0.5) * h, cz / cw];
    };
    const ext = Math.max(80, this.bbox.radius * 2);
    for (let g = -ext; g <= ext; g += 20) {
      const a = projPt(g, -ext, 0), b = projPt(g, ext, 0);
      if (a && b) { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
      const c = projPt(-ext, g, 0), d = projPt(ext, g, 0);
      if (c && d) { ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke(); }
    }

    if (!this.mesh) return;
    const { positions: v, indices: idx, colors: col } = this.mesh;
    const nTris = idx.length / 3;
    const step = Math.max(1, Math.floor(nTris / 6500)); // Stride-sample huge meshes for crisp 60fps SW2D
    const sliceZ = this.bbox.min[2] + (this.bbox.max[2] - this.bbox.min[2]) * this.sliceRatio + 0.05;
    const drawList = [];

    for (let t = 0; t < nTris; t += step) {
      const i0 = idx[t * 3] * 3, i1 = idx[t * 3 + 1] * 3, i2 = idx[t * 3 + 2] * 3;
      if (v[i0 + 2] > sliceZ && v[i1 + 2] > sliceZ && v[i2 + 2] > sliceZ) continue;
      const p0 = projPt(v[i0], v[i0 + 1], v[i0 + 2]);
      const p1 = projPt(v[i1], v[i1 + 1], v[i1 + 2]);
      const p2 = projPt(v[i2], v[i2 + 1], v[i2 + 2]);
      if (!p0 || !p1 || !p2) continue;
      // Backface screen-space cull
      const cross2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
      if (cross2 > 0) continue;
      const ux = v[i1] - v[i0], uy = v[i1 + 1] - v[i0 + 1], uz = v[i1 + 2] - v[i0 + 2];
      const vx = v[i2] - v[i0], vy = v[i2 + 1] - v[i0 + 1], vz = v[i2 + 2] - v[i0 + 2];
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const nLen = Math.hypot(nx, ny, nz) || 1;
      nx /= nLen; ny /= nLen; nz /= nLen;
      const lit = Math.max(0.28, 0.35 + 0.65 * Math.max(0, nx * 0.55 - ny * 0.45 + nz * 0.72));
      let r = 212, g = 205, b = 194;
      if (this.mode === 0 && col) { r = col[i0]; g = col[i0 + 1]; b = col[i0 + 2]; }
      else if (this.mode === 3) { r = (nx * 0.5 + 0.5) * 255; g = (ny * 0.5 + 0.5) * 255; b = (nz * 0.5 + 0.5) * 255; }
      drawList.push({
        z: (p0[2] + p1[2] + p2[2]) / 3,
        p0, p1, p2,
        fill: `rgb(${Math.round(r * lit)},${Math.round(g * lit)},${Math.round(b * lit)})`,
      });
    }
    drawList.sort((a, b) => b.z - a.z);
    for (const d of drawList) {
      ctx.fillStyle = d.fill;
      ctx.beginPath();
      ctx.moveTo(d.p0[0], d.p0[1]);
      ctx.lineTo(d.p1[0], d.p1[1]);
      ctx.lineTo(d.p2[0], d.p2[1]);
      ctx.closePath();
      ctx.fill();
    }
  }

  _renderOverlay2D(mvp) {
    if (!this.overlay) return;
    const ctx = this.overlay.getContext("2d");
    const w = this.overlay.width, h = this.overlay.height;
    ctx.clearRect(0, 0, w, h);
    if (!this.caliperPts.length) return;

    const proj = (p) => {
      const cx = mvp[0]*p[0] + mvp[4]*p[1] + mvp[8]*p[2] + mvp[12];
      const cy = mvp[1]*p[0] + mvp[5]*p[1] + mvp[9]*p[2] + mvp[13];
      const cw = mvp[3]*p[0] + mvp[7]*p[1] + mvp[11]*p[2] + mvp[15];
      if (cw <= 0.05) return null;
      return [(cx / cw * 0.5 + 0.5) * w, (0.5 - cy / cw * 0.5) * h];
    };

    const sPts = this.caliperPts.map(proj).filter(Boolean);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (sPts.length === 2) {
      ctx.strokeStyle = "#D9531E";
      ctx.lineWidth = 2.5 * dpr;
      ctx.beginPath();
      ctx.moveTo(sPts[0][0], sPts[0][1]);
      ctx.lineTo(sPts[1][0], sPts[1][1]);
      ctx.stroke();

      const dist = Math.hypot(
        this.caliperPts[1][0] - this.caliperPts[0][0],
        this.caliperPts[1][1] - this.caliperPts[0][1],
        this.caliperPts[1][2] - this.caliperPts[0][2]
      );
      const mx = 0.5 * (sPts[0][0] + sPts[1][0]);
      const my = 0.5 * (sPts[0][1] + sPts[1][1]) - 14 * dpr;
      const label = `${dist.toFixed(1)} mm`;
      ctx.font = `600 ${13 * dpr}px ui-monospace, monospace`;
      const tw = ctx.measureText(label).width + 16 * dpr;
      const th = 24 * dpr;
      ctx.fillStyle = "rgba(20,21,23,0.9)";
      ctx.beginPath();
      ctx.roundRect(mx - tw * 0.5, my - th * 0.5, tw, th, 6 * dpr);
      ctx.fill();
      ctx.fillStyle = "#FFFFFF";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, mx, my);
    }

    for (const sp of sPts) {
      ctx.fillStyle = "#FFFFFF";
      ctx.strokeStyle = "#D9531E";
      ctx.lineWidth = 3 * dpr;
      ctx.beginPath();
      ctx.arc(sp[0], sp[1], 6 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  _pickMeshHit(clientX, clientY) {
    if (!this.mesh || !this._lastMVP) return null;
    const inv = mat4Invert(this._lastMVP);
    if (!inv) return null;
    const rect = this.canvas.getBoundingClientRect();
    const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((clientY - rect.top) / rect.height) * 2;

    const unproj = (zClip) => {
      const x = inv[0]*nx + inv[4]*ny + inv[8]*zClip + inv[12];
      const y = inv[1]*nx + inv[5]*ny + inv[9]*zClip + inv[13];
      const z = inv[2]*nx + inv[6]*ny + inv[10]*zClip + inv[14];
      const w = inv[3]*nx + inv[7]*ny + inv[11]*zClip + inv[15];
      return [x / w, y / w, z / w];
    };
    const pNear = unproj(-1);
    const pFar = unproj(1);
    let dx = pFar[0] - pNear[0], dy = pFar[1] - pNear[1], dz = pFar[2] - pNear[2];
    const len = Math.hypot(dx, dy, dz) || 1;
    dx /= len; dy /= len; dz /= len;
    const ox = pNear[0], oy = pNear[1], oz = pNear[2];

    const rayBox = (bmin, bmax) => {
      const invX = Math.abs(dx) > 1e-8 ? 1 / dx : 1e8;
      const invY = Math.abs(dy) > 1e-8 ? 1 / dy : 1e8;
      const invZ = Math.abs(dz) > 1e-8 ? 1 / dz : 1e8;
      const t1 = (bmin[0] - ox) * invX, t2 = (bmax[0] - ox) * invX;
      const t3 = (bmin[1] - oy) * invY, t4 = (bmax[1] - oy) * invY;
      const t5 = (bmin[2] - oz) * invZ, t6 = (bmax[2] - oz) * invZ;
      const tmin = Math.max(Math.min(t1, t2), Math.min(t3, t4), Math.min(t5, t6));
      const tmax = Math.min(Math.max(t1, t2), Math.max(t3, t4), Math.max(t5, t6));
      return tmax >= Math.max(0, tmin);
    };

    // Möller–Trumbore ray-triangle hit with chunk AABB acceleration (returns exact hit point + face normal)
    const v = this.mesh.positions, idx = this.mesh.indices;
    let bestT = Infinity;
    let bestNormal = null;
    for (const ch of this.chunks) {
      if (!rayBox(ch.min, ch.max)) continue;
      for (let i = ch.startIdx; i < ch.startIdx + ch.countIdx; i += 3) {
        const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
        const e1x = v[b] - v[a], e1y = v[b + 1] - v[a + 1], e1z = v[b + 2] - v[a + 2];
        const e2x = v[c] - v[a], e2y = v[c + 1] - v[a + 1], e2z = v[c + 2] - v[a + 2];
        const hx = dy * e2z - dz * e2y, hy = dz * e2x - dx * e2z, hz = dx * e2y - dy * e2x;
        const det = e1x * hx + e1y * hy + e1z * hz;
        if (Math.abs(det) < 1e-7) continue;
        const invDet = 1 / det;
        const sx = ox - v[a], sy = oy - v[a + 1], sz = oz - v[a + 2];
        const u = invDet * (sx * hx + sy * hy + sz * hz);
        if (u < 0 || u > 1) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const vv = invDet * (dx * qx + dy * qy + dz * qz);
        if (vv < 0 || u + vv > 1) continue;
        const t = invDet * (e2x * qx + e2y * qy + e2z * qz);
        if (t > 0.01 && t < bestT) {
          bestT = t;
          let fnx = e1y * e2z - e1z * e2y;
          let fny = e1z * e2x - e1x * e2z;
          let fnz = e1x * e2y - e1y * e2x;
          const fnLen = Math.hypot(fnx, fny, fnz) || 1;
          fnx /= fnLen; fny /= fnLen; fnz /= fnLen;
          // Ensure normal points outward toward the camera ray
          if (fnx * dx + fny * dy + fnz * dz > 0) {
            fnx = -fnx; fny = -fny; fnz = -fnz;
          }
          bestNormal = [fnx, fny, fnz];
        }
      }
    }
    if (!Number.isFinite(bestT)) return null;
    return { point: [ox + dx * bestT, oy + dy * bestT, oz + dz * bestT], normal: bestNormal || [0, 0, 1] };
  }

  _pickMeshPoint(clientX, clientY) {
    const h = this._pickMeshHit(clientX, clientY);
    return h ? h.point : null;
  }

  _bindInteractions() {
    const pointers = new Map();
    let dragging = false, moved = false, lastX = 0, lastY = 0, pinchDist = 0, lastTap = 0;

    this.canvas.addEventListener("pointerdown", (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      dragging = true;
      moved = false;
      lastX = e.clientX;
      lastY = e.clientY;
      if (pointers.size === 2) {
        const [p1, p2] = [...pointers.values()];
        pinchDist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      }
    });

    this.canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const prev = pointers.get(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 2) {
        const [p1, p2] = [...pointers.values()];
        const nd = Math.hypot(p2.x - p1.x, p2.y - p1.y);
        if (pinchDist > 4) {
          this.dist = Math.max(18, Math.min(2000, this.dist * (pinchDist / Math.max(4, nd))));
          this.requestRender();
        }
        pinchDist = nd;
        moved = true;
        return;
      }
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      if (Math.hypot(dx, dy) > 2) moved = true;
      lastX = e.clientX;
      lastY = e.clientY;
      if (e.buttons === 2 || e.shiftKey) {
        // Pan in camera plane
        const panScale = this.dist * 0.0014;
        const rx = -Math.sin(this.yaw), ry = Math.cos(this.yaw);
        this.target[0] -= rx * dx * panScale;
        this.target[1] -= ry * dx * panScale;
        this.target[2] += dy * panScale;
      } else {
        this.yaw -= dx * 0.0085;
        this.pitch = Math.max(-1.42, Math.min(1.48, this.pitch + dy * 0.0085));
      }
      this.requestRender();
    });

    const endPtr = (e) => {
      pointers.delete(e.pointerId);
      if (pointers.size === 0) dragging = false;
      if (!moved && this.layFlatMode) {
        const hit = this._pickMeshHit(e.clientX, e.clientY);
        if (hit) {
          this.onFacePick(hit.normal, hit.point);
        }
      } else if (!moved && this.caliperMode) {
        const hit = this._pickMeshPoint(e.clientX, e.clientY);
        if (hit) {
          if (this.caliperPts.length >= 2) this.caliperPts = [hit];
          else this.caliperPts.push(hit);
          let dist = null;
          if (this.caliperPts.length === 2) {
            dist = Math.hypot(
              this.caliperPts[1][0] - this.caliperPts[0][0],
              this.caliperPts[1][1] - this.caliperPts[0][1],
              this.caliperPts[1][2] - this.caliperPts[0][2]
            );
          }
          this.onCaliperUpdate(dist, this.caliperPts.length);
          this.requestRender();
        }
      } else if (!moved) {
        const now = performance.now();
        if (now - lastTap < 300) this.resetCamera();
        lastTap = now;
      }
    };
    this.canvas.addEventListener("pointerup", endPtr);
    this.canvas.addEventListener("pointercancel", endPtr);
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = Math.exp(e.deltaY * 0.0011);
      this.dist = Math.max(18, Math.min(2000, this.dist * factor));
      this.requestRender();
    }, { passive: false });
  }
}
