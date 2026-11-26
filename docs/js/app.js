/**
 * Scan3D Main Application Controller
 * Connects Phone Camera Engine, Kasa Docker API + Offline Web Worker Fallback,
 * WebGL2/SW-2D 3D Viewport, Metric Caliper, and Scan Vault.
 */
import { createTranslator } from "./i18n.js";
import { renderQrSvg } from "./qr.js";
import { ScanViewport } from "./engine3d.js";
import { CameraCaptureEngine, normalizeImageFile } from "./camera.js";

const $ = (id) => document.getElementById(id);

const state = {
  view: "scan",
  mode: "instant",       // instant | orbit | turntable
  theme: localStorage.getItem("scan3d_theme") || "light",
  lang: localStorage.getItem("scan3d_lang") || "tr",
  backendOnline: false,
  serverInfo: null,
  frames: [],            // [{ blob, thumbUrl, width, height, angleDeg, sharpness, matInfo? }]
  bgMatFile: null,
  currentScanId: null,   // null if local/offline/imported mesh
  currentMeta: null,
  currentMesh: null,
  caliperMeasuredMm: null,
  scans: [],
};

const i18n = createTranslator(state.lang);

// Dedicated Web Worker RPC bridge
const worker = new Worker("./js/mesh_worker.js");
let _rpcSeq = 1;
const _rpcMap = new Map();
worker.onmessage = (ev) => {
  const { id, ok, result, error } = ev.data;
  const p = _rpcMap.get(id);
  if (!p) return;
  _rpcMap.delete(id);
  if (ok) p.resolve(result);
  else p.reject(new Error(error || "Worker error"));
};
function workerCall(type, payload, transfer = []) {
  const id = _rpcSeq++;
  return new Promise((resolve, reject) => {
    _rpcMap.set(id, { resolve, reject });
    worker.postMessage({ id, type, payload }, transfer);
  });
}

let toastTimer = 0;
function showToast(msg, ms = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, ms);
}

// Viewport & Camera instances
const viewport = new ScanViewport($("gl-canvas"), $("overlay-canvas"), {
  onCaliperUpdate(distMm, count) {
    state.caliperMeasuredMm = distMm;
    const statusEl = $("caliper-status");
    const applyBtn = $("btn-caliper-apply");
    if (count === 0) {
      statusEl.textContent = i18n.t("caliperHint");
      applyBtn.disabled = true;
    } else if (count === 1) {
      statusEl.textContent = state.lang === "tr" ? "2. noktaya dokunun..." : "Tap second point...";
      applyBtn.disabled = true;
    } else {
      statusEl.textContent = `${distMm.toFixed(2)} mm`;
      $("caliper-real-mm").value = distMm.toFixed(1);
      applyBtn.disabled = false;
    }
  },
});

const camera = new CameraCaptureEngine($("camera-video"), {
  onTelemetry(info) {
    $("val-sharpness").textContent = `${info.sharpness}%`;
    updateCoverageRing(info.sector, camera.capturedSectors);
  },
  async onAutoCapture() {
    if (state.frames.length >= 36) {
      camera.setAutoCapture(false);
      syncAutoCapBtn();
      return;
    }
    await handleCaptureFrame();
  },
});

// Build 24-sector SVG 360° angular guidance ring
function initCoverageRing() {
  const svg = $("coverage-ring");
  const segs = [];
  const cx = 110, cy = 110, r = 96;
  for (let i = 0; i < 24; i++) {
    const a1 = ((i * 15 - 90) + 2) * (Math.PI / 180);
    const a2 = (((i + 1) * 15 - 90) - 2) * (Math.PI / 180);
    const x1 = cx + r * Math.cos(a1), y1 = cy + r * Math.sin(a1);
    const x2 = cx + r * Math.cos(a2), y2 = cy + r * Math.sin(a2);
    segs.push(`<path id="ring-seg-${i}" d="M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r} ${r} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="5" stroke-linecap="round"/>`);
  }
  svg.innerHTML = segs.join("");
}

function updateCoverageRing(activeSector, capturedSet) {
  const show = state.mode !== "instant";
  $("coverage-ring").style.opacity = show ? "0.9" : "0.25";
  for (let i = 0; i < 24; i++) {
    const el = document.getElementById(`ring-seg-${i}`);
    if (!el) continue;
    if (capturedSet.has(i)) el.setAttribute("stroke", "#3DD58C");
    else if (i === activeSector) el.setAttribute("stroke", "#E8632C");
    else el.setAttribute("stroke", "rgba(255,255,255,0.24)");
  }
}

function applyTheme(theme) {
  state.theme = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem("scan3d_theme", state.theme);
  viewport.setTheme(state.theme === "dark");
}

function applyI18n() {
  document.documentElement.lang = i18n.lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (k) el.textContent = i18n.t(k);
  });
  $("scan-name").placeholder = i18n.t("scanNamePlaceholder");
  $("btn-lang").textContent = i18n.lang === "tr" ? "EN" : "TR";
  updateModeHint();
  updateBackendBadge();
}

function switchView(name) {
  state.view = name;
  document.querySelectorAll(".view-pane").forEach((el) => el.classList.toggle("active", el.id === `view-${name}`));
  document.querySelectorAll("[data-view]").forEach((btn) => {
    const on = btn.getAttribute("data-view") === name;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-pressed", String(on));
  });
  if (name === "studio") {
    requestAnimationFrame(() => viewport.resize());
  } else if (name === "vault" && state.backendOnline) {
    refreshVault();
  }
}

function updateModeHint() {
  const map = { instant: "modeInstantHint", orbit: "modeOrbitHint", turntable: "modeTurntableHint" };
  $("mode-hint").textContent = i18n.t(map[state.mode]);
  $("instant-only-fields").hidden = state.mode !== "instant";
  $("turntable-only-fields").hidden = state.mode !== "turntable";
  $("field-target-size").hidden = state.mode === "turntable";
  $("hud-mat-status").hidden = state.mode !== "turntable";
  updateCoverageRing(null, camera.capturedSectors);
}

function updateBackendBadge() {
  const pill = $("backend-pill");
  const txt = $("backend-pill-text");
  pill.classList.toggle("online", state.backendOnline);
  txt.textContent = state.backendOnline ? i18n.t("backendOnline") : i18n.t("backendOffline");
  $("vp-renderer-tag").textContent = viewport.backendType === "webgl2" ? "WebGL2" : "SW-2D";
}

function syncAutoCapBtn() {
  const btn = $("btn-auto-cap");
  btn.setAttribute("aria-pressed", String(camera.autoCapture));
  btn.querySelector("span").textContent = camera.autoCapture ? i18n.t("autoCaptureOn") : i18n.t("autoCaptureOff");
}

function renderFilmstrip() {
  const list = $("filmstrip-list");
  $("strip-count").textContent = String(state.frames.length);
  $("val-frames").textContent = String(state.frames.length);
  $("btn-clear-frames").disabled = state.frames.length === 0;
  $("btn-build-3d").disabled = state.frames.length === 0;

  list.innerHTML = "";
  state.frames.forEach((fr, idx) => {
    const item = document.createElement("div");
    item.className = "thumb-item";
    item.setAttribute("role", "listitem");
    const img = document.createElement("img");
    img.src = fr.thumbUrl;
    img.alt = `Kare ${idx + 1}`;
    item.appendChild(img);

    const tag = document.createElement("span");
    tag.className = "thumb-tag";
    if (fr.matInfo && fr.matInfo.detected) tag.textContent = `${Math.round(fr.matInfo.azimuth_deg)}° ✓`;
    else if (fr.angleDeg !== null && fr.angleDeg !== undefined) tag.textContent = `${Math.round(fr.angleDeg)}°`;
    else tag.textContent = `#${idx + 1}`;
    item.appendChild(tag);

    const del = document.createElement("button");
    del.type = "button";
    del.className = "thumb-del";
    del.setAttribute("aria-label", `Kare ${idx + 1} sil`);
    del.textContent = "×";
    del.onclick = () => {
      URL.revokeObjectURL(fr.thumbUrl);
      state.frames.splice(idx, 1);
      renderFilmstrip();
    };
    item.appendChild(del);
    list.appendChild(item);
  });
}

async function handleStartCamera() {
  try {
    const caps = await camera.start();
    $("vf-idle").hidden = true;
    $("vf-controls").hidden = false;
    $("btn-torch").hidden = !caps.torch;
    $("btn-auto-cap").hidden = state.mode === "instant";
  } catch (_) {
    showToast(i18n.t("cameraDenied"), 5200);
    $("vf-idle-msg").textContent = i18n.t("cameraDenied");
  }
}

function handleStopCamera() {
  camera.stop();
  syncAutoCapBtn();
  $("vf-idle").hidden = false;
  $("vf-controls").hidden = true;
}

async function handleCaptureFrame() {
  try {
    const flash = $("shutter-flash");
    flash.classList.add("pop");
    setTimeout(() => flash.classList.remove("pop"), 120);

    const fr = await camera.captureFrame(1280);
    if (state.mode === "instant") {
      // Instant mode keeps latest shot clean (or user can snap again to replace)
      state.frames.forEach((old) => URL.revokeObjectURL(old.thumbUrl));
      state.frames = [fr];
    } else {
      state.frames.push(fr);
    }
    renderFilmstrip();

    // In Turntable mode with live Kasa backend, check ArUco pose immediately
    if (state.mode === "turntable" && state.backendOnline) {
      const fd = new FormData();
      fd.append("file", fr.blob, "pose.jpg");
      fetch("./api/pose/check", { method: "POST", body: fd })
        .then((r) => r.json())
        .then((res) => {
          fr.matInfo = res;
          if (res.detected) {
            const sec = Math.floor(((res.azimuth_deg % 360) + 360) % 360 / 15);
            camera.capturedSectors.add(sec);
            updateCoverageRing(sec, camera.capturedSectors);
            $("val-mat-status").textContent = `${i18n.t("matReady")} (${res.markers}/12 • ${Math.round(res.azimuth_deg)}°)`;
          } else {
            $("val-mat-status").textContent = i18n.t("matSearching");
          }
          renderFilmstrip();
        })
        .catch(() => {});
    }
  } catch (err) {
    showToast(err.message);
  }
}

async function handleImportImages(fileList) {
  const files = [...fileList].slice(0, 48);
  if (!files.length) return;
  for (const f of files) {
    try {
      const norm = await normalizeImageFile(f, 1280);
      if (state.mode === "instant" && files.length === 1) {
        state.frames.forEach((old) => URL.revokeObjectURL(old.thumbUrl));
        state.frames = [norm];
      } else {
        state.frames.push(norm);
      }
    } catch (_) {}
  }
  renderFilmstrip();
  showToast(`${files.length} fotoğraf eklendi`);
}

function showProgress(show, pct = 4, stage = "") {
  const modal = $("modal-progress");
  modal.hidden = !show;
  $("prog-bar").style.width = `${Math.max(3, Math.min(100, pct))}%`;
  $("prog-bar-wrap").setAttribute("aria-valuenow", String(Math.round(pct)));
  $("prog-stage").textContent = stage;
}

async function handleBuild3D() {
  if (!state.frames.length) return;
  if (state.mode === "orbit" && state.frames.length < 3) {
    showToast(i18n.t("needMoreOrbit"), 3500);
    return;
  }
  if (state.mode === "turntable" && state.frames.length < 4) {
    showToast(i18n.t("needMoreMat"), 3500);
    return;
  }

  handleStopCamera();

  if (state.backendOnline) {
    await runServerReconstruction();
  } else {
    await runOfflineBrowserReconstruction();
  }
}

async function runServerReconstruction() {
  showProgress(true, 6, "Fotoğraflar Kasa motoruna aktarılıyor...");
  try {
    const fd = new FormData();
    state.frames.forEach((fr, i) => fd.append("files", fr.blob, `frame_${String(i).padStart(3, "0")}.jpg`));
    if (state.bgMatFile && state.mode === "turntable") {
      fd.append("bg_file", state.bgMatFile, "bg_mat.jpg");
    }
    fd.append("mode", state.mode);
    fd.append("name", $("scan-name").value.trim());
    fd.append("quality", $("opt-quality").value);
    fd.append("target_size_mm", $("opt-size").value);
    fd.append("depth_scale_mm", $("opt-depth").value);
    fd.append("base_thickness_mm", $("opt-base").value);
    fd.append("solid_mode", $("opt-solid").value);
    fd.append("mask_mode", $("opt-mask").value);
    fd.append("smooth_iters", $("opt-smooth").value);
    fd.append("angles_json", JSON.stringify(state.frames.map((f) => f.angleDeg ?? null)));

    const res = await fetch("./api/scans", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      throw new Error(err.detail || "Sunucu hatası");
    }
    const { job_id } = await res.json();

    // Poll job progress cleanly
    while (true) {
      await new Promise((r) => setTimeout(r, 450));
      const jr = await fetch(`./api/jobs/${job_id}`);
      const job = await jr.json();
      showProgress(true, job.progress || 10, job.stage || "İşleniyor...");
      if (job.status === "done") {
        await loadServerScan(job.scan_id, job.meta);
        showProgress(false);
        switchView("studio");
        showToast(i18n.t("savedToVault"));
        refreshVault();
        return;
      }
      if (job.status === "error") {
        throw new Error(job.error || "Rekonstrüksiyon başarısız");
      }
    }
  } catch (err) {
    showProgress(false);
    showToast(`Hata: ${err.message}`, 5000);
  }
}

async function runOfflineBrowserReconstruction() {
  showProgress(true, 22, "Çevrimdışı tarayıcı motoru çalışıyor...");
  try {
    const fr = state.frames[0];
    const url = URL.createObjectURL(fr.blob);
    const img = await new Promise((res, rej) => {
      const el = new Image();
      el.onload = () => res(el);
      el.onerror = rej;
      el.src = url;
    });
    URL.revokeObjectURL(url);

    const gridMax = $("opt-quality").value === "high" ? 160 : ($("opt-quality").value === "fast" ? 96 : 128);
    const s = gridMax / Math.max(img.naturalWidth, img.naturalHeight);
    const w = Math.max(24, Math.round(img.naturalWidth * s));
    const h = Math.max(24, Math.round(img.naturalHeight * s));
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data;

    showProgress(true, 62, "Su geçirmez 3D ağ örülüyor...");
    const mesh = await workerCall("offline_scan", {
      rgba: rgba.buffer,
      w,
      h,
      opts: {
        targetSizeMm: parseFloat($("opt-size").value),
        depthScaleMm: parseFloat($("opt-depth").value),
        baseThicknessMm: parseFloat($("opt-base").value),
        solidMode: $("opt-solid").value,
        maskMode: $("opt-mask").value,
      },
    }, [rgba.buffer]);

    const name = $("scan-name").value.trim() || "Yerel 3D Tarama";
    loadLocalMesh(mesh, name);
    showProgress(false);
    switchView("studio");
  } catch (err) {
    showProgress(false);
    showToast(`Hata: ${err.message}`, 4500);
  }
}

async function loadServerScan(scanId, preMeta = null) {
  const meta = preMeta || await (await fetch(`./api/scans/${scanId}`)).json();
  const rev = meta.revision || 1;
  const binRes = await fetch(`./api/scans/${scanId}/preview.sc3d?r=${rev}`);
  if (!binRes.ok) throw new Error("Mesh indirilemedi");
  const buf = await binRes.arrayBuffer();
  const mesh = await workerCall("parse_sc3d", { buffer: buf }, [buf]);

  state.currentScanId = scanId;
  state.currentMeta = meta;
  state.currentMesh = mesh;
  viewport.setMesh(mesh, meta.camera_poses || []);
  updateStudioMetaUI(meta.name, meta.stats);
}

function loadLocalMesh(mesh, name) {
  state.currentScanId = null;
  state.currentMesh = mesh;
  state.currentMeta = { name, stats: mesh.stats, camera_poses: [] };
  viewport.setMesh(mesh, []);
  updateStudioMetaUI(name, mesh.stats);
}

function updateStudioMetaUI(name, stats) {
  $("vp-model-name").textContent = name || "Scan3D";
  const wt = $("vp-watertight");
  wt.hidden = false;
  wt.className = `badge ${stats.watertight ? "ok" : "warn"}`;
  wt.textContent = stats.watertight ? i18n.t("watertightOk") : i18n.t("watertightWarn");

  const [w, d, h] = stats.bbox_mm || [0, 0, 0];
  $("m-dims").textContent = `${w.toFixed(1)} × ${d.toFixed(1)} × ${h.toFixed(1)} mm`;
  $("m-faces").textContent = (stats.faces || 0).toLocaleString();
  $("m-vol").textContent = `${(stats.volume_cm3 || 0).toFixed(1)} cm³`;
  $("m-pla").textContent = `~${(stats.est_pla_grams || 0).toFixed(1)} g`;
}

async function handleExport(fmt) {
  if (!state.currentMesh && !state.currentScanId) {
    showToast("Önce bir 3D tarama oluşturun veya örnek modeli açın.");
    return;
  }
  const safeName = ((state.currentMeta && state.currentMeta.name) || "scan3d_model").replace(/[^a-zA-Z0-9._-]+/g, "_");

  if (state.currentScanId && state.backendOnline) {
    const a = document.createElement("a");
    a.href = `./api/scans/${state.currentScanId}/export/${fmt}`;
    a.download = `${safeName}.${fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    showToast(`.${fmt.toUpperCase()} indiriliyor...`);
    return;
  }

  // Client-side Worker export (works 100% offline / GitHub Pages!)
  try {
    const res = await workerCall("export", {
      mesh: state.currentMesh,
      fmt,
      name: safeName,
    });
    const blob = new Blob([res.bytes], { type: res.mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${safeName}.${fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    showToast(`.${fmt.toUpperCase()} hazırlandı (${(res.bytes.byteLength / 1024).toFixed(0)} KB)`);
  } catch (err) {
    showToast(`Dışa aktarma hatası: ${err.message}`);
  }
}

async function handleServerEdit(payload) {
  if (!state.currentScanId || !state.backendOnline) {
    // Local rescale fallback for offline meshes
    if (payload.action === "rescale" && payload.scale_factor && state.currentMesh) {
      const s = payload.scale_factor;
      const pos = state.currentMesh.positions;
      for (let i = 0; i < pos.length; i++) pos[i] *= s;
      const b = state.currentMeta.stats.bbox_mm;
      state.currentMeta.stats.bbox_mm = b.map((v) => +(v * s).toFixed(2));
      state.currentMeta.stats.volume_cm3 = +(state.currentMeta.stats.volume_cm3 * s * s * s).toFixed(2);
      viewport.setMesh(state.currentMesh, []);
      updateStudioMetaUI(state.currentMeta.name, state.currentMeta.stats);
      showToast("Model yeniden ölçeklendi");
      return;
    }
    showToast("Bu düzenleme Kasa sunucusu bağlantısı gerektirir.");
    return;
  }

  try {
    showProgress(true, 45, "Geometri güncelleniyor...");
    const res = await fetch(`./api/scans/${state.currentScanId}/edit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const meta = await res.json();
    await loadServerScan(state.currentScanId, meta);
    showProgress(false);
    showToast("Model güncellendi");
  } catch (err) {
    showProgress(false);
    showToast(`Hata: ${err.message}`);
  }
}

async function refreshVault() {
  if (!state.backendOnline) {
    $("vault-grid").innerHTML = "";
    $("vault-empty").hidden = false;
    return;
  }
  try {
    const res = await fetch("./api/scans");
    const data = await res.json();
    state.scans = data.scans || [];
    const badge = $("vault-badge");
    badge.textContent = String(state.scans.length);
    badge.hidden = state.scans.length === 0;

    const grid = $("vault-grid");
    grid.innerHTML = "";
    $("vault-empty").hidden = state.scans.length > 0;

    for (const sc of state.scans) {
      const card = document.createElement("article");
      card.className = "vault-card";
      const [w, d, h] = (sc.stats && sc.stats.bbox_mm) || [0, 0, 0];
      card.innerHTML = `
        <div class="vault-thumb">
          ${sc.has_thumb ? `<img src="./api/scans/${sc.id}/thumb.jpg" alt="${escapeHtml(sc.name)}" loading="lazy" />` : `<span class="mono">3D</span>`}
        </div>
        <div class="vault-body">
          <h3>${escapeHtml(sc.name)}</h3>
          <div class="vault-meta">${w.toFixed(0)}×${d.toFixed(0)}×${h.toFixed(0)} mm • ${(sc.stats?.faces || 0).toLocaleString()} Δ</div>
          <div class="vault-actions">
            <button type="button" class="btn primary sm" data-open="${sc.id}">${i18n.t("openScan")}</button>
            <a class="btn secondary sm" href="./api/scans/${sc.id}/export/stl" download>STL</a>
            <a class="btn secondary sm" href="./api/scans/${sc.id}/export/3mf" download>3MF</a>
            <button type="button" class="btn ghost sm" data-del="${sc.id}">${i18n.t("deleteScan")}</button>
          </div>
        </div>
      `;
      card.querySelector(`[data-open="${sc.id}"]`).onclick = async () => {
        await loadServerScan(sc.id, sc);
        switchView("studio");
      };
      card.querySelector(`[data-del="${sc.id}"]`).onclick = async () => {
        if (!confirm(i18n.t("confirmDelete"))) return;
        await fetch(`./api/scans/${sc.id}`, { method: "DELETE" });
        refreshVault();
      };
      grid.appendChild(card);
    }
  } catch (_) {}
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function openPairModal() {
  const modal = $("modal-pair");
  modal.hidden = false;
  await checkBackendHealth();
  const info = state.serverInfo;
  const targetUrl =
    (info && info.tunnel_url) ||
    (window.location.protocol === "https:" ? window.location.href : null) ||
    (info && info.pages_url) ||
    window.location.href;

  $("pair-url-input").value = targetUrl;
  $("qr-container").innerHTML = renderQrSvg(targetUrl, 224);

  const alts = [];
  if (info && info.tunnel_url) alts.push(`HTTPS Tünel: ${info.tunnel_url}`);
  else if (state.backendOnline) alts.push(i18n.t("tunnelPending"));
  if (info && info.lan_url) alts.push(`Yerel Ağ (LAN): ${info.lan_url}`);
  if (info && info.tailscale_url) alts.push(`Tailscale: ${info.tailscale_url}`);
  if (info && info.pages_url) alts.push(`7/24 PWA: ${info.pages_url}`);
  $("pair-alt-links").innerHTML = alts.map((t) => `<span>${escapeHtml(t)}</span>`).join("");
}

async function checkBackendHealth() {
  try {
    const res = await fetch("./api/health", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      if (data && data.ok) {
        state.backendOnline = true;
        state.serverInfo = data;
        updateBackendBadge();
        return true;
      }
    }
  } catch (_) {}
  state.backendOnline = false;
  updateBackendBadge();
  return false;
}

async function loadDemoModel() {
  const mesh = await workerCall("demo_mesh", {});
  loadLocalMesh(mesh, state.lang === "tr" ? "Örnek Seramik Vazo (68 mm)" : "Sample Ceramic Vessel (68 mm)");
  switchView("studio");
}

function bindEvents() {
  // Navigation tabs (desktop + mobile)
  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
  });

  // Mode cards
  document.querySelectorAll(".mode-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.mode = card.getAttribute("data-mode");
      document.querySelectorAll(".mode-card").forEach((c) => {
        const on = c === card;
        c.classList.toggle("active", on);
        c.setAttribute("aria-checked", String(on));
      });
      $("btn-auto-cap").hidden = state.mode === "instant";
      updateModeHint();
    });
  });

  // Theme & language
  $("btn-theme").addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
  $("btn-lang").addEventListener("click", () => {
    state.lang = state.lang === "tr" ? "en" : "tr";
    localStorage.setItem("scan3d_lang", state.lang);
    i18n.setLang(state.lang);
    applyI18n();
  });

  // Camera controls
  $("btn-start-cam").addEventListener("click", handleStartCamera);
  $("btn-stop-cam").addEventListener("click", handleStopCamera);
  $("btn-shutter").addEventListener("click", handleCaptureFrame);
  $("btn-flip").addEventListener("click", () => camera.flip());
  $("btn-torch").addEventListener("click", async () => {
    const on = await camera.toggleTorch();
    $("btn-torch").setAttribute("aria-pressed", String(on));
  });
  $("btn-auto-cap").addEventListener("click", () => {
    camera.setAutoCapture(!camera.autoCapture);
    syncAutoCapBtn();
  });

  // File inputs
  $("input-gallery").addEventListener("change", (e) => {
    handleImportImages(e.target.files);
    e.target.value = "";
  });
  $("input-native-cam").addEventListener("change", (e) => {
    handleImportImages(e.target.files);
    e.target.value = "";
  });
  $("input-bg-mat").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) {
      state.bgMatFile = f;
      $("lbl-bg-mat").textContent = `✓ Boş Mat Yüklendi (${f.name.slice(0, 18)})`;
    }
  });
  $("input-mesh-file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const buf = await f.arrayBuffer();
    try {
      const mesh = await workerCall("parse_file", { name: f.name, buffer: buf }, [buf]);
      loadLocalMesh(mesh, f.name.replace(/\.(stl|obj)$/i, ""));
      switchView("studio");
    } catch (err) {
      showToast(`Dosya okunamadı: ${err.message}`);
    }
    e.target.value = "";
  });

  $("btn-clear-frames").addEventListener("click", () => {
    state.frames.forEach((f) => URL.revokeObjectURL(f.thumbUrl));
    state.frames = [];
    camera.resetSectors();
    updateCoverageRing(null, camera.capturedSectors);
    renderFilmstrip();
  });

  // Parameter sliders output mirrors
  $("opt-size").addEventListener("input", (e) => { $("out-size").textContent = `${e.target.value} mm`; });
  $("opt-depth").addEventListener("input", (e) => { $("out-depth").textContent = `${e.target.value} mm`; });
  $("opt-base").addEventListener("input", (e) => { $("out-base").textContent = `${e.target.value} mm`; });
  $("opt-smooth").addEventListener("input", (e) => { $("out-smooth").textContent = e.target.value; });

  // Build 3D & Demo
  $("btn-build-3d").addEventListener("click", handleBuild3D);
  $("btn-load-demo").addEventListener("click", loadDemoModel);
  $("btn-vault-start").addEventListener("click", () => switchView("scan"));
  $("btn-refresh-vault").addEventListener("click", refreshVault);
  $("btn-preview-mat").addEventListener("click", () => window.open("./Scan3D_Metrik_Mat_A4_1to1.svg", "_blank", "noopener"));

  // Viewport material & inspection tools
  document.querySelectorAll("[data-mat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-mat]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      viewport.setMode(btn.getAttribute("data-mat"));
    });
  });
  $("btn-wire").addEventListener("click", (e) => {
    const next = e.currentTarget.getAttribute("aria-pressed") !== "true";
    e.currentTarget.setAttribute("aria-pressed", String(next));
    viewport.setWireframe(next);
  });
  $("btn-cams").addEventListener("click", (e) => {
    const next = e.currentTarget.getAttribute("aria-pressed") !== "true";
    e.currentTarget.setAttribute("aria-pressed", String(next));
    e.currentTarget.classList.toggle("active", next);
    viewport.setShowCameras(next);
  });
  $("btn-caliper").addEventListener("click", (e) => {
    const next = e.currentTarget.getAttribute("aria-pressed") !== "true";
    e.currentTarget.setAttribute("aria-pressed", String(next));
    $("caliper-box").hidden = !next;
    viewport.setCaliperMode(next);
  });
  $("btn-reset-cam").addEventListener("click", () => viewport.resetCamera());
  $("slider-slice").addEventListener("input", (e) => {
    const pct = parseInt(e.target.value, 10);
    $("out-slice").textContent = `${pct}%`;
    viewport.setSliceRatio(pct / 100);
  });

  // Metric Caliper Rescale & Base Trim & Smooth
  $("btn-caliper-apply").addEventListener("click", () => {
    const target = parseFloat($("caliper-real-mm").value);
    if (!target || !state.caliperMeasuredMm || state.caliperMeasuredMm <= 0.01) return;
    handleServerEdit({ action: "rescale", scale_factor: target / state.caliperMeasuredMm });
    viewport.clearCaliper();
  });
  $("btn-trim-base").addEventListener("click", () => {
    const cut = parseFloat($("input-trim-mm").value);
    if (cut > 0) handleServerEdit({ action: "trim_base", cut_height_mm: cut });
  });
  $("btn-smooth-mesh").addEventListener("click", () => handleServerEdit({ action: "smooth", iterations: 4 }));

  // Exports
  document.querySelectorAll("[data-export]").forEach((btn) => {
    btn.addEventListener("click", () => handleExport(btn.getAttribute("data-export")));
  });

  // Phone QR Modal
  $("btn-pair-phone").addEventListener("click", openPairModal);
  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", () => { $(btn.getAttribute("data-close")).hidden = true; });
  });
  $("btn-copy-url").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("pair-url-input").value);
      showToast(i18n.t("copied"));
    } catch (_) {
      $("pair-url-input").select();
      document.execCommand("copy");
      showToast(i18n.t("copied"));
    }
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") $("modal-pair").hidden = true;
  });
  window.addEventListener("resize", () => viewport.resize());
}

// Boot
async function init() {
  initCoverageRing();
  applyTheme(state.theme);
  applyI18n();
  bindEvents();

  if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }

  const online = await checkBackendHealth();
  if (online) {
    await refreshVault();
    if (state.scans.length > 0) {
      await loadServerScan(state.scans[0].id, state.scans[0]).catch(() => loadDemoModel());
    } else {
      await loadDemoModel();
      switchView("scan");
    }
  } else {
    // Load procedural calibration vessel into Studio so viewport is ready immediately
    const mesh = await workerCall("demo_mesh", {});
    loadLocalMesh(mesh, state.lang === "tr" ? "Örnek Seramik Vazo (68 mm)" : "Sample Ceramic Vessel (68 mm)");
    switchView("scan");
  }
}

init();
