/**
 * Scan3D v2.0 Application Controller
 * Real SOTA AI 3D (Hunyuan3D / TRELLIS.2 / Hi3DGen GPU + Unlimited Local TripoSR CPU),
 * Real C++ COLMAP 4.3 + OpenMVS 2.4 Photogrammetry (Photos or 360° Phone Video),
 * AI-Segmented Metric ArUco Turntable, and 2.5D Depth Relief.
 */
import { createTranslator } from "./i18n.js?v=2.7.0";
import { renderQrSvg } from "./qr.js?v=2.7.0";
import { ScanViewport } from "./engine3d.js?v=2.7.0";
import { CameraCaptureEngine, normalizeImageFile } from "./camera.js?v=2.7.0";

const $ = (id) => document.getElementById(id);

const CLIENT_VERSION = "2.7.0";
const BEACON_GIST_ID = "95654b9479d12eba4218c62504ab0cdf";
const BEACON_API_URL = `https://api.github.com/gists/${BEACON_GIST_ID}`;
const BEACON_RAW_URL = `https://gist.githubusercontent.com/meucak/${BEACON_GIST_ID}/raw/scan3d-beacon.json`;
const IS_GITHUB_PAGES = window.location.hostname.endsWith("github.io");
const IS_EPHEMERAL_TUNNEL = /(?:trycloudflare\.com|lhr\.life)$/i.test(window.location.hostname);

function normalizeServerUrl(raw) {
  let s = String(raw || "").trim().replace(/\/+$/, "");
  if (!s) return "";
  if (!/^https?:\/\//i.test(s)) {
    const isLocal = /^(localhost|127\.|192\.168\.|10\.|100\.)/i.test(s);
    s = `${isLocal ? "http://" : "https://"}${s}`;
  }
  try {
    const u = new URL(s);
    if (u.protocol !== "http:" && u.protocol !== "https:") return "";
    return u.origin;
  } catch (_) {
    return "";
  }
}

// Optional remote Kasa backend URL & one-time pairing key from QR/link (auto-sanitized from URL bar!)
let _pendingAuthKey = "";
function resolveInitialApiBase() {
  const params = new URLSearchParams(window.location.search);
  let dirty = false;
  const keyParam = (params.get("key") || "").trim();
  if (keyParam) {
    _pendingAuthKey = keyParam;
    params.delete("key");
    dirty = true;
  }
  const qp = params.get("server");
  let fromQp = "";
  if (qp) {
    const clean = normalizeServerUrl(qp);
    if (clean) {
      localStorage.setItem("scan3d_api_base", clean);
      fromQp = clean;
    }
    params.delete("server");
    dirty = true;
  }
  if (params.has("v")) {
    params.delete("v");
    dirty = true;
  }
  if (dirty) {
    try {
      const qs = params.toString();
      const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ""}${window.location.hash}`;
      window.history.replaceState({}, "", nextUrl);
    } catch (_) {}
  }
  if (fromQp) return fromQp;
  const saved = normalizeServerUrl(localStorage.getItem("scan3d_api_base") || "");
  if (IS_GITHUB_PAGES) return saved;
  return "";
}

function guessDeviceName() {
  const ua = navigator.userAgent || "";
  if (/iPhone/i.test(ua)) return "iPhone";
  if (/iPad/i.test(ua)) return "iPad";
  if (/Android/i.test(ua)) return "Android Telefon";
  if (/Macintosh|Mac OS/i.test(ua)) return "Mac";
  if (/Windows/i.test(ua)) return "Windows PC";
  if (/Linux/i.test(ua)) return "Linux Masaüstü";
  return "Tarayıcı";
}

const state = {
  view: "scan",
  mode: "ai3d",          // ai3d | photogrammetry | turntable | relief
  aiProfile: localStorage.getItem("scan3d_ai_profile") || "color_local", // color_local | hq_geometry | custom
  theme: localStorage.getItem("scan3d_theme") || "light",
  lang: localStorage.getItem("scan3d_lang") || "tr",
  apiBase: resolveInitialApiBase(),
  deviceToken: (localStorage.getItem("scan3d_device_token") || "").trim(),
  authRequired: false,
  authenticated: false,
  deviceInfo: null,
  connecting: true,
  backendOnline: false,
  serverInfo: null,
  frames: [],            // [{ blob, thumbUrl, width, height, angleDeg, sharpness, matInfo? }]
  videoFile: null,       // Optional 360° walkaround video File for COLMAP+OpenMVS
  bgMatFile: null,
  currentScanId: null,
  currentMeta: null,
  currentMesh: null,
  caliperMeasuredMm: null,
  scans: [],
};

const apiUrl = (path) => `${state.apiBase}${path}`;
const _vaultThumbUrls = [];

function authHeaders(extra = {}) {
  const h = new Headers(extra);
  if (state.deviceToken && !h.has("Authorization")) {
    h.set("Authorization", `Bearer ${state.deviceToken}`);
  }
  return h;
}

async function authFetch(url, opts = {}, timeoutMs = 0) {
  const merged = {
    ...opts,
    headers: authHeaders(opts.headers || {}),
  };
  const res = timeoutMs > 0
    ? await fetchWithTimeout(url, merged, timeoutMs)
    : await fetch(url, merged);
  if (res.status === 401 && !String(url).includes("/api/auth/")) {
    state.authenticated = false;
    state.deviceInfo = null;
    if (state.deviceToken) {
      state.deviceToken = "";
      localStorage.removeItem("scan3d_device_token");
    }
    updateBackendBadge();
    updateAuthBanner();
    openAuthModal();
  }
  return res;
}
const i18n = createTranslator(state.lang);

const worker = new Worker("./js/mesh_worker.js?v=2.7.0");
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
function showToast(msg, ms = 3600) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, ms);
}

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
  onFacePick(normal) {
    const btn = $("btn-lay-flat");
    if (btn) btn.setAttribute("aria-pressed", "false");
    viewport.setLayFlatMode(false);
    handleServerEdit({ action: "lay_flat", normal });
  },
});

const camera = new CameraCaptureEngine($("camera-video"), {
  onTelemetry(info) {
    $("val-sharpness").textContent = `${info.sharpness}%`;
    const tiltChip = $("hud-tilt");
    const tiltVal = $("val-tilt");
    if (tiltChip && tiltVal && info.tiltDeg !== null && info.tiltDeg !== undefined) {
      tiltChip.hidden = false;
      tiltVal.textContent = `${info.tiltDeg}° ${info.tiltDeg <= 14 ? "✓" : "⚠"}`;
    }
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
  const show = state.mode === "photogrammetry" || state.mode === "turntable";
  $("coverage-ring").style.opacity = show ? "0.9" : "0.22";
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
  updateModeUI();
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

function applyAiProfile(profile, { syncSelect = true } = {}) {
  const valid = ["color_local", "hq_geometry", "custom"].includes(profile) ? profile : "color_local";
  state.aiProfile = valid;
  if (valid !== "custom") {
    localStorage.setItem("scan3d_ai_profile", valid);
  }
  document.querySelectorAll(".profile-card").forEach((card) => {
    const on = card.getAttribute("data-profile") === valid;
    card.classList.toggle("active", on);
    card.setAttribute("aria-checked", String(on));
  });
  const sel = $("opt-ai-provider");
  if (sel && syncSelect) {
    if (valid === "color_local") sel.value = "local_triposr";
    else if (valid === "hq_geometry") sel.value = "hq_geometry";
  }
  const noteEl = $("profile-status-text");
  if (noteEl) {
    if (valid === "color_local") noteEl.textContent = i18n.t("profileColorNote");
    else if (valid === "hq_geometry") noteEl.textContent = i18n.t("profileHqNote");
    else noteEl.textContent = i18n.t("profileCustomNote");
  }
  const cloudEl = $("cloud-pool-status");
  if (cloudEl) {
    cloudEl.hidden = valid === "color_local";
  }
}

function updateModeUI() {
  const hints = {
    ai3d: "modeAi3dHint",
    photogrammetry: "modePhotogrammetryHint",
    turntable: "modeTurntableHint",
    relief: "modeReliefHint",
  };
  $("mode-hint").textContent = i18n.t(hints[state.mode]);
  $("ai3d-only-fields").hidden = state.mode !== "ai3d";
  const aiProvField = $("field-ai-provider");
  if (aiProvField) aiProvField.hidden = state.mode !== "ai3d";
  $("mvs-only-fields").hidden = state.mode !== "photogrammetry";
  $("turntable-only-fields").hidden = state.mode !== "turntable";
  $("relief-only-fields").hidden = state.mode !== "relief";
  $("field-target-size").hidden = state.mode === "turntable";
  const scaleRefField = $("field-scale-ref");
  if (scaleRefField) scaleRefField.hidden = state.mode === "turntable";
  $("hud-mat-status").hidden = state.mode !== "turntable";
  $("btn-video-pick").hidden = state.mode !== "photogrammetry";
  $("strip-video-btn").hidden = state.mode !== "photogrammetry";
  $("btn-auto-cap").hidden = state.mode === "relief";
  applyAiProfile(state.aiProfile, { syncSelect: state.aiProfile !== "custom" });
  updateCoverageRing(null, camera.capturedSectors);
  renderFilmstrip();
}

function updateBackendBadge() {
  const pill = $("backend-pill");
  const txt = $("backend-pill-text");
  const onlineAuthed = state.backendOnline && (!state.authRequired || state.authenticated);
  const locked = state.backendOnline && state.authRequired && !state.authenticated;
  pill.classList.toggle("online", onlineAuthed);
  pill.classList.toggle("locked", locked);
  pill.classList.toggle("connecting", !state.backendOnline && state.connecting);
  if (onlineAuthed && state.serverInfo) {
    const caps = [];
    if (state.serverInfo.triposr_ready) caps.push("TripoSR");
    if (state.serverInfo.colmap_openmvs_ready) caps.push("COLMAP");
    txt.textContent = caps.length ? `Kasa (${caps.join("+")})` : i18n.t("backendOnline");
  } else if (locked) {
    txt.textContent = i18n.t("backendLocked");
  } else if (state.connecting) {
    txt.textContent = i18n.t("backendConnecting");
  } else {
    txt.textContent = i18n.t("backendOffline");
  }
  $("vp-renderer-tag").textContent = viewport.backendType === "webgl2" ? "WebGL2" : "SW-2D";
}

function syncAutoCapBtn() {
  const btn = $("btn-auto-cap");
  btn.setAttribute("aria-pressed", String(camera.autoCapture));
  btn.querySelector("span").textContent = camera.autoCapture ? i18n.t("autoCaptureOn") : i18n.t("autoCaptureOff");
}

const AI_ANGLE_TAGS = ["Ön", "Arka", "Sol", "Sağ"];

function renderFilmstrip() {
  const list = $("filmstrip-list");
  const hasInput = state.frames.length > 0 || (state.mode === "photogrammetry" && !!state.videoFile);
  $("strip-count").textContent = state.videoFile ? `${state.frames.length} + 1 video` : String(state.frames.length);
  $("val-frames").textContent = String(state.frames.length);
  $("btn-clear-frames").disabled = !hasInput;
  $("btn-build-3d").disabled = !hasInput;

  const vBadge = $("video-badge");
  if (state.videoFile) {
    vBadge.hidden = false;
    vBadge.textContent = `🎥 360° Video hazır: ${state.videoFile.name} (${(state.videoFile.size / 1048576).toFixed(1)} MB)`;
  } else {
    vBadge.hidden = true;
  }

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
    if (state.mode === "ai3d" && idx < 4) tag.textContent = AI_ANGLE_TAGS[idx];
    else if (fr.matInfo && fr.matInfo.detected) tag.textContent = `${Math.round(fr.matInfo.azimuth_deg)}° ✓`;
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
    $("btn-auto-cap").hidden = state.mode === "relief";
  } catch (_) {
    if (!window.isSecureContext && state.serverInfo && state.serverInfo.tunnel_url) {
      const httpsUrl = state.serverInfo.pair_url || state.serverInfo.tunnel_url;
      $("vf-idle-msg").innerHTML = `${escapeHtml(i18n.t("cameraDenied"))} <a href="${escapeHtml(httpsUrl)}" style="color:#E8632C;text-decoration:underline;font-weight:700">HTTPS ile Aç →</a>`;
    } else {
      $("vf-idle-msg").textContent = i18n.t("cameraDenied");
    }
    showToast(i18n.t("cameraDenied"), 5500);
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
    if (state.mode === "relief") {
      state.frames.forEach((old) => URL.revokeObjectURL(old.thumbUrl));
      state.frames = [fr];
    } else if (state.mode === "ai3d" && state.frames.length >= 4) {
      URL.revokeObjectURL(state.frames[0].thumbUrl);
      state.frames.shift();
      state.frames.push(fr);
    } else {
      state.frames.push(fr);
    }
    renderFilmstrip();

    if (state.mode === "turntable" && state.backendOnline && (!state.authRequired || state.authenticated)) {
      const fd = new FormData();
      fd.append("file", fr.blob, "pose.jpg");
      authFetch(apiUrl("/api/pose/check"), { method: "POST", body: fd })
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
      if (state.mode === "relief" && files.length === 1) {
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
  if (!state.frames.length && !state.videoFile) return;

  if (!state.backendOnline) {
    showToast(i18n.t("needBackend"), 5000);
    openPairModal();
    return;
  }
  if (state.authRequired && !state.authenticated) {
    showToast(i18n.t("needAuth"), 4500);
    openAuthModal();
    return;
  }

  if (state.mode === "photogrammetry" && !state.videoFile && state.frames.length < 5) {
    showToast(i18n.t("needMoreMvs"), 4000);
    return;
  }
  if (state.mode === "turntable" && state.frames.length < 4) {
    showToast(i18n.t("needMoreMat"), 4000);
    return;
  }

  handleStopCamera();
  await runServerReconstruction();
}

async function runServerReconstruction() {
  showProgress(true, 6, "Veriler Kasa 3D motoruna yükleniyor...");
  try {
    const fd = new FormData();
    if (state.videoFile && state.mode === "photogrammetry") {
      fd.append("video", state.videoFile, state.videoFile.name || "scan360.mp4");
    } else {
      state.frames.forEach((fr, i) => fd.append("files", fr.blob, `frame_${String(i).padStart(3, "0")}.jpg`));
    }
    if (state.bgMatFile && state.mode === "turntable") {
      fd.append("bg_file", state.bgMatFile, "bg_mat.jpg");
    }
    fd.append("mode", state.mode);
    fd.append("scan_profile", state.aiProfile || "color_local");
    fd.append("ai_provider", $("opt-ai-provider").value);
    fd.append("name", $("scan-name").value.trim());
    fd.append("quality", $("opt-quality").value);
    fd.append("target_size_mm", $("opt-size").value);
    fd.append("depth_scale_mm", $("opt-depth").value);
    fd.append("base_thickness_mm", $("opt-base").value);
    fd.append("solid_mode", $("opt-solid").value);
    fd.append("mask_mode", $("opt-mask").value);
    fd.append("mask_bg", $("opt-mask-bg").checked ? "1" : "0");
    fd.append("smooth_iters", $("opt-smooth").value);
    fd.append("scale_ref", $("opt-scale-ref") ? $("opt-scale-ref").value : "none");
    fd.append("auto_level", $("opt-auto-level") && $("opt-auto-level").checked ? "1" : "0");
    fd.append("clean_bg", $("opt-clean-bg") && $("opt-clean-bg").checked ? "1" : "0");
    fd.append("angles_json", JSON.stringify(state.frames.map((f) => f.angleDeg ?? null)));

    const res = await authFetch(apiUrl("/api/scans"), { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      throw new Error(err.detail || "Sunucu hatası");
    }
    const { job_id } = await res.json();

    let pollFails = 0;
    while (true) {
      await new Promise((r) => setTimeout(r, pollFails ? 1500 : 650));
      let job;
      try {
        const jr = await authFetch(apiUrl(`/api/jobs/${job_id}`), { cache: "no-store" }, 10000);
        if (!jr.ok) throw new Error(`HTTP ${jr.status}`);
        job = await jr.json();
        pollFails = 0;
      } catch (pollErr) {
        pollFails += 1;
        if (pollFails >= 12) throw pollErr;
        showProgress(true, 12, `Bağlantı yenileniyor (${pollFails}/12)...`);
        continue;
      }
      showProgress(true, job.progress || 10, job.stage || "İşleniyor...");
      if (job.status === "done") {
        await loadServerScan(job.scan_id, job.meta);
        showProgress(false);
        switchView("studio");
        const em = job.meta?.engine_meta || {};
        const eng = em.provider || em.model || em.engine || "Scan3D";
        if (em.quality_warning) {
          showToast(em.quality_warning, 7500);
        } else if (em.cloud_fallback_reason) {
          const used = em.frames_used || 1;
          const sub = em.frames_submitted || used;
          showToast(`Yerel TripoSR (${used}/${sub} foto) ile tamamlandı • ${job.meta?.elapsed_sec || 0} sn`, 6500);
        } else {
          showToast(`${i18n.t("savedToVault")} (${eng} • ${job.meta?.elapsed_sec || 0} sn)`, 4500);
        }
        refreshVault();
        return;
      }
      if (job.status === "error") {
        throw new Error(job.error || "Rekonstrüksiyon başarısız");
      }
    }
  } catch (err) {
    showProgress(false);
    showToast(`Hata: ${err.message}`, 6000);
    // If the error was a network drop (e.g. rotated tunnel), silently re-discover Kasa
    if (err instanceof TypeError || /fetch|network|abort/i.test(String(err.message || ""))) {
      state.backendOnline = false;
      updateBackendBadge();
      checkBackendHealth({ allowDiscover: true, forceDiscover: true }).then((ok) => {
        if (ok) showToast(i18n.t("reconnected"), 3000);
      });
    }
  }
}

async function loadServerScan(scanId, preMeta = null) {
  const meta = preMeta || await (await authFetch(apiUrl(`/api/scans/${scanId}`))).json();
  const rev = meta.revision || 1;
  const binRes = await authFetch(apiUrl(`/api/scans/${scanId}/preview.sc3d?r=${rev}`));
  if (!binRes.ok) throw new Error("Mesh indirilemedi");
  const buf = await binRes.arrayBuffer();
  const mesh = await workerCall("parse_sc3d", { buffer: buf }, [buf]);

  state.currentScanId = scanId;
  state.currentMeta = meta;
  state.currentMesh = mesh;
  viewport.setMesh(mesh, meta.camera_poses || []);
  updateStudioMetaUI(meta.name, meta.stats, meta.engine_meta);
}

function loadLocalMesh(mesh, name) {
  state.currentScanId = null;
  state.currentMesh = mesh;
  state.currentMeta = { name, stats: mesh.stats, camera_poses: [] };
  viewport.setMesh(mesh, []);
  updateStudioMetaUI(name, mesh.stats, null);
}

function updateStudioMetaUI(name, stats, engMeta) {
  $("vp-model-name").textContent = name || "Scan3D";
  const engTag = $("vp-engine-tag");
  let engLabel = engMeta && (engMeta.provider || engMeta.model || engMeta.engine);
  if (engMeta && engMeta.engine === "colmap_openmvs_pro" && engMeta.frames_total) {
    const reg = engMeta.frames_registered || engMeta.frames_total;
    engLabel = `COLMAP+MVS (${reg}/${engMeta.frames_total}${engMeta.masked ? " • Maskeli" : ""})`;
  } else if (engMeta && engMeta.engine === "local_triposr_cpu" && engMeta.cloud_fallback_reason) {
    const sub = engMeta.frames_submitted || 1;
    engLabel = sub > 1 ? `TripoSR Yedek (1/${sub} foto)` : "TripoSR (Yerel Yedek)";
  } else if (engMeta && engMeta.engine === "local_triposr_cpu") {
    engLabel = "🎨 Renkli • TripoSR (Kasa)";
  } else if (engMeta && engMeta.scan_profile === "hq_geometry" && engMeta.provider) {
    engLabel = `💎 Yüksek Detay • ${engMeta.provider.split("/").pop()}${engMeta.views > 1 ? ` (${engMeta.views} açı)` : ""}`;
  } else if (engMeta && engMeta.provider && engMeta.views > 1) {
    engLabel = `${engMeta.provider} (${engMeta.views} açı)`;
  }
  if (engLabel) {
    engTag.textContent = engLabel;
    engTag.hidden = false;
  } else {
    engTag.hidden = true;
  }

  const diagEl = $("studio-diag-banner");
  if (diagEl) {
    const notes = [];
    if (engMeta && engMeta.scale_reference && engMeta.scale_reference.detected) {
      const sr = engMeta.scale_reference;
      notes.push(`📏 ${sr.label}${sr.est_object_mm ? ` → ${sr.est_object_mm} mm` : ""}`);
    }
    if (engMeta && engMeta.auto_level && engMeta.auto_level.applied) {
      notes.push(`📐 Otomatik doğrultuldu (${engMeta.auto_level.correction_deg}°)`);
    }
    if (engMeta && engMeta.color_projected) {
      notes.push("🎨 Fotoğraflardan çoklu açı renk projeksiyonu uygulandı");
    }
    if (engMeta && engMeta.quality_warning) {
      diagEl.className = "diag-banner warn";
      diagEl.textContent = engMeta.quality_warning;
      diagEl.hidden = false;
    } else if (engMeta && engMeta.cloud_fallback_reason) {
      const sub = engMeta.frames_submitted || 1;
      const prefix = sub > 1 ? `Yerel TripoSR yedeği (${sub} fotoğraftan en net 1'i kullanıldı): ` : "Yerel TripoSR yedeği kullanıldı: ";
      diagEl.className = "diag-banner info";
      diagEl.textContent = prefix + engMeta.cloud_fallback_reason + (notes.length ? ` • ${notes.join(" • ")}` : "");
      diagEl.hidden = false;
    } else if (notes.length > 0) {
      diagEl.className = "diag-banner info";
      diagEl.textContent = notes.join(" • ");
      diagEl.hidden = false;
    } else {
      diagEl.hidden = true;
    }
  }

  const wt = $("vp-watertight");
  wt.hidden = false;
  const lowGeom = Boolean(engMeta && engMeta.quality_warning);
  wt.className = `badge ${stats.watertight && !lowGeom ? "ok" : "warn"}`;
  wt.textContent = lowGeom
    ? (state.lang === "tr" ? "Zayıf Geometri" : "Weak Geometry")
    : (stats.watertight ? i18n.t("watertightOk") : i18n.t("watertightWarn"));

  const [w, d, h] = stats.bbox_mm || [0, 0, 0];
  $("m-dims").textContent = `${w.toFixed(1)} × ${d.toFixed(1)} × ${h.toFixed(1)} mm`;
  $("m-faces").textContent = (stats.faces || 0).toLocaleString();
  $("m-vol").textContent = `${(stats.volume_cm3 || 0).toFixed(1)} cm³`;
  $("m-pla").textContent = `~${(stats.est_pla_grams || 0).toFixed(1)} g`;
  const undoBtn = $("btn-undo-mesh");
  if (undoBtn) undoBtn.disabled = !(state.currentMeta && state.currentMeta.can_undo);
}

async function downloadServerExport(scanId, fmt, safeName) {
  try {
    showToast(`.${fmt.toUpperCase()} indiriliyor...`);
    const res = await authFetch(apiUrl(`/api/scans/${scanId}/export/${fmt}`));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${safeName}.${fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    showToast(`.${fmt.toUpperCase()} hazırlandı (${(blob.size / 1024).toFixed(0)} KB)`);
  } catch (err) {
    showToast(`İndirme hatası: ${err.message}`);
  }
}

async function handleExport(fmt) {
  if (!state.currentMesh && !state.currentScanId) {
    showToast("Önce bir 3D tarama oluşturun veya örnek modeli açın.");
    return;
  }
  const safeName = ((state.currentMeta && state.currentMeta.name) || "scan3d_model").replace(/[^a-zA-Z0-9._-]+/g, "_");

  if (state.currentScanId && state.backendOnline && (!state.authRequired || state.authenticated)) {
    await downloadServerExport(state.currentScanId, fmt, safeName);
    return;
  }

  try {
    const res = await workerCall("export", { mesh: state.currentMesh, fmt, name: safeName });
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
    if (payload.action === "rescale" && payload.scale_factor && state.currentMesh) {
      const s = payload.scale_factor;
      const pos = state.currentMesh.positions;
      for (let i = 0; i < pos.length; i++) pos[i] *= s;
      const b = state.currentMeta.stats.bbox_mm;
      state.currentMeta.stats.bbox_mm = b.map((v) => +(v * s).toFixed(2));
      state.currentMeta.stats.volume_cm3 = +(state.currentMeta.stats.volume_cm3 * s * s * s).toFixed(2);
      viewport.setMesh(state.currentMesh, []);
      updateStudioMetaUI(state.currentMeta.name, state.currentMeta.stats, null);
      showToast("Model yeniden ölçeklendi");
      return;
    }
    showToast(i18n.t("needBackend"));
    return;
  }

  try {
    showProgress(true, 45, "Geometri işleniyor...");
    const res = await authFetch(apiUrl(`/api/scans/${state.currentScanId}/edit`), {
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
  if (!state.backendOnline || (state.authRequired && !state.authenticated)) {
    $("vault-grid").innerHTML = "";
    $("vault-empty").hidden = false;
    return;
  }
  try {
    const res = await authFetch(apiUrl("/api/scans"));
    if (!res.ok) return;
    const data = await res.json();
    state.scans = data.scans || [];
    const badge = $("vault-badge");
    badge.textContent = String(state.scans.length);
    badge.hidden = state.scans.length === 0;

    while (_vaultThumbUrls.length) URL.revokeObjectURL(_vaultThumbUrls.pop());
    const grid = $("vault-grid");
    grid.innerHTML = "";
    $("vault-empty").hidden = state.scans.length > 0;

    for (const sc of state.scans) {
      const card = document.createElement("article");
      card.className = "vault-card";
      const [w, d, h] = (sc.stats && sc.stats.bbox_mm) || [0, 0, 0];
      const em = sc.engine_meta || {};
      let engName = (em.provider || em.model || em.engine) || sc.mode;
      if (em.engine === "local_triposr_cpu" && !em.cloud_fallback_reason) {
        engName = "🎨 Renkli • TripoSR (Kasa)";
      } else if (em.provider && /Hunyuan3D-2mv|Hi3DGen/i.test(em.provider) && em.textured !== true) {
        engName = `💎 Yüksek Detay • ${em.provider.split("/").pop()}`;
      }
      const safeName = (sc.name || sc.id).replace(/[^a-zA-Z0-9._-]+/g, "_");
      card.innerHTML = `
        <div class="vault-thumb">
          ${sc.has_thumb ? `<img data-thumb-id="${sc.id}" alt="${escapeHtml(sc.name)}" loading="lazy" />` : `<span class="mono">3D</span>`}
        </div>
        <div class="vault-body">
          <h3>${escapeHtml(sc.name)}</h3>
          <div class="vault-meta">${w.toFixed(0)}×${d.toFixed(0)}×${h.toFixed(0)} mm • ${(sc.stats?.faces || 0).toLocaleString()} Δ</div>
          <div class="vault-meta">${escapeHtml(engName)}</div>
          <div class="vault-actions">
            <button type="button" class="btn primary sm" data-open="${sc.id}">${i18n.t("openScan")}</button>
            <button type="button" class="btn secondary sm" data-vexp="stl">STL</button>
            <button type="button" class="btn secondary sm" data-vexp="3mf">3MF</button>
            <button type="button" class="btn secondary sm" data-vexp="glb">GLB</button>
            <button type="button" class="btn ghost sm" data-del="${sc.id}">${i18n.t("deleteScan")}</button>
          </div>
        </div>
      `;
      if (sc.has_thumb) {
        const imgEl = card.querySelector("img[data-thumb-id]");
        authFetch(apiUrl(`/api/scans/${sc.id}/thumb.jpg`))
          .then((r) => (r.ok ? r.blob() : null))
          .then((blob) => {
            if (!blob || !imgEl) return;
            const u = URL.createObjectURL(blob);
            _vaultThumbUrls.push(u);
            imgEl.src = u;
          })
          .catch(() => {});
      }
      card.querySelectorAll("[data-vexp]").forEach((btn) => {
        btn.onclick = () => downloadServerExport(sc.id, btn.getAttribute("data-vexp"), safeName);
      });
      card.querySelector(`[data-open="${sc.id}"]`).onclick = async () => {
        await loadServerScan(sc.id, sc);
        switchView("studio");
      };
      card.querySelector(`[data-del="${sc.id}"]`).onclick = async () => {
        if (!confirm(i18n.t("confirmDelete"))) return;
        await authFetch(apiUrl(`/api/scans/${sc.id}`), { method: "DELETE" });
        refreshVault();
      };
      grid.appendChild(card);
    }
  } catch (_) {}
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function fetchWithTimeout(url, opts = {}, timeoutMs = 4500) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, { ...opts, signal: ctrl.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function probeHealth(baseUrl, timeoutMs = 4200) {
  try {
    const res = await fetchWithTimeout(
      `${baseUrl}/api/health`,
      { cache: "no-store", headers: authHeaders() },
      timeoutMs,
    );
    if (!res.ok) return null;
    const data = await res.json();
    if (data && data.ok === true) return data;
  } catch (_) {}
  return null;
}

let _lastHealthCheckTs = 0;

function compareSemver(a, b) {
  const pa = String(a || "").split(".").map((n) => parseInt(n, 10) || 0);
  const pb = String(b || "").split(".").map((n) => parseInt(n, 10) || 0);
  for (let i = 0; i < 3; i++) {
    if ((pa[i] || 0) !== (pb[i] || 0)) return (pa[i] || 0) - (pb[i] || 0);
  }
  return 0;
}

function maybeRefreshForServerVersion(serverVersion) {
  if (!serverVersion || compareSemver(serverVersion, CLIENT_VERSION) <= 0) return;
  const prog = $("modal-progress");
  if (prog && !prog.hidden) return; // Never interrupt an active 3D reconstruction
  try {
    if (sessionStorage.getItem("scan3d_reloaded_for") === serverVersion) return;
    sessionStorage.setItem("scan3d_reloaded_for", serverVersion);
  } catch (_) {
    return;
  }
  const reloadNow = () => {
    const u = new URL(window.location.href);
    u.searchParams.set("v", serverVersion);
    window.location.replace(u.toString());
  };
  if ("caches" in window) {
    caches.keys().then((ks) => Promise.all(ks.map((k) => caches.delete(k)))).finally(reloadNow);
  } else {
    reloadNow();
  }
}

function updateAuthBanner() {
  const banner = $("auth-banner");
  if (!banner) return;
  const show = state.backendOnline && state.authRequired && !state.authenticated;
  banner.hidden = !show;
  if (!show) {
    const errEl = $("banner-auth-error");
    if (errEl) { errEl.hidden = true; errEl.textContent = ""; }
  }
}

let _cloudStatusFetched = false;
async function refreshCloudPoolStatus() {
  const el = $("cloud-pool-status");
  if (!el || !state.backendOnline || (state.authRequired && !state.authenticated)) return;
  if (_cloudStatusFetched) return;
  _cloudStatusFetched = true;
  try {
    const res = await authFetch(apiUrl("/api/cloud/status"), { cache: "no-store" }, 8000);
    if (!res.ok) { _cloudStatusFetched = false; return; }
    const data = await res.json();
    const online = (data.providers || []).filter((p) => p.online);
    const names = online.slice(0, 4).map((p) => p.name).join(", ");
    el.textContent = online.length
      ? `✓ ${online.length}/${data.total_count} HF Bulut GPU Hazır (${names})`
      : "Bulut GPU şu an meşgul — Yerel TripoSR hazır";
  } catch (_) {
    _cloudStatusFetched = false;
  }
}

async function handleCheckScaleRef() {
  const statusEl = $("scale-ref-status");
  const refSel = $("opt-scale-ref");
  if (!state.frames.length) {
    showToast("Önce nesne + 1 TL / kredi kartı içeren bir fotoğraf ekleyin.");
    return;
  }
  if (!state.backendOnline || (state.authRequired && !state.authenticated)) {
    showToast(i18n.t("needAuth"));
    return;
  }
  const refType = refSel ? refSel.value : "auto";
  if (refType === "none") {
    if (statusEl) statusEl.textContent = "Manuel boyut (mm) modu seçili.";
    return;
  }
  if (statusEl) statusEl.textContent = "1 TL / Kredi Kartı aranıyor...";
  try {
    const fd = new FormData();
    fd.append("file", state.frames[0].blob, "scale_check.jpg");
    fd.append("ref_type", refType);
    const res = await authFetch(apiUrl("/api/scale/detect"), { method: "POST", body: fd }, 15000);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (!data.detected) {
      if (statusEl) statusEl.textContent = data.message || "Referans bulunamadı — nesnenin hemen yanına düz koyun.";
      showToast("1 TL veya kredi kartı algılanamadı");
      return;
    }
    const mmTxt = data.est_object_mm ? ` • Nesne ~${data.est_object_mm} mm` : "";
    if (statusEl) statusEl.textContent = `✓ ${data.label} (Eğim ${data.tilt_deg}°${mmTxt})`;
    if (data.est_object_mm && data.est_object_mm >= 25 && data.est_object_mm <= 280) {
      const rounded = Math.round(data.est_object_mm / 5) * 5;
      $("opt-size").value = String(rounded);
      $("out-size").textContent = `${data.est_object_mm} mm`;
    }
    showToast(`✓ ${data.label} algılandı!${mmTxt}`, 4500);
  } catch (err) {
    if (statusEl) statusEl.textContent = `Ölçek testi hatası: ${err.message}`;
  }
}

function applyHealthResult(data) {
  _lastHealthCheckTs = Date.now();
  state.backendOnline = true;
  state.connecting = false;
  state.serverInfo = data;
  state.authRequired = Boolean(data.auth_required);
  state.authenticated = data.auth_required ? Boolean(data.authenticated) : true;
  state.deviceInfo = data.device || null;
  if (state.authRequired && !state.authenticated && state.deviceToken) {
    // Stored token was revoked on Kasa — purge it cleanly
    state.deviceToken = "";
    localStorage.removeItem("scan3d_device_token");
  }
  updateBackendBadge();
  updateAuthBanner();
  if (!state.authRequired || state.authenticated) refreshCloudPoolStatus();
  const pairModal = $("modal-pair");
  if (pairModal && !pairModal.hidden) renderPairModalState();
  maybeRefreshForServerVersion(data.version);
}

function openAuthModal(prefillKey = "") {
  const modal = $("modal-auth");
  if (!modal) return;
  modal.hidden = false;
  const errEl = $("auth-error");
  if (errEl) { errEl.hidden = true; errEl.textContent = ""; }
  const devInput = $("input-device-name");
  if (devInput && !devInput.value.trim()) devInput.value = guessDeviceName();
  const keyInput = $("input-auth-key");
  if (keyInput) {
    if (prefillKey) keyInput.value = prefillKey;
    setTimeout(() => keyInput.focus(), 50);
  }
}

async function submitAuthKey(rawKey, deviceName = "", ui = {}) {
  const key = String(rawKey || "").trim();
  const errEl = ui.errEl || $("auth-error");
  const btn = ui.btnEl || $("btn-auth-submit");
  if (!key) return false;
  if (errEl) { errEl.hidden = true; errEl.textContent = ""; }
  if (btn) btn.disabled = true;
  try {
    if (!state.backendOnline) {
      const found = await checkBackendHealth({ allowDiscover: true, forceDiscover: true });
      if (!found) {
        if (errEl) { errEl.textContent = "Kasa sunucusuna ulaşılamadı — Kasa'nın açık olduğundan emin olun."; errEl.hidden = false; }
        return false;
      }
    }
    const res = await fetchWithTimeout(
      apiUrl("/api/auth/login"),
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key, device_name: deviceName || guessDeviceName() }),
      },
      10000,
    );
    const data = await res.json().catch(() => ({}));
    if (!res.ok || !data.ok) {
      const msg = data.detail || `Giriş başarısız (HTTP ${res.status})`;
      if (errEl) { errEl.textContent = msg; errEl.hidden = false; }
      return false;
    }
    if (data.device_token) {
      state.deviceToken = data.device_token;
      localStorage.setItem("scan3d_device_token", data.device_token);
    }
    state.authenticated = true;
    state.deviceInfo = { device_id: data.device_id, device_name: data.device_name };
    for (const id of ["input-auth-key", "input-banner-auth-key", "input-pair-auth-key"]) {
      const inp = $(id);
      if (inp) inp.value = "";
    }
    for (const id of ["auth-error", "banner-auth-error", "pair-auth-error"]) {
      const el = $(id);
      if (el) { el.hidden = true; el.textContent = ""; }
    }
    $("modal-auth").hidden = true;
    updateAuthBanner();
    await checkBackendHealth({ allowDiscover: false });
    renderPairModalState();
    showToast(i18n.t("authSuccess"), 3800);
    await refreshVault();
    if (state.scans.length > 0) {
      await loadServerScan(state.scans[0].id, state.scans[0]).catch(() => {});
    }
    return true;
  } catch (err) {
    if (errEl) { errEl.textContent = `Sunucuya erişilemedi: ${err.message}`; errEl.hidden = false; }
    return false;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function logoutDevice() {
  try {
    await fetchWithTimeout(apiUrl("/api/auth/logout"), { method: "POST", headers: authHeaders() }, 5000);
  } catch (_) {}
  state.deviceToken = "";
  localStorage.removeItem("scan3d_device_token");
  state.authenticated = false;
  state.deviceInfo = null;
  state.scans = [];
  $("vault-grid").innerHTML = "";
  $("vault-badge").hidden = true;
  await checkBackendHealth({ allowDiscover: false });
  updateAuthBanner();
  renderPairModalState();
  showToast(i18n.t("authLoggedOut"), 3200);
  $("modal-pair").hidden = true;
  openAuthModal();
}

async function fetchBeaconEndpoints() {
  const extract = (obj) => {
    if (!obj || typeof obj !== "object") return [];
    const ts = Date.parse(obj.updated_at || "") || 0;
    const out = [];
    for (const key of ["tunnel_url", "alt_tunnel_url"]) {
      const u = normalizeServerUrl(obj[key]);
      if (u && u.startsWith("https://")) out.push({ url: u, ts });
    }
    return out;
  };

  const fetchApi = (async () => {
    const res = await fetchWithTimeout(
      BEACON_API_URL,
      { cache: "no-store", headers: { Accept: "application/vnd.github+json" } },
      10000,
    );
    if (!res.ok) return [];
    const gist = await res.json();
    const rawContent = gist?.files?.["scan3d-beacon.json"]?.content;
    return rawContent ? extract(JSON.parse(rawContent)) : [];
  })().catch(() => []);

  const fetchRaw = (async () => {
    const res = await fetchWithTimeout(`${BEACON_RAW_URL}?t=${Date.now()}`, { cache: "no-store" }, 10000);
    return res.ok ? extract(await res.json()) : [];
  })().catch(() => []);

  // Fast-path: return immediately as soon as API succeeds, or wait <=1s for API if Raw finishes first
  const firstApi = await Promise.race([
    fetchApi.then((r) => (r.length ? { src: "api", items: r } : null)),
    fetchRaw.then((r) => (r.length ? { src: "raw", items: r } : null)),
  ]);

  let entries = [];
  if (firstApi && firstApi.src === "api") {
    entries = firstApi.items;
  } else {
    const [a, b] = await Promise.all([
      Promise.race([fetchApi, new Promise((r) => setTimeout(() => r([]), firstApi ? 900 : 10500))]),
      fetchRaw,
    ]);
    entries = [...(a || []), ...(b || [])];
  }

  entries.sort((a, b) => b.ts - a.ts);
  const urls = [];
  for (const e of entries) {
    if (!urls.includes(e.url)) urls.push(e.url);
  }
  return urls;
}

function renderPairModalState() {
  const info = state.serverInfo;
  const liveTunnel = (info && info.tunnel_url) || (state.apiBase.startsWith("https://") ? state.apiBase : null);
  const pagesBase = (info && info.pages_url) || "https://meucak.github.io/scan3d/";
  const targetUrl =
    (info && info.pair_url) ||
    (liveTunnel ? `${pagesBase}?server=${encodeURIComponent(liveTunnel)}` : null) ||
    (window.location.protocol === "https:" ? window.location.href : pagesBase);

  $("pair-url-input").value = targetUrl;
  $("qr-container").innerHTML = renderQrSvg(targetUrl, 212);
  $("input-api-base").value = state.apiBase || liveTunnel || "";

  const alts = [];
  if (liveTunnel) {
    alts.push(`<span>HTTPS Tünel: <a href="${escapeHtml(liveTunnel)}" target="_blank" rel="noopener">${escapeHtml(liveTunnel)}</a></span>`);
  } else if (state.backendOnline) {
    alts.push(`<span>${escapeHtml(i18n.t("tunnelPending"))}</span>`);
  }
  alts.push(`<span>Kalıcı PWA (Oto-Bağlan): <a href="${escapeHtml(pagesBase)}" target="_blank" rel="noopener">${escapeHtml(pagesBase)}</a></span>`);
  if (info && info.lan_url) alts.push(`<span>Yerel Ağ (LAN): <a href="${escapeHtml(info.lan_url)}" target="_blank" rel="noopener">${escapeHtml(info.lan_url)}</a></span>`);
  if (info && info.tailscale_url) alts.push(`<span>Tailscale: <a href="${escapeHtml(info.tailscale_url)}" target="_blank" rel="noopener">${escapeHtml(info.tailscale_url)}</a></span>`);
  $("pair-alt-links").innerHTML = alts.join("");

  const hintEl = $("pair-conn-hint");
  if (hintEl) {
    if (!state.backendOnline) {
      hintEl.textContent = "Kasa sunucusu aranıyor — Kasa açıksa 'Otomatik Bul' ile anında bağlanır.";
    } else if (state.authRequired && !state.authenticated) {
      hintEl.textContent = "🔒 Kasa bulundu, cihaz yetkilendirmesi gerekiyor (scan3d key).";
    } else {
      hintEl.textContent = `✓ Bağlı: ${state.apiBase || window.location.origin}`;
    }
  }

  const devStatusEl = $("auth-device-status");
  const pairForm = $("form-pair-auth");
  const logoutBtn = $("btn-auth-logout");
  if (devStatusEl && pairForm && logoutBtn) {
    if (state.authenticated && state.deviceInfo) {
      devStatusEl.textContent = `✓ Yetkili: ${state.deviceInfo.device_name} (${state.deviceInfo.device_id})`;
      pairForm.hidden = true;
      logoutBtn.hidden = false;
    } else if (state.backendOnline && state.authRequired) {
      devStatusEl.textContent = "🔒 Yetkisiz — Kasa anahtarını aşağıya girin (scan3d key)";
      pairForm.hidden = false;
      logoutBtn.hidden = true;
    } else {
      devStatusEl.textContent = "Kasa anahtarını (scan3d key) aşağıya yapıştırıp yetkilendirin";
      pairForm.hidden = false;
      logoutBtn.hidden = true;
    }
  }
}

async function openPairModal() {
  const modal = $("modal-pair");
  modal.hidden = false;
  renderPairModalState();
  await checkBackendHealth({ allowDiscover: true });
  renderPairModalState();

  if (state.backendOnline && (!state.authRequired || state.authenticated)) {
    try {
      const sr = await (await authFetch(apiUrl("/api/settings"), { cache: "no-store" }, 4000)).json();
      $("hf-token-status").textContent = sr.has_hf_token
        ? `✓ HF Token kayıtlı (${sr.hf_token_hint})`
        : "Kayıtlı token yok (Ücretsiz HF Token ile 4-açı GPU aktif olur)";
    } catch (_) {}
  } else if (state.backendOnline && state.authRequired) {
    $("hf-token-status").textContent = "Önce Kasa erişim anahtarı ile cihazı yetkilendirin.";
  } else {
    $("hf-token-status").textContent = "Önce Kasa sunucusuna bağlanın.";
  }
}

let _healthInFlight = null;
async function checkBackendHealth({ allowDiscover = true, forceDiscover = false } = {}) {
  if (_healthInFlight && !forceDiscover) return _healthInFlight;
  const run = (async () => {
    if (!state.backendOnline) {
      state.connecting = true;
      updateBackendBadge();
    }

    // 1. Try current endpoint first (same-origin on Kasa/Tunnel, or saved tunnel on GitHub Pages)
    if (!forceDiscover && (!IS_GITHUB_PAGES || state.apiBase)) {
      const data = await probeHealth(state.apiBase, 7500);
      if (data) {
        applyHealthResult(data);
        return true;
      }
    }

    // 2. Auto-discover live Kasa HTTPS tunnel via GitHub Gist beacon (works on GitHub Pages AND stale cached tunnel PWAs!)
    if (allowDiscover) {
      const candidates = await fetchBeaconEndpoints();
      for (const cand of candidates) {
        if (!forceDiscover && cand === state.apiBase) continue;
        const data = await probeHealth(cand, 8500);
        if (data) {
          state.apiBase = cand;
          localStorage.setItem("scan3d_api_base", cand);
          applyHealthResult(data);
          return true;
        }
      }
    }

    state.backendOnline = false;
    state.connecting = false;
    updateBackendBadge();
    return false;
  })();

  _healthInFlight = run;
  try {
    return await run;
  } finally {
    if (_healthInFlight === run) _healthInFlight = null;
  }
}

async function loadDemoModel() {
  const mesh = await workerCall("demo_mesh", {});
  loadLocalMesh(mesh, state.lang === "tr" ? "Örnek Seramik Vazo (68 mm)" : "Sample Ceramic Vessel (68 mm)");
  switchView("studio");
}

function bindEvents() {
  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.getAttribute("data-view")));
  });

  document.querySelectorAll(".mode-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.mode = card.getAttribute("data-mode");
      document.querySelectorAll(".mode-card").forEach((c) => {
        const on = c === card;
        c.classList.toggle("active", on);
        c.setAttribute("aria-checked", String(on));
      });
      updateModeUI();
    });
  });

  document.querySelectorAll(".profile-card").forEach((card) => {
    card.addEventListener("click", () => {
      applyAiProfile(card.getAttribute("data-profile"), { syncSelect: true });
    });
    card.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const cards = Array.from(document.querySelectorAll(".profile-card"));
        const next = cards[(cards.indexOf(card) + 1) % cards.length];
        if (next) {
          next.focus();
          applyAiProfile(next.getAttribute("data-profile"), { syncSelect: true });
        }
      }
    });
  });

  const aiProvSel = $("opt-ai-provider");
  if (aiProvSel) {
    aiProvSel.addEventListener("change", () => {
      const v = aiProvSel.value;
      if (v === "local_triposr") applyAiProfile("color_local", { syncSelect: false });
      else if (v === "hq_geometry") applyAiProfile("hq_geometry", { syncSelect: false });
      else applyAiProfile("custom", { syncSelect: false });
    });
  }

  $("btn-theme").addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
  $("btn-lang").addEventListener("click", () => {
    state.lang = state.lang === "tr" ? "en" : "tr";
    localStorage.setItem("scan3d_lang", state.lang);
    i18n.setLang(state.lang);
    applyI18n();
  });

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

  $("input-gallery").addEventListener("change", (e) => {
    handleImportImages(e.target.files);
    e.target.value = "";
  });
  $("input-native-cam").addEventListener("change", (e) => {
    handleImportImages(e.target.files);
    e.target.value = "";
  });
  $("input-video").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) {
      state.videoFile = f;
      renderFilmstrip();
      showToast(`360° Video seçildi: ${f.name}`);
    }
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
    state.videoFile = null;
    camera.resetSectors();
    updateCoverageRing(null, camera.capturedSectors);
    renderFilmstrip();
  });

  $("opt-size").addEventListener("input", (e) => { $("out-size").textContent = `${e.target.value} mm`; });
  $("opt-depth").addEventListener("input", (e) => { $("out-depth").textContent = `${e.target.value} mm`; });
  $("opt-base").addEventListener("input", (e) => { $("out-base").textContent = `${e.target.value} mm`; });
  $("opt-smooth").addEventListener("input", (e) => { $("out-smooth").textContent = e.target.value; });

  $("btn-build-3d").addEventListener("click", handleBuild3D);
  $("btn-load-demo").addEventListener("click", loadDemoModel);
  $("btn-vault-start").addEventListener("click", () => switchView("scan"));
  $("btn-refresh-vault").addEventListener("click", refreshVault);
  $("btn-preview-mat").addEventListener("click", () => window.open("./Scan3D_Metrik_Mat_A4_1to1.svg", "_blank", "noopener"));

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
    if (next && $("btn-lay-flat")) $("btn-lay-flat").setAttribute("aria-pressed", "false");
    viewport.setCaliperMode(next);
  });
  if ($("btn-lay-flat")) {
    $("btn-lay-flat").addEventListener("click", (e) => {
      const next = e.currentTarget.getAttribute("aria-pressed") !== "true";
      e.currentTarget.setAttribute("aria-pressed", String(next));
      if (next) {
        $("btn-caliper").setAttribute("aria-pressed", "false");
        $("caliper-box").hidden = true;
        showToast(i18n.t("layFlatHint"), 4200);
      }
      viewport.setLayFlatMode(next);
    });
  }
  if ($("btn-check-scale")) $("btn-check-scale").addEventListener("click", handleCheckScaleRef);
  $("btn-reset-cam").addEventListener("click", () => viewport.resetCamera());
  $("slider-slice").addEventListener("input", (e) => {
    const pct = parseInt(e.target.value, 10);
    $("out-slice").textContent = `${pct}%`;
    viewport.setSliceRatio(pct / 100);
  });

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
  if ($("btn-auto-level")) {
    $("btn-auto-level").addEventListener("click", () => handleServerEdit({ action: "auto_level" }));
  }
  if ($("btn-repair-mesh")) {
    $("btn-repair-mesh").addEventListener("click", () => handleServerEdit({ action: "repair_watertight" }));
  }
  if ($("btn-undo-mesh")) {
    $("btn-undo-mesh").addEventListener("click", () => handleServerEdit({ action: "undo" }));
  }
  if ($("btn-apply-rot")) {
    $("btn-apply-rot").addEventListener("click", () => {
      const rx = parseFloat($("rot-x").value) || 0;
      const ry = parseFloat($("rot-y").value) || 0;
      const rz = parseFloat($("rot-z").value) || 0;
      if (Math.abs(rx) + Math.abs(ry) + Math.abs(rz) < 0.05) return;
      handleServerEdit({ action: "rotate", rx_deg: rx, ry_deg: ry, rz_deg: rz });
      $("rot-x").value = "0";
      $("rot-y").value = "0";
      $("rot-z").value = "0";
    });
  }
  document.querySelectorAll("[data-quick-rot]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [rx, ry, rz] = btn.getAttribute("data-quick-rot").split(",").map(Number);
      handleServerEdit({ action: "rotate", rx_deg: rx || 0, ry_deg: ry || 0, rz_deg: rz || 0 });
    });
  });
  $("btn-smooth-mesh").addEventListener("click", () => handleServerEdit({ action: "smooth", iterations: 4 }));
  $("btn-decimate-mesh").addEventListener("click", () => handleServerEdit({ action: "decimate", max_faces: 40000 }));

  document.querySelectorAll("[data-export]").forEach((btn) => {
    btn.addEventListener("click", () => handleExport(btn.getAttribute("data-export")));
  });

  // Phone Pairing + Server URL + Auto-Discovery + Device Auth + HF Token Settings
  $("backend-pill").addEventListener("click", async () => {
    if (!state.backendOnline) {
      showToast(i18n.t("backendConnecting"), 2200);
      const ok = await checkBackendHealth({ allowDiscover: true, forceDiscover: true });
      if (ok) {
        if (state.authRequired && !state.authenticated) {
          openAuthModal();
          return;
        }
        showToast(i18n.t("reconnected"), 3200);
        refreshVault();
        return;
      }
    } else if (state.authRequired && !state.authenticated) {
      openAuthModal();
      return;
    }
    openPairModal();
  });
  $("form-auth-login").addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitAuthKey($("input-auth-key").value, $("input-device-name").value, {
      errEl: $("auth-error"),
      btnEl: $("btn-auth-submit"),
    });
  });
  $("form-banner-auth").addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitAuthKey($("input-banner-auth-key").value, guessDeviceName(), {
      errEl: $("banner-auth-error"),
      btnEl: $("btn-banner-auth-submit"),
    });
  });
  $("form-pair-auth").addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitAuthKey($("input-pair-auth-key").value, guessDeviceName(), {
      errEl: $("pair-auth-error"),
      btnEl: $("btn-pair-auth-submit"),
    });
  });
  $("btn-auth-logout").addEventListener("click", logoutDevice);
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
  $("btn-save-server").addEventListener("click", async () => {
    const raw = $("input-api-base").value;
    const val = normalizeServerUrl(raw);
    if (raw.trim() && !val) {
      showToast("Geçersiz sunucu adresi (ör: https://....trycloudflare.com)", 4500);
      return;
    }
    if (window.location.protocol === "https:" && val.startsWith("http://")) {
      showToast(i18n.t("mixedContentWarn"), 5500);
      return;
    }
    state.apiBase = val;
    $("input-api-base").value = val;
    localStorage.setItem("scan3d_api_base", val);
    const ok = await checkBackendHealth({ allowDiscover: false });
    renderPairModalState();
    showToast(ok ? "Kasa sunucusuna bağlanıldı!" : "Sunucuya erişilemedi (Otomatik Bul'u deneyin)");
    if (ok) refreshVault();
  });
  $("btn-auto-discover").addEventListener("click", async () => {
    showToast(i18n.t("backendConnecting"), 2200);
    const ok = await checkBackendHealth({ allowDiscover: true, forceDiscover: true });
    renderPairModalState();
    showToast(ok ? i18n.t("reconnected") : "Canlı Kasa tüneli bulunamadı — Kasa'nın açık olduğundan emin olun.", 4200);
    if (ok) refreshVault();
  });
  window.addEventListener("online", () => {
    if (!state.backendOnline) {
      checkBackendHealth({ allowDiscover: true }).then((ok) => {
        if (ok) { showToast(i18n.t("reconnected")); refreshVault(); }
      });
    }
  });
  let _swReg = null;
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) return;
    if (_swReg) _swReg.update().catch(() => {});
    if (!state.backendOnline || (Date.now() - _lastHealthCheckTs) > 45000) {
      checkBackendHealth({ allowDiscover: true }).then((ok) => {
        if (ok && (!state.authRequired || state.authenticated)) refreshVault();
      });
    }
  });
  setInterval(() => {
    if (!document.hidden && !state.backendOnline) {
      checkBackendHealth({ allowDiscover: true }).then((ok) => {
        if (ok) { showToast(i18n.t("reconnected")); refreshVault(); }
      });
    }
  }, 15000);
  window._setSwReg = (reg) => { _swReg = reg; };
  $("btn-save-token").addEventListener("click", async () => {
    if (!state.backendOnline) { showToast(i18n.t("needBackend")); return; }
    if (state.authRequired && !state.authenticated) { showToast(i18n.t("needAuth")); openAuthModal(); return; }
    const tok = $("input-hf-token").value.trim();
    const res = await authFetch(apiUrl("/api/settings"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hf_token: tok }),
    });
    if (res.ok) {
      const sr = await res.json();
      $("input-hf-token").value = "";
      $("hf-token-status").textContent = sr.has_hf_token
        ? `✓ HF Token kayıtlı (${sr.hf_token_hint})`
        : "Token temizlendi";
      showToast(i18n.t("settingsSaved"));
    }
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      $("modal-pair").hidden = true;
      $("modal-auth").hidden = true;
    }
  });
  window.addEventListener("resize", () => viewport.resize());
}

async function init() {
  initCoverageRing();
  applyTheme(state.theme);
  applyI18n();
  bindEvents();

  if ("serviceWorker" in navigator) {
    if (IS_EPHEMERAL_TUNNEL) {
      // Never trap ephemeral tunnel origins in stale offline SW cache
      navigator.serviceWorker.getRegistrations().then((regs) => regs.forEach((r) => r.unregister())).catch(() => {});
    } else if (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1") {
      const hadController = Boolean(navigator.serviceWorker.controller);
      let swReloading = false;
      navigator.serviceWorker.addEventListener("controllerchange", () => {
        if (!hadController || swReloading) return;
        const prog = $("modal-progress");
        if (prog && !prog.hidden) return;
        try {
          const last = Number(sessionStorage.getItem("scan3d_sw_reload_ts") || "0");
          if (Date.now() - last < 15000) return; // Prevent CDN edge-skew reload ping-pong
          sessionStorage.setItem("scan3d_sw_reload_ts", String(Date.now()));
        } catch (_) {}
        swReloading = true;
        window.location.reload();
      });
      navigator.serviceWorker
        .register("./sw.js", { updateViaCache: "none" })
        .then((reg) => {
          if (window._setSwReg) window._setSwReg(reg);
        })
        .catch(() => {});
    }
  }

  const online = await checkBackendHealth();
  if (online && state.authRequired && !state.authenticated && _pendingAuthKey) {
    const keyToUse = _pendingAuthKey;
    _pendingAuthKey = "";
    const redeemed = await submitAuthKey(keyToUse, guessDeviceName());
    if (!redeemed) openAuthModal(keyToUse);
  } else if (online && state.authRequired && !state.authenticated) {
    openAuthModal();
  }

  if (online && (!state.authRequired || state.authenticated)) {
    await refreshVault();
    if (state.scans.length > 0) {
      await loadServerScan(state.scans[0].id, state.scans[0]).catch(() => loadDemoModel());
    } else {
      const mesh = await workerCall("demo_mesh", {});
      loadLocalMesh(mesh, state.lang === "tr" ? "Örnek Seramik Vazo (68 mm)" : "Sample Ceramic Vessel (68 mm)");
    }
  } else {
    const mesh = await workerCall("demo_mesh", {});
    loadLocalMesh(mesh, state.lang === "tr" ? "Örnek Seramik Vazo (68 mm)" : "Sample Ceramic Vessel (68 mm)");
  }
  switchView("scan");
}

init();
