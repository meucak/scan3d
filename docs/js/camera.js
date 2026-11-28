/**
 * Scan3D Phone Camera Capture Engine:
 *  - High-res rear camera stream (environment facingMode) + torch + zoom + flip
 *  - Lightweight 160x120 real-time Laplacian sharpness + motion-stability analyzer (<1 ms/frame)
 *  - Phone DeviceOrientation IMU 360° angular coverage tracker (24 sectors)
 *  - Smart Auto-Capture shutter on angular step & steadiness + haptic pulse
 *  - Optimal 1280px JPEG Q=0.90 frame encoding (~160 KB/frame for instant uploads)
 */

export class CameraCaptureEngine {
  constructor(videoEl, opts = {}) {
    this.video = videoEl;
    this.onTelemetry = opts.onTelemetry || (() => {});
    this.onAutoCapture = opts.onAutoCapture || (() => {});

    this.stream = null;
    this.track = null;
    this.facingMode = "environment";
    this.torchOn = false;
    this.autoCapture = false;
    this.running = false;

    // Lightweight 160x120 analysis canvas (keeps mobile CPU/battery cool)
    this._anCanvas = document.createElement("canvas");
    this._anCanvas.width = 160;
    this._anCanvas.height = 120;
    this._anCtx = this._anCanvas.getContext("2d", { willReadFrequently: true });
    this._prevLuma = null;

    // Export capture canvas (reused to prevent GC churn)
    this._capCanvas = document.createElement("canvas");
    this._capCtx = this._capCanvas.getContext("2d");

    this._timer = 0;
    this.sharpness = 0;
    this.stability = 1;
    this.headingDeg = null;
    this.tiltDeg = null;
    this.rollDeg = null;
    this.capturedSectors = new Set();
    this._lastAutoTs = 0;
    this._boundOrient = (ev) => this._onDeviceOrientation(ev);
  }

  get capabilities() {
    if (!this.track || typeof this.track.getCapabilities !== "function") return {};
    try { return this.track.getCapabilities() || {}; } catch (_) { return {}; }
  }

  async start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("NO_MEDIA_DEVICES");
    }
    this.stop();

    const constraints = {
      audio: false,
      video: {
        facingMode: { ideal: this.facingMode },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
      },
    };
    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
    } catch (_) {
      // Fallback to any available camera
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
    }
    this.track = this.stream.getVideoTracks()[0] || null;
    this.video.srcObject = this.stream;
    this.video.playsInline = true;
    this.video.muted = true;
    await this.video.play();
    this.running = true;
    this.torchOn = false;

    this._startIMU();
    this._startAnalysisLoop();
    return this.capabilities;
  }

  stop() {
    this.running = false;
    this.autoCapture = false;
    if (this._timer) { clearInterval(this._timer); this._timer = 0; }
    window.removeEventListener("deviceorientation", this._boundOrient);
    if (this.stream) {
      for (const tr of this.stream.getTracks()) tr.stop();
      this.stream = null;
      this.track = null;
    }
    if (this.video) this.video.srcObject = null;
    this._prevLuma = null;
  }

  async flip() {
    this.facingMode = this.facingMode === "environment" ? "user" : "environment";
    if (this.running) return this.start();
    return {};
  }

  async toggleTorch() {
    if (!this.track) return false;
    const caps = this.capabilities;
    if (!caps.torch) return false;
    this.torchOn = !this.torchOn;
    try {
      await this.track.applyConstraints({ advanced: [{ torch: this.torchOn }] });
      return this.torchOn;
    } catch (_) {
      this.torchOn = false;
      return false;
    }
  }

  async setZoom(val) {
    if (!this.track) return;
    const caps = this.capabilities;
    if (!caps.zoom) return;
    const clamped = Math.max(caps.zoom.min, Math.min(caps.zoom.max, val));
    try {
      await this.track.applyConstraints({ advanced: [{ zoom: clamped }] });
    } catch (_) {}
  }

  resetSectors() {
    this.capturedSectors.clear();
  }

  setAutoCapture(on) {
    this.autoCapture = !!on;
    this._lastAutoTs = performance.now();
  }

  _startIMU() {
    if (typeof DeviceOrientationEvent !== "undefined") {
      if (typeof DeviceOrientationEvent.requestPermission === "function") {
        DeviceOrientationEvent.requestPermission().then((res) => {
          if (res === "granted") window.addEventListener("deviceorientation", this._boundOrient);
        }).catch(() => {});
      } else {
        window.addEventListener("deviceorientation", this._boundOrient);
      }
    }
  }

  _onDeviceOrientation(ev) {
    if (typeof ev.alpha === "number" && Number.isFinite(ev.alpha)) {
      this.headingDeg = (360 - ev.alpha) % 360;
    }
    if (typeof ev.beta === "number" && Number.isFinite(ev.beta)) {
      // Portrait handheld eye-level camera has beta ≈ 90°; measure pitch deviation from level horizon
      this.tiltDeg = Math.round(Math.abs(ev.beta - 90));
    }
    if (typeof ev.gamma === "number" && Number.isFinite(ev.gamma)) {
      this.rollDeg = Math.round(ev.gamma);
    }
  }

  _startAnalysisLoop() {
    if (this._timer) clearInterval(this._timer);
    // 8 Hz throttled analysis (< 1 ms per tick)
    this._timer = setInterval(() => {
      if (!this.running || this.video.readyState < 2) return;
      const w = 160, h = 120;
      this._anCtx.drawImage(this.video, 0, 0, w, h);
      const img = this._anCtx.getImageData(0, 0, w, h).data;
      const luma = new Float32Array(w * h);
      for (let i = 0; i < w * h; i++) {
        luma[i] = 0.299 * img[i * 4] + 0.587 * img[i * 4 + 1] + 0.114 * img[i * 4 + 2];
      }

      // Discrete Laplacian variance on central 70% ROI for focus sharpness
      let sum = 0, sum2 = 0, cnt = 0;
      for (let y = 18; y < h - 18; y += 2) {
        for (let x = 24; x < w - 24; x += 2) {
          const i = y * w + x;
          const lap = luma[i - 1] + luma[i + 1] + luma[i - w] + luma[i + w] - 4 * luma[i];
          sum += lap;
          sum2 += lap * lap;
          cnt++;
        }
      }
      const mean = sum / Math.max(1, cnt);
      const variance = Math.max(0, sum2 / Math.max(1, cnt) - mean * mean);
      this.sharpness = Math.min(100, Math.round(Math.sqrt(variance) * 3.8));

      // Motion stability from inter-frame MAD
      let motion = 0;
      if (this._prevLuma) {
        let diff = 0;
        for (let i = 0; i < luma.length; i += 4) diff += Math.abs(luma[i] - this._prevLuma[i]);
        motion = diff / (luma.length / 4);
      }
      this._prevLuma = luma;
      this.stability = Math.max(0, Math.min(1, 1 - motion / 18));

      const sector = this.headingDeg !== null ? Math.floor(((this.headingDeg % 360) + 360) % 360 / 15) : null;
      this.onTelemetry({
        sharpness: this.sharpness,
        stability: this.stability,
        headingDeg: this.headingDeg,
        tiltDeg: this.tiltDeg,
        rollDeg: this.rollDeg,
        sector,
        sectorsCount: this.capturedSectors.size,
      });

      // Auto-capture when sharp & steady on a new 15° sector (or every 1.4s if no IMU)
      if (this.autoCapture && this.sharpness >= 22 && this.stability >= 0.62) {
        const now = performance.now();
        if (sector !== null) {
          if (!this.capturedSectors.has(sector) && now - this._lastAutoTs >= 650) {
            this._lastAutoTs = now;
            this.capturedSectors.add(sector);
            this.onAutoCapture(this.headingDeg);
          }
        } else if (now - this._lastAutoTs >= 1400) {
          this._lastAutoTs = now;
          this.onAutoCapture(null);
        }
      }
    }, 125);
  }

  /**
   * Capture current video frame cleanly scaled to maxSide=1280 JPEG Q=0.90 + tiny thumbnail URL.
   */
  async captureFrame(maxSide = 1280) {
    if (!this.running || this.video.readyState < 2) throw new Error("Camera not ready");
    const vw = this.video.videoWidth || 1280;
    const vh = this.video.videoHeight || 720;
    const scale = Math.min(1, maxSide / Math.max(vw, vh));
    const cw = Math.max(64, Math.round(vw * scale));
    const ch = Math.max(64, Math.round(vh * scale));
    this._capCanvas.width = cw;
    this._capCanvas.height = ch;
    this._capCtx.drawImage(this.video, 0, 0, cw, ch);

    const blob = await new Promise((resolve) => this._capCanvas.toBlob(resolve, "image/jpeg", 0.90));
    if (navigator.vibrate) try { navigator.vibrate(16); } catch (_) {}

    if (this.headingDeg !== null) {
      const sec = Math.floor(((this.headingDeg % 360) + 360) % 360 / 15);
      this.capturedSectors.add(sec);
    }

    const thumbUrl = URL.createObjectURL(blob);
    return {
      blob,
      thumbUrl,
      width: cw,
      height: ch,
      angleDeg: this.headingDeg,
      sharpness: this.sharpness,
    };
  }
}

/**
 * Compress/normalize an imported gallery image File to optimal photogrammetry JPEG (maxSide=1280).
 */
export async function normalizeImageFile(file, maxSide = 1280) {
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise((res, rej) => {
      const el = new Image();
      el.onload = () => res(el);
      el.onerror = () => rej(new Error("Invalid image file"));
      el.src = url;
    });
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
    const cw = Math.max(64, Math.round(img.naturalWidth * scale));
    const ch = Math.max(64, Math.round(img.naturalHeight * scale));
    const c = document.createElement("canvas");
    c.width = cw; c.height = ch;
    c.getContext("2d").drawImage(img, 0, 0, cw, ch);
    const blob = await new Promise((resolve) => c.toBlob(resolve, "image/jpeg", 0.90));
    return {
      blob,
      thumbUrl: URL.createObjectURL(blob),
      width: cw,
      height: ch,
      angleDeg: null,
      sharpness: 60,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}
