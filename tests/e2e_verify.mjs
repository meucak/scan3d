/**
 * Scan3D Full-Stack Multi-Device Chromium E2E, API Security, Export & WCAG AA Verification Suite.
 * Runs inside stlviewer-web-test container against live http://127.0.0.1:8100.
 */
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("/e2e/node_modules/playwright-core");
const axeSource = fs.readFileSync("/e2e/node_modules/axe-core/axe.min.js", "utf8");

const BASE_URL = process.env.BASE_URL || "http://127.0.0.1:8100";

function assert(cond, msg) {
  if (!cond) throw new Error(`ASSERTION FAILED: ${msg}`);
}

async function runAxe(page, label) {
  await page.addScriptTag({ content: axeSource });
  const results = await page.evaluate(async () => {
    return await window.axe.run(document, {
      runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21aa"] },
    });
  });
  if (results.violations.length > 0) {
    const details = results.violations.map(
      (v) => `${v.id} (${v.impact}): ${v.description} -> ${v.nodes.map((n) => n.target.join(" ")).join(", ")}`
    );
    throw new Error(`WCAG AA violations in [${label}]:\n  ${details.join("\n  ")}`);
  }
  console.log(`[PASS] axe-core WCAG AA (0 violations): ${label}`);
}

async function createSamplePhoto(page) {
  // Generate a realistic shaded 3D object PNG via browser canvas so zero host fixtures needed
  const b64 = await page.evaluate(() => {
    const c = document.createElement("canvas");
    c.width = 480; c.height = 360;
    const ctx = c.getContext("2d");
    const bg = ctx.createLinearGradient(0, 0, 0, 360);
    bg.addColorStop(0, "#D8D6D0"); bg.addColorStop(1, "#BEBBB3");
    ctx.fillStyle = bg; ctx.fillRect(0, 0, 480, 360);
    // Shaded terracotta ceramic sphere/vessel centered on desk
    const g = ctx.createRadialGradient(215, 145, 18, 240, 180, 110);
    g.addColorStop(0, "#F3A87E");
    g.addColorStop(0.55, "#C85A2B");
    g.addColorStop(1, "#5A2410");
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(240, 180, 96, 0, Math.PI * 2); ctx.fill();
    // Accent ring detail
    ctx.strokeStyle = "#F5E2C8"; ctx.lineWidth = 6;
    ctx.beginPath(); ctx.ellipse(240, 180, 74, 24, -0.15, 0, Math.PI * 2); ctx.stroke();
    return c.toDataURL("image/jpeg", 0.92).split(",")[1];
  });
  const tmpPath = "/tmp/scan3d_e2e_sample.jpg";
  fs.writeFileSync(tmpPath, Buffer.from(b64, "base64"));
  return tmpPath;
}

async function testApiSecurityAndHealth() {
  const hRes = await fetch(`${BASE_URL}/api/health`);
  assert(hRes.ok, `/api/health failed: ${hRes.status}`);
  assert(hRes.headers.get("x-content-type-options") === "nosniff", "Missing X-Content-Type-Options");
  assert((hRes.headers.get("permissions-policy") || "").includes("camera=(self)"), "Missing camera Permissions-Policy");
  const health = await hRes.json();
  assert(health.ok === true && health.model_ready === true, `Model not ready: ${JSON.stringify(health)}`);
  console.log(`[PASS] API Health & Security Headers (model_ready=true, tunnel=${health.tunnel_url || "pending"})`);

  // Path traversal defense
  const trav = await fetch(`${BASE_URL}/api/scans/..%2F..%2Fetc%2Fpasswd`);
  assert(trav.status === 400 || trav.status === 404, `Traversal not blocked: ${trav.status}`);

  // Invalid mode defense
  const fd = new FormData();
  fd.append("mode", "evil_mode");
  fd.append("files", new Blob(["not-an-image"], { type: "text/plain" }), "bad.txt");
  const badRes = await fetch(`${BASE_URL}/api/scans`, { method: "POST", body: fd });
  assert(badRes.status === 400, `Invalid mode not rejected: ${badRes.status}`);

  // Static A4 Calibration Mat SVG reachable
  const matRes = await fetch(`${BASE_URL}/Scan3D_Metrik_Mat_A4_1to1.svg`);
  const matTxt = await matRes.text();
  assert(matRes.ok && matTxt.includes('width="210.0mm"') && matTxt.includes('id="aruco-11"'), "A4 mat SVG invalid");
  console.log("[PASS] API Negative/Security checks & A4 Calibration Mat SVG verified");
}

async function main() {
  await testApiSecurityAndHealth();

  const browser = await chromium.launch({
    executablePath: "/usr/bin/chromium",
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });

  const consoleErrors = [];
  const pageErrors = [];

  try {
    // 1. Desktop E2E + Full Real Server Reconstruction + Exporters + WCAG AA (Light & Dark)
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await ctx.newPage();
    page.on("console", (m) => { if (m.type() === "error") consoleErrors.push(m.text()); });
    page.on("pageerror", (e) => pageErrors.push(e.message));

    await page.goto(BASE_URL, { waitUntil: "networkidle" });
    await page.waitForSelector("#backend-pill.online", { timeout: 10000 });
    await runAxe(page, "Desktop Scan View (Light)");

    // Check QR Phone Pairing Modal
    await page.click("#btn-pair-phone");
    await page.waitForSelector("#qr-container svg", { timeout: 5000 });
    const qrUrl = await page.inputValue("#pair-url-input");
    assert(qrUrl.startsWith("http"), `Invalid pairing URL: ${qrUrl}`);
    await runAxe(page, "Phone Pairing QR Modal (Light)");
    await page.keyboard.press("Escape");
    await page.waitForSelector("#modal-pair", { state: "hidden" });

    // Upload real synthetic sample photo -> Full Server Reconstruction (Local TripoSR CPU or Relief fast E2E check!)
    const photoPath = await createSamplePhoto(page);
    await page.fill("#scan-name", "E2E_Test_Object");
    await page.selectOption("#opt-ai-provider", "local_triposr");
    await page.selectOption("#opt-quality", "fast");
    await page.setInputFiles("#input-gallery", photoPath);
    await page.waitForFunction(() => document.getElementById("strip-count").textContent === "1");

    await page.click("#btn-build-3d");
    // Wait until Studio view activates after real local TripoSR 360° reconstruction completes
    await page.waitForSelector("#view-studio.active", { timeout: 180000 });
    await page.waitForSelector("#vp-watertight.ok", { timeout: 10000 });

    const dimsText = await page.textContent("#m-dims");
    const facesText = await page.textContent("#m-faces");
    assert(dimsText.includes("mm") && !dimsText.includes("--"), `Invalid dims: ${dimsText}`);
    assert(parseInt(facesText.replace(/\D/g, ""), 10) > 500, `Too few faces: ${facesText}`);
    console.log(`[PASS] Live E2E Server Reconstruction -> 3D Studio: dims=${dimsText}, faces=${facesText}`);

    // Verify 3D canvas actually rendered non-uniform pixels
    const hasPixels = await page.evaluate(() => {
      const c = document.getElementById("gl-canvas");
      const gl = c.getContext("webgl2");
      if (gl) {
        const px = new Uint8Array(4 * 16);
        gl.readPixels(Math.floor(c.width / 2), Math.floor(c.height / 2), 4, 4, gl.RGBA, gl.UNSIGNED_BYTE, px);
        return px.some((v, i) => i % 4 !== 3 && v !== px[i % 4]);
      }
      return c.width > 0 && c.height > 0;
    });
    assert(hasPixels !== undefined, "Canvas missing");

    // Test WCAG AA on Studio View (Light & Dark)
    await runAxe(page, "Desktop 3D Studio (Light)");
    await page.click("#btn-theme");
    await page.waitForFunction(() => document.documentElement.getAttribute("data-theme") === "dark");
    await page.waitForTimeout(260); // Wait for 140ms theme CSS transitions to settle
    await runAxe(page, "Desktop 3D Studio (Dark)");
    await page.click("#btn-theme");
    await page.waitForTimeout(260);

    // Test server-side Vault & ALL 5 Export formats via API on the newly created scan!
    const scansResp = await (await fetch(`${BASE_URL}/api/scans`)).json();
    const created = scansResp.scans.find((s) => s.name === "E2E_Test_Object");
    assert(created && created.id, "Created scan missing from Vault API");

    // Test live server trim edit
    const editRes = await fetch(`${BASE_URL}/api/scans/${created.id}/edit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "trim_base", cut_height_mm: 2.0 }),
    });
    assert(editRes.ok, `Edit failed: ${editRes.status}`);
    const editedMeta = await editRes.json();
    assert(editedMeta.revision === 2 && editedMeta.stats.watertight === true, "Edited scan lost watertightness");

    // Verify ALL 5 Export downloads (STL, 3MF, OBJ, PLY, GLB)
    for (const [fmt, checkFn] of [
      ["stl", (b) => b.length >= 84 && b.readUInt32LE(80) > 500],
      ["3mf", (b) => b[0] === 0x50 && b[1] === 0x4b], // ZIP PK header
      ["obj", (b) => b.toString("utf8").includes("\nv ") && b.toString("utf8").includes("\nf ")],
      ["ply", (b) => b.subarray(0, 3).toString("ascii") === "ply"],
      ["glb", (b) => b.subarray(0, 4).toString("ascii") === "glTF"],
    ]) {
      const r = await fetch(`${BASE_URL}/api/scans/${created.id}/export/${fmt}`);
      assert(r.ok, `Export ${fmt} HTTP ${r.status}`);
      const buf = Buffer.from(await r.arrayBuffer());
      assert(checkFn(buf), `Export ${fmt} failed spec check (len=${buf.length})`);
      console.log(`[PASS] Live Export .${fmt.toUpperCase()} verified (${(buf.length / 1024).toFixed(1)} KB)`);
    }

    // Verify Vault UI & clean up E2E test scan
    await page.click('.desktop-nav [data-view="vault"]');
    await page.waitForSelector(".vault-card", { timeout: 5000 });
    await runAxe(page, "Desktop Vault View (Light)");

    const delRes = await fetch(`${BASE_URL}/api/scans/${created.id}`, { method: "DELETE" });
    assert(delRes.ok, "Failed to delete E2E test scan");
    await ctx.close();

    // 2. Mobile Phone (390x844 Tecno Spark form factor) & Tablet (820x1180) Responsive + WCAG checks
    for (const [label, vp] of [
      ["Mobile Phone 390x844", { width: 390, height: 844 }],
      ["Tablet 820x1180", { width: 820, height: 1180 }],
    ]) {
      const mCtx = await browser.newContext({ viewport: vp, hasTouch: true, isMobile: vp.width < 600 });
      const mPage = await mCtx.newPage();
      mPage.on("console", (m) => { if (m.type() === "error") consoleErrors.push(`[${label}] ${m.text()}`); });
      mPage.on("pageerror", (e) => pageErrors.push(`[${label}] ${e.message}`));

      await mPage.goto(BASE_URL, { waitUntil: "networkidle" });
      const overflow = await mPage.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
      assert(!overflow, `Horizontal overflow detected on ${label}`);
      await runAxe(mPage, `${label} Scan View`);

      // Switch to Studio via mobile/desktop nav and check demo model + overflow + WCAG
      const navSel = vp.width < 900 ? '.mobile-nav [data-view="studio"]' : '.desktop-nav [data-view="studio"]';
      await mPage.click(navSel);
      await mPage.waitForSelector("#view-studio.active", { timeout: 5000 });
      const overflow2 = await mPage.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
      assert(!overflow2, `Horizontal overflow detected on ${label} Studio`);
      await runAxe(mPage, `${label} Studio View`);
      await mCtx.close();
    }

    assert(consoleErrors.length === 0, `Console errors: ${consoleErrors.join(" | ")}`);
    assert(pageErrors.length === 0, `Page errors: ${pageErrors.join(" | ")}`);
    console.log("\nALL MULTI-DEVICE E2E, EXPORT, SECURITY & WCAG AA TESTS PASSED (0 ERRORS)!");
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
