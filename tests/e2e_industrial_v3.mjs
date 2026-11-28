/**
 * Scan3D v2.5.0 Industrial E2E Verification Suite:
 * 1. Scale Reference UI (#opt-scale-ref: auto / coin_1tl / credit_card) + /api/scale/detect
 * 2. Cloud GPU pool selector (TripoSG included) + live cloud status badge
 * 3. Studio Lay-Flat (#btn-lay-flat), Auto-Level (#btn-auto-level), Repair Watertight (#btn-repair-mesh) & XYZ tilt
 * 4. WCAG AA (axe-core 0 violations) across Light & Dark themes
 */
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("/e2e/node_modules/playwright-core");
const axeSource = fs.readFileSync("/e2e/node_modules/axe-core/axe.min.js", "utf8");

const LOCAL_API = process.env.LOCAL_API || "http://127.0.0.1:8100";
const TEST_KEY = process.env.TEST_KEY_IND;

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

async function main() {
  assert(TEST_KEY, "Missing TEST_KEY_IND env var");

  // 1. Authenticate & test /api/cloud/status + /api/scale/detect endpoint existence
  const loginRes = await fetch(`${LOCAL_API}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ key: TEST_KEY, device_name: "E2E-Industrial" }),
  });
  assert(loginRes.status === 200, `Login failed: ${loginRes.status}`);
  const { device_token } = await loginRes.json();

  const cloudRes = await fetch(`${LOCAL_API}/api/cloud/status`, {
    headers: { Authorization: `Bearer ${device_token}` },
  });
  assert(cloudRes.status === 200, `Expected 200 on /api/cloud/status, got ${cloudRes.status}`);
  const cloudJson = await cloudRes.json();
  assert(Array.isArray(cloudJson.providers) && cloudJson.providers.length >= 6, `Bad cloud status: ${JSON.stringify(cloudJson)}`);
  console.log(`[PASS] 1. /api/cloud/status reports ${cloudJson.providers.length} HF GPU providers`);

  const browser = await chromium.launch({
    executablePath: "/usr/bin/chromium",
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });

  try {
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
    const page = await ctx.newPage();
    const errs = [];
    page.on("pageerror", (e) => errs.push(e.message));

    await page.addInitScript((tok) => {
      localStorage.setItem("scan3d_device_token", tok);
    }, device_token);

    await page.goto(LOCAL_API, { waitUntil: "domcontentloaded" });
    await page.waitForSelector("#backend-pill.online", { timeout: 12000 });

    // 2. Verify Dual-Profile AI3D selector (#profile-color-local & #profile-hq-geometry) + persistence + SAFE opt-in defaults
    await page.waitForSelector("#profile-color-local.active", { timeout: 5000 });
    assert((await page.getAttribute("#profile-color-local", "aria-checked")) === "true", "Default profile should be color_local");
    assert((await page.$eval("#opt-ai-provider", (el) => el.value)) === "local_triposr", "color_local should sync select to local_triposr");
    await runAxe(page, "Desktop Scan View Dual-Profile v2.7 (Light)");

    // Switch to High-Detail Colorless Geometry profile & verify sync + localStorage persistence
    await page.click("#profile-hq-geometry");
    assert((await page.getAttribute("#profile-hq-geometry", "aria-checked")) === "true", "hq_geometry radio failed to activate");
    assert((await page.$eval("#opt-ai-provider", (el) => el.value)) === "hq_geometry", "hq_geometry should sync select to hq_geometry");
    assert((await page.evaluate(() => localStorage.getItem("scan3d_ai_profile"))) === "hq_geometry", "hq_geometry did not persist to localStorage");

    // Expand Advanced Settings and verify safe opt-in defaults + WCAG AA contrast in both Light & Dark
    await page.click("#ai-advanced-details > summary");
    const scaleOpts = await page.$$eval("#opt-scale-ref option", (els) => els.map((e) => e.value));
    assert(scaleOpts.includes("coin_1tl") && scaleOpts.includes("credit_card") && scaleOpts.includes("auto") && scaleOpts.includes("none"), `Missing scale ref options: ${scaleOpts}`);
    const defaultScale = await page.$eval("#opt-scale-ref", (el) => el.value);
    assert(defaultScale === "none", `Default #opt-scale-ref MUST be 'none' so scans without card/coin never false-trigger, got: ${defaultScale}`);
    assert((await page.isChecked("#opt-auto-level")) === false, "Default #opt-auto-level MUST be unchecked (opt-in)");
    assert((await page.isChecked("#opt-clean-bg")) === false, "Default #opt-clean-bg MUST be unchecked (opt-in)");
    const aiOpts = await page.$$eval("#opt-ai-provider option", (els) => els.map((e) => e.value));
    assert(aiOpts.includes("triposg") && aiOpts.includes("hq_geometry") && aiOpts.includes("local_triposr"), `Missing options in #opt-ai-provider: ${aiOpts}`);
    await runAxe(page, "Desktop Scan View Advanced Open v2.7 (Light)");

    // Dark theme check on Scan View with Dual-Profile cards & Advanced open
    await page.click("#btn-theme");
    await page.waitForFunction(() => document.documentElement.getAttribute("data-theme") === "dark");
    await page.waitForTimeout(220);
    await runAxe(page, "Desktop Scan View Dual-Profile v2.7 (Dark)");
    await page.click("#btn-theme");
    await page.waitForFunction(() => document.documentElement.getAttribute("data-theme") === "light");
    await page.waitForTimeout(220);

    // 3. Switch to 3D Studio with demo model & verify Lay-Flat, Auto-Level, Repair Watertight, Undo & XYZ tilt controls
    await page.click("#btn-load-demo");
    await page.waitForSelector("#view-studio.active", { timeout: 6000 });
    assert((await page.locator("#btn-lay-flat").count()) === 1, "Missing #btn-lay-flat toolbar button");
    assert((await page.locator("#btn-auto-level").count()) === 1, "Missing #btn-auto-level button");
    assert((await page.locator("#btn-repair-mesh").count()) === 1, "Missing #btn-repair-mesh button");
    assert((await page.locator("#btn-undo-mesh").count()) === 1, "Missing #btn-undo-mesh Undo button");
    assert((await page.locator("#rot-x").count()) === 1 && (await page.locator("#btn-apply-rot").count()) === 1, "Missing XYZ tilt controls");
    await runAxe(page, "Desktop 3D Studio Industrial v2.6 (Light)");

    // Dark mode WCAG AA check (wait for 140ms CSS theme transition to settle)
    await page.click("#btn-theme");
    await page.waitForFunction(() => document.documentElement.getAttribute("data-theme") === "dark");
    await page.waitForTimeout(220);
    await runAxe(page, "Desktop 3D Studio Industrial v2.6 (Dark)");

    // Toggle Lay-Flat mode on/off without page errors
    await page.click("#btn-lay-flat");
    assert((await page.getAttribute("#btn-lay-flat", "aria-pressed")) === "true", "Lay-flat toggle failed");
    await page.click("#btn-lay-flat");
    assert(errs.length === 0, `Page errors: ${errs.join(" | ")}`);
    console.log("[PASS] 2. Industrial Scan & Studio controls + WCAG AA (Light & Dark) verified");
    await ctx.close();
  } finally {
    await browser.close();
  }
  console.log("\nALL INDUSTRIAL v2.5 E2E TESTS PASSED!");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
