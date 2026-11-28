/**
 * Scan3D v2.4.0 TDD Regression Suite:
 * 1. Persistent inline auth banner stays visible even after closing #modal-auth (never "girecek yer yok")
 * 2. Direct key input directly inside Phone/Settings (#modal-pair) works end-to-end
 * 3. Long 24-char Kasa key & QR ?key= link auto-redeem cleanly
 * 4. Cache-Control: no-cache headers, cache-busted assets, version-guard & tunnel SW suppression
 * 5. WCAG AA (axe-core 0 violations) in Light & Dark modes with auth banner visible
 */
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("/e2e/node_modules/playwright-core");
const axeSource = fs.readFileSync("/e2e/node_modules/axe-core/axe.min.js", "utf8");

const LOCAL_API = process.env.LOCAL_API || "http://127.0.0.1:8100";
const DOCS_DIR = process.env.DOCS_DIR || "/scan3d/docs";
const KEY_BANNER = process.env.TEST_KEY_BANNER;
const KEY_SETTINGS = process.env.TEST_KEY_SETTINGS;
const KEY_QR = process.env.TEST_KEY_QR;

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".webmanifest": "application/manifest+json",
  ".json": "application/json",
};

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

async function mountLocalPagesRoute(context) {
  await context.route("https://meucak.github.io/scan3d/**", async (route) => {
    const u = new URL(route.request().url());
    let rel = u.pathname.replace(/^\/scan3d\/?/, "") || "index.html";
    const full = path.join(DOCS_DIR, rel);
    if (fs.existsSync(full) && fs.statSync(full).isFile()) {
      await route.fulfill({
        status: 200,
        contentType: MIME[path.extname(full)] || "application/octet-stream",
        body: fs.readFileSync(full),
      });
    } else {
      await route.fulfill({ status: 404, body: "Not Found" });
    }
  });
}

async function main() {
  assert(KEY_BANNER && KEY_SETTINGS && KEY_QR, "Missing TEST_KEY_BANNER / TEST_KEY_SETTINGS / TEST_KEY_QR");

  // 1. Backend Cache-Control headers & 401 guidance + server_version
  const idxRes = await fetch(`${LOCAL_API}/`);
  assert(idxRes.status === 200, `GET / status=${idxRes.status}`);
  const idxCC = (idxRes.headers.get("cache-control") || "").toLowerCase();
  assert(idxCC.includes("no-cache"), `GET / missing Cache-Control: no-cache (got: ${idxCC})`);
  const idxHtml = await idxRes.text();
  assert(/styles\.css\?v=\d+\.\d+\.\d+/.test(idxHtml), "index.html missing cache-busted styles.css?v=...");
  assert(/js\/app\.js\?v=\d+\.\d+\.\d+/.test(idxHtml), "index.html missing cache-busted js/app.js?v=...");

  const swRes = await fetch(`${LOCAL_API}/sw.js`);
  const swCC = (swRes.headers.get("cache-control") || "").toLowerCase();
  assert(swCC.includes("no-cache"), `GET /sw.js missing Cache-Control: no-cache (got: ${swCC})`);

  const unauthRes = await fetch(`${LOCAL_API}/api/scans`);
  assert(unauthRes.status === 401, `Expected 401 on /api/scans, got ${unauthRes.status}`);
  const unauthBody = await unauthRes.json();
  assert(Boolean(unauthBody.server_version), `401 body missing server_version: ${JSON.stringify(unauthBody)}`);
  assert(
    /QR|yenileyin/i.test(unauthBody.detail || ""),
    `401 detail should guide user on QR / refresh if input hidden: ${unauthBody.detail}`
  );
  console.log("[PASS] 1. Backend Cache-Control: no-cache, cache-busted index.html & helpful 401 verified");

  const browser = await chromium.launch({
    executablePath: "/usr/bin/chromium",
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });

  try {
    // 2. Mobile flow: Close modal-auth -> persistent #auth-banner MUST stay visible with direct input!
    const ctx1 = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
    await mountLocalPagesRoute(ctx1);
    const page1 = await ctx1.newPage();
    const errs1 = [];
    page1.on("pageerror", (e) => errs1.push(e.message));

    await page1.goto("https://meucak.github.io/scan3d/", { waitUntil: "domcontentloaded" });
    await page1.waitForSelector("#backend-pill.locked", { timeout: 15000 });
    await page1.waitForSelector("#modal-auth:not([hidden])", { timeout: 5000 });

    // Close the modal (simulating user dismissing it)
    await page1.click('#modal-auth [data-close="modal-auth"]');
    await page1.waitForSelector("#modal-auth", { state: "hidden", timeout: 3000 });

    // Persistent top banner with inline key input MUST be visible!
    await page1.waitForSelector("#auth-banner:not([hidden])", { timeout: 3000 });
    await page1.waitForSelector("#input-banner-auth-key", { state: "visible", timeout: 3000 });
    await runAxe(page1, "Mobile Locked Banner (Light)");

    // Switch to dark theme and verify WCAG AA contrast too
    await page1.click("#btn-theme");
    await runAxe(page1, "Mobile Locked Banner (Dark)");

    // Authorize directly from the inline banner using the long 24-char Kasa key
    await page1.fill("#input-banner-auth-key", KEY_BANNER);
    await page1.click("#btn-banner-auth-submit");
    await page1.waitForSelector("#backend-pill.online", { timeout: 15000 });
    await page1.waitForSelector("#auth-banner", { state: "hidden", timeout: 5000 });
    assert(errs1.length === 0, `Page1 errors: ${errs1.join(" | ")}`);
    console.log("[PASS] 2. Persistent #auth-banner stays visible after closing modal & authorizes cleanly (WCAG AA Light+Dark)");
    await ctx1.close();

    // 3. Settings modal flow: User opens Phone/Settings -> direct key input is IMMEDIATELY visible (no hidden button!)
    const ctx2 = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
    await mountLocalPagesRoute(ctx2);
    const page2 = await ctx2.newPage();
    const errs2 = [];
    page2.on("pageerror", (e) => errs2.push(e.message));

    await page2.goto("https://meucak.github.io/scan3d/", { waitUntil: "domcontentloaded" });
    await page2.waitForSelector("#modal-auth:not([hidden])", { timeout: 15000 });
    await page2.click('#modal-auth [data-close="modal-auth"]');
    await page2.click("#btn-pair-phone");
    await page2.waitForSelector("#modal-pair:not([hidden])", { timeout: 3000 });
    await page2.waitForSelector("#input-pair-auth-key", { state: "visible", timeout: 3000 });
    await runAxe(page2, "Mobile Settings Modal With Inline Key Input");

    await page2.fill("#input-pair-auth-key", KEY_SETTINGS);
    await page2.click("#btn-pair-auth-submit");
    await page2.waitForSelector("#backend-pill.online", { timeout: 15000 });
    await page2.waitForSelector("#auth-banner", { state: "hidden", timeout: 5000 });
    await page2.waitForSelector("#btn-auth-logout:not([hidden])", { timeout: 5000 });
    assert(errs2.length === 0, `Page2 errors: ${errs2.join(" | ")}`);
    console.log("[PASS] 3. Direct inline key input inside Phone/Settings modal authorizes cleanly");
    await ctx2.close();

    // 4. QR link flow: https://meucak.github.io/scan3d/?key=<LONG_KEY>&v=2.4.0 auto-authorizes & strips params
    const ctx3 = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
    await mountLocalPagesRoute(ctx3);
    const page3 = await ctx3.newPage();
    await page3.goto(`https://meucak.github.io/scan3d/?key=${encodeURIComponent(KEY_QR)}&v=2.4.0`, {
      waitUntil: "domcontentloaded",
    });
    await page3.waitForSelector("#backend-pill.online", { timeout: 18000 });
    assert(!page3.url().includes("key="), `URL still exposes key: ${page3.url()}`);
    assert(await page3.isHidden("#auth-banner"), "Auth banner still visible after QR link login!");
    assert(await page3.isHidden("#modal-auth"), "Auth modal still visible after QR link login!");
    console.log("[PASS] 4. Long-key QR link (?key=...&v=...) auto-authorizes & sanitizes URL bar");
    await ctx3.close();

    console.log("\nALL AUTH UX, INLINE KEY INPUT, CACHE & QR REGRESSION TESTS PASSED!");
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
