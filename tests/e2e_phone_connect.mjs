/**
 * Scan3D Phone Auto-Discovery, Live HTTPS Tunnel Cross-Origin CORS,
 * Stale-Cache Self-Healing & QR Pairing E2E Regression Suite.
 */
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("/e2e/node_modules/playwright-core");

const DOCS_DIR = process.env.DOCS_DIR || "/scan3d/docs";
const LOCAL_API = process.env.LOCAL_API || "http://127.0.0.1:8100";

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

/**
 * Fulfill https://meucak.github.io/scan3d/* from local /scan3d/docs so we test
 * our EXACT new frontend running under the REAL https://meucak.github.io origin
 * talking cross-origin to the REAL GitHub Gist beacon & REAL live HTTPS tunnel!
 */
async function mountLocalPagesRoute(context) {
  await context.route("https://meucak.github.io/scan3d/**", async (route) => {
    const u = new URL(route.request().url());
    let rel = u.pathname.replace(/^\/scan3d\/?/, "");
    if (!rel) rel = "index.html";
    const full = path.join(DOCS_DIR, rel);
    if (fs.existsSync(full) && fs.statSync(full).isFile()) {
      const ext = path.extname(full);
      await route.fulfill({
        status: 200,
        contentType: MIME[ext] || "application/octet-stream",
        body: fs.readFileSync(full),
      });
    } else {
      await route.fulfill({ status: 404, body: "Not Found" });
    }
  });
}

async function main() {
  const health = await (await fetch(`${LOCAL_API}/api/health`)).json();
  assert(health.ok && health.tunnel_ready && health.beacon_synced, `Backend not synced: ${JSON.stringify(health)}`);
  const liveTunnel = health.tunnel_url;
  console.log(`[INFO] Live verified HTTPS tunnel: ${liveTunnel} (provider=${health.tunnel_provider})`);

  const browser = await chromium.launch({
    executablePath: "/usr/bin/chromium",
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });

  try {
    // 1. Fresh mobile phone opens https://meucak.github.io/scan3d/ with ZERO prior setup
    {
      const ctx = await browser.newContext({
        viewport: { width: 390, height: 844 },
        hasTouch: true,
        isMobile: true,
      });
      await mountLocalPagesRoute(ctx);
      const page = await ctx.newPage();
      const errs = [];
      page.on("pageerror", (e) => errs.push(e.message));
      page.on("console", (m) => { if (m.type() === "error") errs.push(m.text()); });

      await page.goto("https://meucak.github.io/scan3d/", { waitUntil: "domcontentloaded" });
      await page.waitForSelector("#backend-pill.online", { timeout: 15000 });
      const pillText = (await page.textContent("#backend-pill-text")).trim();
      const savedBase = await page.evaluate(() => localStorage.getItem("scan3d_api_base"));
      assert(savedBase === liveTunnel, `Expected savedBase=${liveTunnel}, got ${savedBase}`);
      assert(pillText.includes("Kasa"), `Unexpected pill text: ${pillText}`);
      assert(errs.length === 0, `Fresh phone console errors: ${errs.join(" | ")}`);
      console.log(`[PASS] Case 1 — Fresh Phone on https://meucak.github.io/scan3d/ auto-discovered & connected: "${pillText}" -> ${savedBase}`);
      await ctx.close();
    }

    // 2. Returning phone with a DEAD old trycloudflare URL cached in localStorage -> auto-heals via Gist beacon!
    {
      const ctx = await browser.newContext({
        viewport: { width: 390, height: 844 },
        hasTouch: true,
        isMobile: true,
      });
      await mountLocalPagesRoute(ctx);
      await ctx.route("https://dead-expired-tunnel-test.trycloudflare.com/**", (route) => route.abort("failed"));
      const page = await ctx.newPage();
      await page.addInitScript(() => {
        localStorage.setItem("scan3d_api_base", "https://dead-expired-tunnel-test.trycloudflare.com");
      });

      await page.goto("https://meucak.github.io/scan3d/", { waitUntil: "domcontentloaded" });
      await page.waitForSelector("#backend-pill.online", { timeout: 15000 });
      const healedBase = await page.evaluate(() => localStorage.getItem("scan3d_api_base"));
      assert(healedBase === liveTunnel, `Stale tunnel NOT healed! got=${healedBase}`);
      console.log(`[PASS] Case 2 — Stale dead cached tunnel self-healed to live tunnel: ${healedBase}`);
      await ctx.close();
    }

    // 3. QR Code Pairing URL (?server=<liveTunnel>) -> connects immediately & cleans URL query string
    {
      const ctx = await browser.newContext({
        viewport: { width: 390, height: 844 },
        hasTouch: true,
        isMobile: true,
      });
      await mountLocalPagesRoute(ctx);
      const page = await ctx.newPage();
      await page.goto(`https://meucak.github.io/scan3d/?server=${encodeURIComponent(liveTunnel)}`, { waitUntil: "domcontentloaded" });
      await page.waitForSelector("#backend-pill.online", { timeout: 12000 });
      const currentHref = page.url();
      assert(!currentHref.includes("?server="), `URL was not cleaned after QR pairing: ${currentHref}`);
      // Open pairing modal and confirm QR SVG is rendered with clean pair URL
      await page.click("#btn-pair-phone");
      await page.waitForSelector("#qr-container svg", { timeout: 5000 });
      const pairVal = await page.inputValue("#pair-url-input");
      assert(pairVal.includes(liveTunnel), `Pair modal URL missing live tunnel: ${pairVal}`);
      console.log(`[PASS] Case 3 — QR Pairing connected, sanitized URL (${currentHref}), rendered modal QR (${pairVal})`);
      await ctx.close();
    }

    // 4. Stale cached trycloudflare.com PWA tab -> self-heals via beacon even when IS_GITHUB_PAGES is false!
    {
      const ctx = await browser.newContext({
        viewport: { width: 390, height: 844 },
        hasTouch: true,
        isMobile: true,
      });
      await ctx.route("https://old-cached-pwa.trycloudflare.com/**", async (route) => {
        const u = new URL(route.request().url());
        if (u.pathname.startsWith("/api/")) {
          await route.abort("failed");
          return;
        }
        let rel = u.pathname.replace(/^\//, "") || "index.html";
        const full = path.join(DOCS_DIR, rel);
        if (fs.existsSync(full) && fs.statSync(full).isFile()) {
          const ext = path.extname(full);
          await route.fulfill({
            status: 200,
            contentType: MIME[ext] || "application/octet-stream",
            body: fs.readFileSync(full),
          });
        } else {
          await route.fulfill({ status: 404, body: "Not Found" });
        }
      });
      const page = await ctx.newPage();
      await page.goto("https://old-cached-pwa.trycloudflare.com/", { waitUntil: "domcontentloaded" });
      await page.waitForSelector("#backend-pill.online", { timeout: 15000 });
      const healedBase = await page.evaluate(() => localStorage.getItem("scan3d_api_base"));
      assert(healedBase === liveTunnel, `Stale cached tunnel PWA did not self-heal: ${healedBase}`);
      console.log(`[PASS] Case 4 — Stale cached *.trycloudflare.com PWA tab self-healed to: ${healedBase}`);
      await ctx.close();
    }

    console.log("\nALL 4 PHONE AUTO-DISCOVERY & CROSS-ORIGIN E2E TESTS PASSED!");
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
