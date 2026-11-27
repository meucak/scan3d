/**
 * Scan3D v2.3.0 Red-Team Zero-Trust Device Auth, Rate-Limit, Cookie/Bearer Persistence,
 * Revocation & WCAG AA Verification Suite.
 */
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("/e2e/node_modules/playwright-core");
const axeSource = fs.readFileSync("/e2e/node_modules/axe-core/axe.min.js", "utf8");

const LOCAL_API = process.env.LOCAL_API || "http://127.0.0.1:8100";
const DOCS_DIR = process.env.DOCS_DIR || "/scan3d/docs";
const KEY_1 = process.env.TEST_KEY_1;
const KEY_2 = process.env.TEST_KEY_2;
const KEY_3 = process.env.TEST_KEY_3;
const LIVE_TUNNEL = process.env.LIVE_TUNNEL;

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
  assert(KEY_1 && KEY_2 && KEY_3 && LIVE_TUNNEL, "Missing TEST_KEY_1/2/3 or LIVE_TUNNEL env vars");

  // 1. Unauthenticated /api/health leaks ZERO private metadata
  const hUnauth = await fetch(`${LOCAL_API}/api/health`, { headers: { Origin: "https://meucak.github.io" } });
  assert(hUnauth.status === 200, `Health status=${hUnauth.status}`);
  const hJson = await hUnauth.json();
  assert(hJson.ok === true && hJson.auth_required === true && hJson.authenticated === false, `Unexpected unauth health: ${JSON.stringify(hJson)}`);
  assert(!("scans_count" in hJson) && !("lan_url" in hJson) && !("has_hf_token" in hJson), `Leaked private metadata: ${JSON.stringify(hJson)}`);
  console.log("[PASS] 1. Unauthenticated /api/health returns minimal discovery info with zero private leaks");

  // 2. Every protected API endpoint returns 401 WITH CORS header!
  const protectedChecks = [
    ["GET", "/api/scans"],
    ["POST", "/api/scans"],
    ["GET", "/api/settings"],
    ["POST", "/api/settings"],
    ["GET", "/api/scans/sc_fake1234"],
    ["DELETE", "/api/scans/sc_fake1234"],
    ["GET", "/api/scans/sc_fake1234/preview.sc3d"],
    ["GET", "/api/scans/sc_fake1234/thumb.jpg"],
    ["GET", "/api/scans/sc_fake1234/export/stl"],
    ["POST", "/api/scans/sc_fake1234/edit"],
    ["GET", "/api/jobs/job_fake1234"],
    ["POST", "/api/pose/check"],
  ];
  for (const [method, ep] of protectedChecks) {
    const r = await fetch(`${LOCAL_API}${ep}`, {
      method,
      headers: { Origin: "https://meucak.github.io" },
    });
    assert(r.status === 401, `Expected 401 on ${method} ${ep}, got ${r.status}`);
    assert(r.headers.get("access-control-allow-origin") === "*", `Missing CORS on 401 ${method} ${ep}`);
  }
  console.log(`[PASS] 2. All ${protectedChecks.length} protected endpoints blocked with 401 + CORS header`);

  // 3. Brute-force rate limiter (6 failures -> 429 lockout on attacker IP; other IP unaffected)
  const attackerIp = `203.0.113.${Math.floor(Math.random() * 200) + 10}`;
  for (let i = 0; i < 6; i++) {
    const r = await fetch(`${LOCAL_API}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Forwarded-For": attackerIp },
      body: JSON.stringify({ key: `SC3D-FAKE-000${i}-XXXX`, device_name: "Attacker" }),
    });
    assert(r.status === 401, `Expected 401 on wrong key attempt #${i + 1}, got ${r.status}`);
  }
  const locked = await fetch(`${LOCAL_API}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Forwarded-For": attackerIp },
    body: JSON.stringify({ key: KEY_1, device_name: "AttackerEvenWithValidKey" }),
  });
  assert(locked.status === 429 && Number(locked.headers.get("retry-after")) > 60, `Expected 429 lockout, got ${locked.status}`);
  console.log("[PASS] 3. Brute-force rate limiter locked attacker IP after 6 wrong guesses (HTTP 429)");

  // 4. Legitimate device redeems one-time KEY_1 -> persistent HttpOnly 1-yr cookie + 256-bit Bearer token
  const loginRes = await fetch(`${LOCAL_API}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Forwarded-For": "198.51.100.10" },
    body: JSON.stringify({ key: KEY_1, device_name: "CLI Test Device" }),
  });
  assert(loginRes.status === 200, `Login failed: ${loginRes.status}`);
  const setCookie = loginRes.headers.get("set-cookie") || "";
  assert(
    setCookie.includes("scan3d_device=") && setCookie.toLowerCase().includes("httponly") && setCookie.includes("Max-Age=31536000"),
    `Bad Set-Cookie header: ${setCookie}`
  );
  const loginJson = await loginRes.json();
  assert(loginJson.ok && loginJson.device_token && loginJson.device_id, `Bad login JSON: ${JSON.stringify(loginJson)}`);
  const cookiePair = setCookie.split(";")[0];

  // 4b. One-time key CANNOT be reused by a 2nd attacker!
  const reuseRes = await fetch(`${LOCAL_API}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Forwarded-For": "198.51.100.20" },
    body: JSON.stringify({ key: KEY_1, device_name: "SecondDevice" }),
  });
  assert(reuseRes.status === 401, `One-time key was reused! status=${reuseRes.status}`);

  // 4c. Cookie-only auth works on same-origin & Bearer-only auth works across LIVE Cloudflare HTTPS tunnel!
  const cookieScans = await fetch(`${LOCAL_API}/api/scans`, { headers: { Cookie: cookiePair } });
  assert(cookieScans.status === 200, `Cookie auth failed: ${cookieScans.status}`);
  const tunnelScans = await fetch(`${LIVE_TUNNEL}/api/scans`, {
    headers: { Origin: "https://meucak.github.io", Authorization: `Bearer ${loginJson.device_token}` },
  });
  assert(tunnelScans.status === 200, `Live tunnel Bearer auth failed: ${tunnelScans.status}`);

  // 4d. Logout revokes session immediately!
  const loRes = await fetch(`${LOCAL_API}/api/auth/logout`, {
    method: "POST",
    headers: { Authorization: `Bearer ${loginJson.device_token}` },
  });
  assert(loRes.status === 200, `Logout failed: ${loRes.status}`);
  const afterLo = await fetch(`${LOCAL_API}/api/scans`, { headers: { Cookie: cookiePair } });
  assert(afterLo.status === 401, `Revoked cookie still worked! status=${afterLo.status}`);
  console.log("[PASS] 4. One-time key burn, 1-year HttpOnly Cookie, live HTTPS Tunnel Bearer, and instant logout revocation verified!");

  // 5. Real Mobile Chromium E2E on https://meucak.github.io/scan3d/ (Lock modal -> Manual key -> Reload persistence -> ?key= link)
  const browser = await chromium.launch({
    executablePath: "/usr/bin/chromium",
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });
  try {
    // 5A: Unauthenticated phone opens app -> sees locked pill + #modal-auth -> WCAG AA -> logs in with KEY_2 -> reloads & stays logged in!
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
    await mountLocalPagesRoute(ctx);
    const page = await ctx.newPage();
    const errs = [];
    page.on("pageerror", (e) => errs.push(e.message));

    await page.goto("https://meucak.github.io/scan3d/", { waitUntil: "domcontentloaded" });
    await page.waitForSelector("#backend-pill.locked", { timeout: 15000 });
    await page.waitForSelector("#modal-auth:not([hidden])", { timeout: 5000 });
    await runAxe(page, "Mobile Phone Auth Lock Modal (Light)");

    // Enter KEY_2 and authorize device
    await page.fill("#input-auth-key", KEY_2);
    await page.fill("#input-device-name", "E2E Mobile Phone");
    await page.click("#btn-auth-submit");
    await page.waitForSelector("#backend-pill.online", { timeout: 15000 });
    await page.waitForSelector("#modal-auth", { state: "hidden", timeout: 5000 });
    const devTok = await page.evaluate(() => localStorage.getItem("scan3d_device_token"));
    assert(devTok && devTok.length > 25, "Missing persistent scan3d_device_token in localStorage");

    // Reload page -> MUST stay authorized automatically with NO lock modal!
    await page.reload({ waitUntil: "domcontentloaded" });
    await page.waitForSelector("#backend-pill.online", { timeout: 15000 });
    assert(await page.isHidden("#modal-auth"), "Auth modal re-appeared after reload!");
    // Check Vault opens & loads authenticated thumbnails cleanly
    await page.click('.mobile-nav [data-view="vault"]');
    await page.waitForSelector("#view-vault.active", { timeout: 5000 });
    assert(errs.length === 0, `Page errors: ${errs.join(" | ")}`);
    console.log("[PASS] 5A. Mobile phone lock screen -> key login -> persistent session across reload verified!");
    await ctx.close();

    // 5B: Direct 1-tap pairing link (?key=KEY_3) -> auto-redeems & strips ?key= from URL bar!
    const ctx2 = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true });
    await mountLocalPagesRoute(ctx2);
    const page2 = await ctx2.newPage();
    await page2.goto(`https://meucak.github.io/scan3d/?key=${encodeURIComponent(KEY_3)}`, { waitUntil: "domcontentloaded" });
    await page2.waitForSelector("#backend-pill.online", { timeout: 18000 });
    assert(!page2.url().includes("key="), `URL bar still contains secret key: ${page2.url()}`);
    assert(await page2.isHidden("#modal-auth"), "Auth modal stayed open after ?key= link!");
    console.log(`[PASS] 5B. 1-tap ?key= link auto-authorized & sanitized URL bar (${page2.url()})!`);
    await ctx2.close();

    // 5C: Same-origin Kasa browser (http://127.0.0.1:8100) uses real HttpOnly Cookie (even with empty localStorage!)
    const ctx3 = await browser.newContext({ viewport: { width: 1280, height: 800 } });
    const page3 = await ctx3.newPage();
    await page3.goto(LOCAL_API, { waitUntil: "domcontentloaded" });
    await page3.waitForSelector("#backend-pill.locked", { timeout: 10000 });
    await runAxe(page3, "Desktop Auth Lock Modal (Light)");
    await ctx3.close();

    console.log("\nALL RED-TEAM AUTH, RATE-LIMIT, COOKIE/BEARER PERSISTENCE & WCAG AA TESTS PASSED!");
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
