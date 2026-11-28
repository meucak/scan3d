const CACHE = "scan3d-v2.4.0";
const VER = "2.4.0";
const ASSETS = [
  "./",
  "./index.html",
  `./styles.css?v=${VER}`,
  "./manifest.webmanifest",
  "./icons/icon.svg",
  `./js/app.js?v=${VER}`,
  `./js/camera.js?v=${VER}`,
  `./js/engine3d.js?v=${VER}`,
  `./js/mesh_worker.js?v=${VER}`,
  `./js/i18n.js?v=${VER}`,
  `./js/qr.js?v=${VER}`,
];

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches
      .open(CACHE)
      .then((c) => c.addAll(ASSETS.map((u) => new Request(u, { cache: "no-cache" }))))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches
      .keys()
      .then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  // Never intercept cross-origin API/beacon requests or non-GET requests
  if (url.origin !== self.location.origin || url.pathname.startsWith("/api/") || e.request.method !== "GET") return;
  const isNavOrCode =
    e.request.mode === "navigate" ||
    /\.(?:html|js|css|webmanifest)$/.test(url.pathname) ||
    url.pathname.endsWith("/");
  e.respondWith(
    fetch(isNavOrCode ? new Request(e.request, { cache: "no-cache" }) : e.request)
      .then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put(e.request, copy));
        }
        return res;
      })
      .catch(() => caches.match(e.request))
  );
});
