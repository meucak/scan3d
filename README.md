# Scan3D — Metric Phone-Camera 3D Scanner Studio

Telefon kameranızla gerçek, **su geçirmez (watertight)** ve 3D baskıya hazır 3D taramalar üreten; **STL**, **3MF** (renkli), **OBJ**, **PLY** ve **GLB** formatlarında çıktı veren ultra optimize 3D tarayıcı stüdyosu.

## Özellikler

### 3 Gerçek 3D Rekonstrüksiyon Motoru
1. **Anlık 3D (AI Derinlik V2 — Mat Gerekmez, ~0.5–2 sn):**
   - `Depth Anything V2 Small (Quantized ONNX)` sinir ağı ile tek telefon fotoğrafından kenar koruyucu derinlik tahmini, otomatik ön plan ayrıştırma ve matematiksel olarak **%100 su geçirmez (0 açık kenar)** katı 3D model sentezi (`Düz Taban` veya `Simetrik Çift Yüz 3D`).
2. **360° Serbest Tur (SIFT SfM + Sparse Bundle Adjustment + Depth-TSDF Füzyonu):**
   - Nesne etrafında telefonla 360° dönülerek çekilen 8–24 kareden OpenCV SIFT + USAC_MAGSAC Essential Matrix + PnP + SciPy Seyrek Bundle Adjustment ile kamera pozları çözülür; her karenin derinlik haritası SfM noktalarına hizalanarak vektörize 3D TSDF hacminde birleştirilir ve Marching Cubes ile renkli kapalı 3D ağ çıkarılır.
3. **Metrik Döner Tabla / Kalibrasyon Matı (ArUco ±1 mm Gerçek Ölçek):**
   - Dahili 1:1 ölçekli A4 **12× ArUco 4×4 kalibrasyon matı** (`Scan3D_Metrik_Mat_A4_1to1.svg`) üzerinde 6-DoF milimetrik kamera pozu çözümü ve 3 aşamalı seyrek oktree Visual Hull oyma. Parlak, düz beyaz veya dokusuz parçalarda bile çalışır.

### 3D Stüdyo, Optimizasyon & Dışa Aktarma
- **5 Endüstri Standardı Format:** Binary `.stl`, renkli ISO `.3mf`, `.obj`, binary `.ply` ve `.glb` (glTF 2.0).
- **Aşırı Optimize Sıfır Bağımlılıklı Görüntüleyici:** WebGL2 + Yazılım Canvas 2D yedekli, boşta `%0.0` CPU/GPU on-demand çizim, SNORM16 normaller, 4096-üçgen frustum budama, 4 stüdyo materyali (Gerçek Renk, Stüdyo Kil, Alüminyum, Normal), gerçek zamanlı Z kesit düzlemi ve **2 noktalı kumpas kalibrasyonu**.
- **HTTPS Telefon Eşleştirme:** Docker Compose içinde `cloudflare/cloudflared` tüneli + çevrimdışı SVG QR kodu ile Android/iOS tarayıcılarında ek kurulum olmadan doğrudan canlı arka kamera (`getUserMedia`) erişimi.
- **7/24 Çevrimdışı PWA:** `docs/` klasörü GitHub Pages üzerinde sunucusuz Web Worker motoruyla bağımsız olarak da çalışır.

## Kurulum ve Çalıştırma (Docker)

```bash
git clone https://github.com/meucak/scan3d.git
cd scan3d

# Depth Anything V2 Small (25 MB) quantized ONNX modelini indir
mkdir -p models
curl -fL -o models/depth_anything_v2_small_q.onnx \
  "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx"

# Docker + HTTPS Cloudflare Quick Tunnel servisini başlat
docker compose up -d --build
```

- **Yerel Arayüz:** `http://127.0.0.1:8100`
- **Telefon (HTTPS QR):** Sağ üstteki **Telefonu Bağla** butonuna tıklayıp QR kodu telefon kamerasıyla okutun.
- **CLI Kısayolu:** `scan3d` (`scan3d urls`, `scan3d status`, `scan3d logs`, `scan3d restart`)
- **7/24 Web / PWA:** `https://meucak.github.io/scan3d/`

## Doğrulama ve Testler

- `tests/test_engines.py`: Sentetik pin-hole kamera ground-truth ArUco mat testi (50×50×42 mm silindir), canlı ONNX Depth Anything V2 testi, 10 açılı 360° SIFT+TSDF testi ve 6 ihracat formatının ikili/XML doğrulaması.
- `tests/e2e_verify.mjs`: Masaüstü (1440×900), Tablet (820×1180) ve Mobil Telefon (390×844) Chromium E2E, canlı sunucu tarama + 5 format indirme, güvenlik başlıkları ve `axe-core` WCAG AA (0 ihlal) testi.
