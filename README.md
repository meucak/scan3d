# Scan3D v2.5 — Industrial AI 3D, Metric 1 TL / Credit Card Scaling & COLMAP+OpenMVS Studio

Telefon kameranızdan gerçek, **tam 360°**, **su geçirmez (watertight)** ve 3D baskıya hazır 3D taramalar üreten; **Binary STL**, renkli **ISO 3MF**, **OBJ**, **PLY** ve **PBR Dokulu GLB** çıktıları veren açık kaynak endüstriyel 3D tarayıcı stüdyosu.

## Endüstriyel Metroloji, Renk/PBR & Güvenlik Yenilikleri (v2.5)
- **Otomatik 1 TL (`26.15 mm`) & ISO Kredi Kartı (`85.60 × 53.98 mm`) Metrik Ölçekleme:** Nesnenin yanına 1 TL madeni para (bi-metal halka/göbek imzası + perspektif elips uydurma) veya standart banka/kimlik kartı (4 köşe projektif homografi + lokal afin Jacobian ekstrapolasyon koruması) bıraktığınızda gerçek milimetre boyutu otomatik hesaplanır; referans nesne 3D rekonstrüksiyona girmeden sahneden temizlenip çıkan mesh 1:1 ölçeklenir (`POST /api/scale/detect`).
- **Sıfır Yamukluk & Baskıya Hazır Geometri:** Alan-ağırlıklı yüzey normali kümeleme + 24 kardinal eksen **Auto-Level** doğrultma, Stüdyo'da tıklanan düz yüzeyi `Z=0` tablasına oturtan **Yüzeye Oturt (Lay-Flat)**, **X/Y/Z ±0.5° hassas açı düzeltme**, **Non-Manifold / Watertight onarım** (fin budama + garantili manifold voxel remesh) ve kamerada **canlı jiroskop eğim HUD'ı**.
- **PBR-Öncelikli Canlı HF GPU Havuzu + Çoklu Açı Renk Projeksiyonu + Parlak Zemin Koruması:** `VAST-AI/TripoSG` dahil **6 canlı HF ZeroGPU Space** (`GET /api/cloud/status`) + `240s` PBR zaman aşımı + renksiz/şekil-odaklı ağlarda fotoğraflardan Z-buffer kontrollü çoklu açı renk projeksiyonu + **BRIA RMBG-1.4 (1024px)** ile parlak masa yansıması temizleme.
- **Kasa Anahtarlı Cihaz Yetkilendirme + Terminal QR (Zero-Trust):** Tüm `/api/*` uçları kilitlidir (`401`). `scan3d key [etiket]` komutu 120-bit uzun `SC3D-...` anahtarı + ISO/IEC 18004 **Terminal QR kodu** üretir; kilitliyken ana ekranda kalıcı üst şerit ve Ayarlar'da doğrudan anahtar kutusu her zaman görünürdür; `Cache-Control: no-cache`, sürüm etiketli assetler ve döngü korumalı SW tazeleme eski PWA önbellek tuzağını engeller.
- **Otomatik Canlı Keşif (Live Gist Beacon):** Telefonunuzdan `https://meucak.github.io/scan3d/` adresini açtığınızda uygulama, Kasa'nın güncel HTTPS tünel adresini otomatik bulur, eski/ölü önbellekli adresleri kendi kendine onarır ve anında bağlanır.
- **Çift Sağlayıcılı Kendi Kendini Onaran HTTPS Tüneli:** Birincil Cloudflare HTTP/2 (`cloudflared`) + üstel geri çekilmeli otomatik `localhost.run` SSH yedeği ve ayrık Docker köprü ağı sayesinde Kasa servisi yeniden başlasa dahi mobil bağlantı kopmaz.
- **Düzeltilmiş Bulut GPU + Post-SfM Masa Ayırmalı COLMAP/OpenMVS:** `gradio_client` `hf_token=` uyumu + `Hunyuan3D-2mv` PBR `/generation_all` + anonim ZeroGPU kotasında hızlı yedek geçiş; COLMAP'ta kamera pozunu tam sahneden kilitleyip ardından OpenMVS'de `U2NetP --mask-path` ile masayı otomatik temizleyen 2 aşamalı boru hattı ve şeffaf kalite/yedek bildirimleri.
- **ISO/IEC 18004 Uyumlu QR Eşleştirme + Private Network Access CORS (`200 OK`)** ve PyTorch `mmap=True` sıfır-kopyalı düşük RAM TripoSR yüklemesi.

## 4 Gerçek Açık Kaynak 3D Motoru

1. **AI 3D Stüdyo — Tam 360° (1–4 Telefon Fotoğrafı: Ön / Arka / Sol / Sağ):**
   - **Bulut SOTA GPU Havuzu (Otomatik Failover):** **Stable-X Hi3DGen** (normal köprülü ultra keskin geometri), **Tencent Hunyuan3D-2mv** (1–4 açı çoklu görünüm 360°), **Tencent Hunyuan3D-2.1 / 2** (PBR dokulu), **Microsoft TRELLIS.2 / TRELLIS** ve **VAST-AI TripoSG**.
   - **%100 Yerel Sınırsız CPU Motoru (`TripoSR` — Stability AI / Tripo AI, MIT):** Bulut GPU kotası dolsa veya internet olmasa dahi Kasa CPU üzerinde `U2NetP / Silueta` AI arka plan temizleme + **TripoSR** DINO/Triplane 3D sinir ağı ile sınırsız tam 360° renkli 3D mesh üretir (boşta 5 dk sonra RAM'i otomatik serbest bırakır).
   - İsteğe bağlı ücretsiz HuggingFace Token ayarı (`Telefon / Ayarlar` menüsü) ile TRELLIS.2 & Hunyuan3D-2.1 GPU kotası 10× artırılabilir.

2. **Pro C++ Fotogrametri (`COLMAP 4.3` + `OpenMVS 2.4` — %100 Yerel Kasa CPU):**
   - **360° Telefon Videosu (MP4/MOV/WebM → otomatik en net anahtar kare çıkarımı)** veya **12–40 örtüşen fotoğraf** ile gerçek endüstriyel fotogrametri:
   - `colmap feature_extractor` → `exhaustive_matcher` → `mapper` / `global_mapper` (GLOMAP) → `image_undistorter` → `OpenMVS InterfaceCOLMAP` → **`DensifyPointCloud`** (CPU PatchMatch MVS) → **`ReconstructMesh`** (Delaunay Graph-Cut) → **`RefineMesh`** (Fotometrik Keskinleştirme) → **`TextureMesh`** (Çoklu Açı UV Doku Atlası).

3. **Metrik ArUco Döner Tabla (`±1 mm` Gerçek Ölçek):**
   - Dahili 1:1 A4 **12× ArUco 4×4** kalibrasyon matı (`docs/Scan3D_Metrik_Mat_A4_1to1.svg`) + yerel **U2NetP AI Siluet Ayırma** + 3 aşamalı seyrek oktree Visual Hull oyma (parlak veya dokusuz parçalarda dahi gerçek milimetre ölçü verir).

4. **2.5D Kabartma / Rölyef / Litofan (`Depth Anything V2 Small` ONNX):**
   - Madalyon, kabartma, plaket ve litofan üretimi için su geçirmez katı rölyef sentezi.

## Geometri & Optimizasyon
- **C++ QEM Sadeleştirme (`fast-simplification`):** 1M+ üçgenlik AI/MVS ağlarını keskin kenarları ve UV renklerini koruyarak 40K–120K baskıya hazır üçgene indirir.
- **Sıfır Bağımlılıklı WebGL2 + Yazılım 2D Stüdyo:** Boşta `%0.0` CPU/GPU on-demand çizim, SNORM16 normaller, 4096-üçgen frustum budama, 4 stüdyo materyali, Z kesit düzlemi, 2 noktalı kumpas kalibrasyonu, taban düzleme (`Z=0`) ve kayıpsız PBR `.GLB` + `.STL` / `.3MF` / `.OBJ` / `.PLY` ihracatı.

## Kurulum ve Çalıştırma (Docker)

```bash
git clone https://github.com/meucak/scan3d.git
cd scan3d

# Gerekli açık kaynak model ağırlıklarını indir
mkdir -p models/triposr
curl -fL -o models/triposr/config.yaml "https://huggingface.co/stabilityai/TripoSR/resolve/main/config.yaml"
curl -fL -o models/triposr/model.ckpt "https://huggingface.co/stabilityai/TripoSR/resolve/main/model.ckpt"
curl -fL -o models/u2netp.onnx "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
curl -fL -o models/depth_anything_v2_small_q.onnx "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx"

# Docker (COLMAP 4.3 + OpenMVS 2.4 + PyTorch CPU + Cloudflare HTTPS Tüneli)
docker compose up -d --build
```

- **CLI Komutu (`Kasa` & `Toshi`):** `scan3d` (`scan3d urls`, `scan3d status`, `scan3d logs`, `scan3d restart`)
- **Canlı Web / PWA:** `https://meucak.github.io/scan3d/`
