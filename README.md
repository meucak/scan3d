# Scan3D v2.7 — Dual-Profile AI 3D (Renkli Kasa & Yüksek Detay Geometri), Metric Scaling & COLMAP+OpenMVS Studio

Telefon kameranızdan gerçek, **tam 360°**, **su geçirmez (watertight)** ve 3D baskıya hazır 3D taramalar üreten; **Binary STL**, renkli **ISO 3MF**, **OBJ**, **PLY** ve **PBR Dokulu GLB** çıktıları veren açık kaynak endüstriyel 3D tarayıcı stüdyosu.

## Çift Profil AI 3D, Canlı İlerleme & Endüstriyel Metroloji (v2.7)
- **Tek Dokunuşlu Çift Profil Seçici (`color_local` & `hq_geometry`):**
  1. **Renkli Model (`BRIA RMBG-1.4 1024px` + Yerel Kasa `TripoSR`):** Tam renkli, su geçirmez (watertight/manifold), kotasız/sınırsız yerel Kasa CPU motoru; canlı saniye sayaçlı ilerleme akışıyla donma hissi olmadan çalışır.
  2. **Yüksek Detay Model (Renksiz • `Hunyuan3D-2mv` 4-Açı / `Hi3DGen` 1-Açı):** ~95K yüzeyli saf keskin geometri ve kayıpsız `.GLB` koruma (üzerine zorla renk projeksiyonu yapmaz).
- **Katlanabilir Gelişmiş Ayarlar & Güvenli Varsayılanlar:** Tekil HF GPU motor seçimi (`Hunyuan3D-2.1`, `TRELLIS.2`, `TripoSG`, `TRELLIS`), opsiyonel **1 TL (`26.15 mm`) & Kredi Kartı (`85.60 × 53.98 mm`)** ölçekleme (`scale_ref=none` varsayılan), `Otomatik Doğrult` ve `Parlak Zemin Ön-Temizle` (hepsi opt-in).
- **3D Stüdyo Geometri Araçları & 1-Tık Geri Al (Undo):** `Otomatik Doğrult`, `Yüzeye Oturt (Lay-Flat)`, `±0.5° X/Y/Z Döndür`, `Su Geçirmez Onar` ve her geometri düzenlemesi öncesi otomatik `mesh_prev.npz` yedeğiyle **Geri Al (Undo)**.
- **Kasa Anahtarlı Cihaz Yetkilendirme + Terminal QR (Zero-Trust):** Tüm `/api/*` uçları kilitlidir (`401`). `scan3d key [etiket]` komutu 120-bit uzun `SC3D-...` anahtarı + ISO/IEC 18004 **Terminal QR kodu** üretir; kilitliyken ana ekranda kalıcı üst şerit ve Ayarlar'da doğrudan anahtar kutusu her zaman görünürdür; `Cache-Control: no-cache`, sürüm etiketli assetler ve döngü korumalı SW tazeleme eski PWA önbellek tuzağını engeller.
- **Otomatik Canlı Keşif (Live Gist Beacon):** Telefonunuzdan `https://meucak.github.io/scan3d/` adresini açtığınızda uygulama, Kasa'nın güncel HTTPS tünel adresini otomatik bulur, eski/ölü önbellekli adresleri kendi kendine onarır ve anında bağlanır.
- **Çift Sağlayıcılı Kendi Kendini Onaran HTTPS Tüneli:** Birincil Cloudflare HTTP/2 (`cloudflared`) + üstel geri çekilmeli otomatik `localhost.run` SSH yedeği ve ayrık Docker köprü ağı sayesinde Kasa servisi yeniden başlasa dahi mobil bağlantı kopmaz.
- **Düzeltilmiş Bulut GPU + Post-SfM Masa Ayırmalı COLMAP/OpenMVS:** `gradio_client` `hf_token=` uyumu + `Hunyuan3D-2mv` PBR `/generation_all` + anonim ZeroGPU kotasında hızlı yedek geçiş; COLMAP'ta kamera pozunu tam sahneden kilitleyip ardından OpenMVS'de `U2NetP --mask-path` ile masayı otomatik temizleyen 2 aşamalı boru hattı ve şeffaf kalite/yedek bildirimleri.
- **Scale-to-Zero (Talep Üzerine Otomatik Açıl/Kapan — `scan3d-gate`):** Sıfır harici bağımlılıklı Go 1.23 ters vekili (`~8 MB RAM`, `%0.00 CPU`) `:8100` portunda ve Cloudflare tünelinin önünde 7/24 bekler; ağır ML/COLMAP motoru (`scan3d`) boşta **0 MB RAM** tüketir. İlk gerçek tarayıcı veya yetkili API isteğinde `scan3d` **~2.5 saniyede** otomatik uyanır, aktif 3D tarama işi yoksa **10 dk** boşta kalınca kendini otomatik uykuya alır; pasif sağlık yoklamaları motoru uyandırmaz ve GitHub Gist beacon senkronizasyonu uyurken de 7/24 sürer. Tembel `torch`/`onnxruntime` yükleme + `MALLOC_ARENA_MAX=2` + `libc.malloc_trim(0)` ile uyanık baz RAM ~67 MB'da kalır.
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

# Docker (Scale-to-Zero Go Gate + COLMAP 4.3 + OpenMVS 2.4 + PyTorch CPU + Cloudflare HTTPS Tüneli)
docker compose --profile worker build
docker compose --profile worker create scan3d
docker compose up -d scan3d-gate scan3d-tunnel
```

- **CLI Komutu (`Kasa` & `Toshi`):** `scan3d` (`scan3d status`, `scan3d wake`, `scan3d sleep`, `scan3d key`, `scan3d devices`, `scan3d logs`, `scan3d stop [--all]`)
- **Canlı Web / PWA:** `https://meucak.github.io/scan3d/`
