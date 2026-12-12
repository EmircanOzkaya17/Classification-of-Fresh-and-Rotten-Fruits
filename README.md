# FreshCheck — Meyven taze mi?

**Meyve görüntülerinden taze ve bozulmuş ürünlerin sınıflandırılması**
Fırat Üniversitesi · Bilgisayar Mühendisliği Tasarım dersi projesi

Kullanıcı telefonla meyve fotoğrafı çeker ya da yükler; uygulama meyvenin türünü (çilek, elma,
muz, nar, portakal, üzüm) ve **taze mi çürük mü** olduğunu güven yüzdesiyle gösterir.
Arka planda ImageNet ağırlıklarıyla ince ayar yapılmış iki model çalışır: **EfficientNet-B0**
(varsayılan) ve **ResNet-18**. İkisi de ONNX'e aktarılmıştır; sunucuda PyTorch gerekmez.

<p align="center">
  <img src="docs/ekran_ana_sayfa.png" alt="Ana sayfa: model seçici, fotoğraf çek / galeriden seç" width="250">
  &nbsp;
  <img src="docs/ekran_sonuc_curuk.jpg" alt="Sonuç ekranı: çürük elma, güven yüzde 100" width="250">
  &nbsp;
  <img src="docs/ekran_sonuc_taze.jpg" alt="Sonuç ekranı: taze çilek, güven yüzde 100" width="250">
</p>
<p align="center"><sub>Ana sayfa · Çürük sonucu · Taze sonucu (güven %90'ın altındaysa "Emin değilim" gösterilir)</sub></p>

## Sonuçlar (test seti, 900 görsel, 12 sınıf)

| | ResNet-18 | EfficientNet-B0 |
|---|---|---|
| Accuracy | 0.9878 | 0.9867 |
| Macro Precision | 0.9880 | 0.9871 |
| Macro Recall | 0.9878 | 0.9867 |
| Macro-F1 | 0.9878 | 0.9867 |
| Taze / çürük (ikili) accuracy | 0.9889 | 0.9889 |
| Toplam / eğitilen parametre | 11,2 M / 8,4 M | 4,0 M / 3,2 M |
| ONNX boyutu | 44,7 MB | 16,1 MB |

### Grad-CAM: model nereye bakıyor?

![Grad-CAM örnekleri: çürük örneklerde iki model de leke, küf ve kararmış bölgelere bakıyor](docs/gradcam_ornekler.jpg)

Gerçek fotoğraflardan seçilmiş, iki modelin de doğru bildiği test örnekleri. Çürük örneklerde dikkat
leke, küf ve kararmış bölgelerde yoğunlaşıyor; arka plan karanlıkta kalıyor. Hatalı örneklerin
Grad-CAM'leri: [EfficientNet-B0](training/EfficientNet-B0/outputs/gradcam/test/gradcam_errors.png) ·
[ResNet-18](training/ResNet-18/outputs/gradcam/test/gradcam_errors.png).

### Eğitim eğrileri ve confusion matrix

| | ResNet-18 | EfficientNet-B0 |
|---|---|---|
| Loss | <img src="training/ResNet-18/outputs/figures/loss_curve.png" width="380"> | <img src="training/EfficientNet-B0/outputs/figures/loss_curve.png" width="380"> |
| Başarı | <img src="training/ResNet-18/outputs/figures/accuracy_curve.png" width="380"> | <img src="training/EfficientNet-B0/outputs/figures/accuracy_curve.png" width="380"> |
| Test CM (oran) | <img src="training/ResNet-18/outputs/results/test/confusion_matrix_normalized.png" width="380"> | <img src="training/EfficientNet-B0/outputs/results/test/confusion_matrix_normalized.png" width="380"> |

Tüm çıktılar (sınıf bazında rapor, 2×2 taze/çürük matrisi, yanlış sınıflanan örnekler, tahmin
listeleri) `training/<Model>/outputs/` altındadır; ör.
[ResNet-18 test raporu](training/ResNet-18/outputs/results/test/classification_report.txt).

> **Sınırlamalar.** Veri setinde aynı meyvenin/çekimin benzer kareleri train ve test bölümlerine
> birlikte düşmüş durumda, görsellerin yaklaşık %36'sı da yapay üretilmiş görünüyor (1254×1254).
> Bu yüzden yukarıdaki skorlar gerçek kullanım için **iyimser** kabul edilmelidir. 1254×1254 olmayan
> test görsellerinde doğruluk ResNet-18 için %98,3, EfficientNet-B0 için %97,9'dur. Daha güvenilir
> bir ölçüm için görsellerin sahne/kaynak bazında gruplanıp bölünmesi ve yeni çekilmiş gerçek
> fotoğraflarla test edilmesi önerilir.

## Klasör yapısı

```
.
├── web/                       Web uygulaması (FastAPI + HTML/CSS/JS) → web/README.md
│   ├── app/main.py            /predict, /health, statik arayüz
│   ├── static/                Tek sayfalık arayüz
│   ├── freshcheck_model_paketi/
│   │   ├── models/*.onnx      Dışa aktarılmış modeller (Git LFS)
│   │   ├── config.json        Sınıflar, ön işleme, güven eşiği (0,9), test doğrulukları
│   │   └── predict.py         Ön işleme + onnxruntime çıkarımı
│   ├── tests/                 API testleri (pytest)
│   ├── Dockerfile, demo.ps1
├── training/                  Model eğitimi (PyTorch)
│   ├── ResNet-18/             layer4 + fc eğitilir
│   ├── EfficientNet-B0/       features[6–8] + classifier eğitilir
│   └── requirements.txt
├── data_preparation/          Veri toplama ve temizleme betikleri → data_preparation/README.md
├── tools/export_onnx.py       best_model.pth → web/…/models/*.onnx (+ PyTorch/ONNX eşitlik kontrolü)
├── docs/                      README görselleri (arayüz ekranları, Grad-CAM örnekleri)
├── render.yaml                Render deploy ayarı (web/ klasörünü derler)
├── data/                      Ham veri seti (repoda YOK)
└── data_256/                  Kısa kenarı 256 px'e küçültülmüş kopya (repoda YOK)
```

## Hızlı başlangıç: uygulamayı yerelde çalıştırma

Python 3.10+ gerekir. Repo kökünden:

```bash
pip install -r web/requirements.txt
python -m uvicorn app.main:app --app-dir web --reload
```

Tarayıcıda <http://127.0.0.1:8000> adresini açın. Testler:

```bash
cd web
pip install -r requirements-dev.txt
python -m pytest -q
```

Telefondan deneme, ngrok ile HTTPS demo, API ayrıntıları ve deploy için: [web/README.md](web/README.md).

**Ortam değişkenleri.** Uygulama gizli anahtar veya `.env` dosyası kullanmaz; hepsi isteğe bağlıdır:

| Değişken | Nerede | Ne işe yarar | Varsayılan |
|---|---|---|---|
| `PORT` | Docker / Render | Konteynerin dinlediği port | `7860` |
| `FRESHCHECK_CONFIG` | `web/app/main.py` | Başka bir `config.json` kullanmak (testlerde kullanılır) | `web/freshcheck_model_paketi/config.json` |
| `PYTHON` | `web/demo.ps1` | Demo betiğinin çağıracağı Python | `python` |

ngrok demo betiğinin istediği authtoken repoda tutulmaz; `ngrok config add-authtoken <TOKEN>` ile
ngrok'un kendi ayar dosyasına kaydedilir.

> Repoyu **`git clone`** ile alın (Git LFS kurulu olmalı). GitHub'ın "Download ZIP" düğmesi ONNX
> modellerinin yerine ~130 baytlık LFS işaretçileri indirir ve uygulama modelleri açamaz. Bu durumda
> modeller aşağıdaki `export_onnx.py` adımıyla yeniden üretilebilir (checkpoint'ler gerekir).

## Modelleri yeniden eğitme

**Veri düzeni.** Veri seti repoda yoktur; repo köküne şu yapıda konur:

```
data/{train,val,test}/{curuk,taze}_{cilek,elma,muz,nar,portakal,uzum}/*.jpg|png|webp
```

Sınıf başına 350 / 75 / 75 görsel (toplam 4200 / 900 / 900). Verinin nasıl toplanıp temizlendiği
[data_preparation/README.md](data_preparation/README.md) içinde anlatılır.

**Kurulum** (CUDA'lı PyTorch, RTX 4060 8 GB üzerinde denendi):

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r training/requirements.txt
```

**Adımlar** (her iki model klasörü aynı komutlarla çalışır):

```bash
python training/ResNet-18/preprocess.py            # data/ → data_256/ (bir kez yeter)
python training/ResNet-18/train.py                 # 50 epoch; sonunda val + test değerlendirmesi
python training/ResNet-18/evaluate.py --split test # kayıtlı en iyi modeli yeniden değerlendirir
python training/ResNet-18/gradcam.py               # Grad-CAM görselleri
python tools/export_onnx.py                        # iki modeli de ONNX'e aktarır → web/
```

Ortak eğitim tarifi:

| | Değer |
|---|---|
| Ağırlıklar | ImageNet (torchvision `IMAGENET1K_V1`) |
| Eğitilen kısım | 7×7 son aşama + sınıflandırıcı (geri kalanı donuk, BatchNorm istatistikleri sabit) |
| Veri artırma (yalnızca train) | Yatay çevirme 0,5 · döndürme ±15° · parlaklık/kontrast 0,15 · RandomCrop 224. Renk tonu ve doygunluk **kullanılmaz** (çürüklük sinyali) |
| Optimizer | AdamW (omurga 1e-4, baş 1e-3, weight decay 1e-4), CosineAnnealing |
| Epoch / batch | 50 / 64, karışık hassasiyet (AMP), erken durdurma yok |
| Model seçimi | En yüksek val Macro-F1 (eşitlikte düşük val loss) |

Eğitim checkpoint'leri (`training/*/outputs/checkpoints/*.pth`) boyutları nedeniyle repoya dahil
edilmez; web uygulaması yalnızca ONNX dosyalarını kullanır.

## Deploy

Repo kökündeki [`render.yaml`](render.yaml) ile Render'a (ücretsiz plan, Docker) Blueprint olarak
deploy edilir; imaj `web/Dockerfile` ile derlenir. Hugging Face Spaces ve ayrıntılar için
[web/README.md](web/README.md).
