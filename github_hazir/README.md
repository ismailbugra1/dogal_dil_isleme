# Akademik Metinlerde Kaynak Gösterme Amacının Sınıflandırılması (SciCite)
### Citation Intent Classification in Academic Texts — End-to-End NLP Pipeline & Bilingual (TR/EN) Web App

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-SciBERT-FFD21E?logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-Bilingual%20TR%2FEN-FF4B4B?logo=streamlit&logoColor=white)
![SciCite Macro F1](https://img.shields.io/badge/SciBERT%20Macro%20F1-86.27%25-10B981)
![SciCite Accuracy](https://img.shields.io/badge/SciBERT%20Accuracy-87.41%25-2563EB)

---

## 1. Proje Özeti / Project Overview

**[TR]** Bu proje, Bilgisayar Mühendisliği 4. sınıf **Doğal Dil İşleme (NLP)** dersi dönem projesi ve **TÜBİTAK 2209-A** akademik raporlama standartları kapsamında geliştirilmiş uçtan uca, tamamen tekrarlanabilir bir **Atıf Amacı Sınıflandırma (Citation Intent Classification)** sistemidir. Bilimsel makalelerdeki atıf cümlelerini **3 temel sınıfa** ayırır:

- `background` — **Arka Plan Bilgisi (Background Information):** Literatür özeti, temel kavramlar ve araştırma motivasyonu.
- `method` — **Yöntem Kullanımı (Method Usage):** Atıf yapılan çalışmanın algoritmasının, veri kümesinin, aracının veya deneysel protokolünün doğrudan kullanılması.
- `result` — **Sonuç Karşılaştırma (Result Comparison):** Deneysel bulguların önceki çalışmaların sonuçlarıyla kıyaslanması veya doğrulanması.

**[EN]** This repository provides an end-to-end, reproducible **Citation Intent Classification** benchmark built on **SciCite** (`allenai/scicite`). It compares three modeling paradigms — **Majority Class Baseline**, **TF-IDF + Balanced Logistic Regression**, and **Fine-Tuned SciBERT** (`allenai/scibert_scivocab_uncased`) — evaluated on the exact same test split, accompanied by publication-grade 300-DPI figures, structured error analysis, and an interactive **bilingual (TR | EN) Streamlit web application**.

---

## 2. Proje Dosya Yapısı / Repository Structure

```text
.
├── app.py                              # Çift dilli (TR/EN) modern Streamlit web uygulaması
├── run_pipeline.py                     # Tek komutla tüm pipeline'ı çalıştıran giriş noktası
├── requirements.txt                    # Python bağımlılıkları
├── .streamlit/
│   └── config.toml                     # Streamlit tema ve sunucu ayarları
├── src/
│   ├── __init__.py
│   ├── config.py                       # Merkezi yollar, etiket sözlüğü ve hiperparametreler
│   ├── data_loader.py                  # allenai/scicite indirme, önbellekleme ve istatistikler
│   ├── train_eval.py                   # 3 modelin eğitimi (Majority, TF-IDF+LR, SciBERT) & tahminler
│   ├── analysis.py                     # Metrikler, 300-DPI grafikler ve 20 örneklik hata analizi
│   ├── inference.py                    # Canlı yan yana TF-IDF + SciBERT çıkarım motoru
│   └── i18n.py                         # Tam Türkçe / İngilizce çeviri ve hazır örnek sözlüğü
├── data/
│   └── processed/                      # Önbelleğe alınmış train / validation / test parquet dosyaları
├── models/
│   ├── majority_baseline.joblib        # Baseline 1: DummyClassifier
│   ├── tfidf_lr.joblib                 # Baseline 2: TF-IDF (1-2 gram, 10K) + LogisticRegression
│   └── scibert_scicite/                # İnce ayarlı SciBERT (HuggingFace formatı)
├── results/
│   ├── dataset_stats.json              # Veri kümesi bölüm ve sınıf dağılımı istatistikleri
│   ├── metrics.json                    # Tüm modellerin Accuracy, Macro F1, Weighted F1 & sınıf metrikleri
│   ├── training_metadata.json          # Donanım, tohum (seed), hiperparametre ve süre kayıtları
│   ├── test_predictions.parquet        # Test seti tahminleri ve 3 sınıf olasılıkları
│   ├── error_analysis.json             # En dikkat çekici 20 hata örneği + bölüm/çift özetleri
│   └── figures/
│       ├── class_distribution.png      # Veri kümesi sınıf dağılımı (300 DPI)
│       ├── model_comparison.png        # Modellerin genel ve sınıf bazlı F1 karşılaştırması (300 DPI)
│       ├── confusion_matrix_tfidf.png  # TF-IDF + LR Karmaşıklık Matrisi (300 DPI)
│       └── confusion_matrix_scibert.png# SciBERT Karmaşıklık Matrisi (300 DPI)
└── tests/
    ├── test_pipeline.py                # Veri, model, çıkarım, metrik ve i18n otomatik testleri
    └── test_app_ui.py                  # Streamlit AppTest ile TR/EN uçtan uca arayüz testleri
```

---

## 3. Veri Kümesi / Dataset (`allenai/scicite`)

Bilgisayar Bilimleri ve Biyomedikal/Tıp literatüründen derlenen **10.969** atıf cümlesinin ayrım ve sınıf dağılımı:

| Split / Ayrım | Toplam (`n`) | `background` (Arka Plan) | `method` (Yöntem) | `result` (Sonuç) | Ort. Kelime |
|---|---:|---:|---:|---:|---:|
| **Train (Eğitim)** | 8,194 | 4,840 (59.07%) | 2,266 (27.65%) | 1,088 (13.28%) | 35.1 |
| **Validation (Doğrulama)** | 916 | 538 (58.73%) | 255 (27.84%) | 123 (13.43%) | 35.1 |
| **Test** | 1,859 | 996 (53.58%) | 604 (32.49%) | 259 (13.93%) | 35.0 |
| **Total / Toplam** | **10,969** | **6,374 (58.11%)** | **3,125 (28.49%)** | **1,470 (13.40%)** | **35.1** |

![SciCite Class Distribution](results/figures/class_distribution.png)

---

## 4. Deneysel Sonuçlar / Experimental Benchmark Results

Tüm modeller aynı `allenai/scicite` eğitim kümesinde (`n = 8,194`, `seed = 42`) eğitilip aynı test kümesi (`n = 1,859`) üzerinde değerlendirilmiştir. SciBERT ince ayarı **NVIDIA GeForce RTX 3050 Ti Laptop GPU** üzerinde FP16 karma duyarlılıkla (`epochs=3`, `batch_size=16`, `lr=2e-5`, `max_length=160`) gerçekleştirilmiş ve doğrulama kümesinde en yüksek **Macro F1** skorunu veren ağırlıklar seçilmiştir.

### 4.1 Genel Karşılaştırma Tablosu / Overall Comparison

| Model | Accuracy | **Macro F1** | Weighted F1 | Background F1 | Method F1 | Result F1 | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline 1 — Majority Class (`DummyClassifier`)** | 53.58% | 23.26% | 37.38% | 69.77% | 0.00% | 0.00% | 0.01s |
| **Baseline 2 — TF-IDF (1–2 gram, 10K) + Balanced LR** | 76.92% | 74.91% | 77.30% | 79.45% | 78.08% | 67.19% | 1.78s |
| **Advanced — SciBERT (`scibert_scivocab_uncased`)** | **87.41%** | **86.27%** | **87.50%** | **88.98%** | **87.10%** | **82.74%** | 872.75s |

> **Temel Bulgu / Key Finding:** Fine-tuned **SciBERT**, geleneksel **TF-IDF + Lojistik Regresyon** modeline göre **+11.36 puan Macro F1** ve **+10.49 puan Accuracy** artış sağlamış; özellikle azınlık sınıfı olan `result` üzerinde F1 skorunu **%67.19'dan %82.74'e (+15.55 puan)** yükseltmiştir.

### 4.2 Sınıf Bazlı Detaylı Metrikler (SciBERT vs TF-IDF + LR)

| Sınıf / Class | Support | TF-IDF Precision | TF-IDF Recall | TF-IDF F1 | **SciBERT Precision** | **SciBERT Recall** | **SciBERT F1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `background` (Arka Plan) | 996 | 83.59% | 75.70% | 79.45% | **89.61%** | **88.35%** | **88.98%** |
| `method` (Yöntem) | 604 | 79.55% | 76.66% | 78.08% | **91.29%** | **83.28%** | **87.10%** |
| `result` (Sonuç) | 259 | 56.80% | 82.24% | 67.19% | **74.23%** | **93.44%** | **82.74%** |

![Model Comparison](results/figures/model_comparison.png)

### 4.3 Karmaşıklık Matrisleri / Confusion Matrices

| TF-IDF + Logistic Regression | SciBERT (Fine-Tuned) |
| :---: | :---: |
| ![TF-IDF Confusion Matrix](results/figures/confusion_matrix_tfidf.png) | ![SciBERT Confusion Matrix](results/figures/confusion_matrix_scibert.png) |

---

## 5. Hata Analizi Özeti / Error Analysis Highlights

SciBERT, 1.859 test örneğinin **234'ünde (%12.59 hata oranı)** yanlış tahmin yapmıştır (`results/error_analysis.json`):

- **En Sık Karışan Çiftler / Top Confusion Pairs:**
  1. `method -> background`: **88 örnek** — Yöntem kullanımı açık eylemler (*"using"*, *"following"*) yerine betimleyici ifadelerle aktarıldığında ve `sectionName` (`Methods`) modele verilmediğinde model bunu arka plan bilgisi sanmaktadır.
  2. `background -> result`: **71 örnek** — Yazar, kendi deneysel sonucunu değil iki önceki çalışmanın bulgusunu karşılaştırdığında (*"In contrast to the results of Brown et al..."*) yüzeysel kıyaslama kelimeleri nedeniyle `result` etiketi tetiklenmektedir.
  3. `background -> method`: **45 örnek** — Bağlam içinde bir aracın/yöntemin adı geçtiğinde model bunu aktif yöntem kullanımı (`method`) ile karıştırmaktadır.
- **Tamamlayıcı Model Sinyali:** SciBERT'in yanıldığı 234 örneğin **54'ünde (%23.1)** TF-IDF + LR doğru sınıfı tahmin etmiştir; bu bulgu hibrit/ensemble yaklaşım potansiyeline işaret etmektedir.

---

## 6. Kurulum ve Çalıştırma / Installation & Usage

### 6.1 Ortam Kurulumu / Environment Setup

```bash
# 1. Sanal ortam oluştur (Python 3.11 / 3.12 önerilir)
python -m venv .venv

# Windows PowerShell aktivasyonu:
.\.venv\Scripts\Activate.ps1
# Linux / macOS aktivasyonu:
# source .venv/bin/activate

# 2. Bağımlılıkları yükle
pip install -r requirements.txt
```

> **GPU Notu:** NVIDIA GPU varsa CUDA uyumlu PyTorch kurulumu (`pip install torch --index-url https://download.pytorch.org/whl/cu118`) önerilir. GPU bulunmayan sistemlerde pipeline otomatik olarak `mps` (Apple Silicon) veya `cpu` cihazını seçer.

### 6.2 Veri, Eğitim ve Değerlendirme Pipeline'ı

```bash
# Adım 1 (Opsiyonel): Yalnızca SciCite veri kümesini indir & istatistikleri çıkar
python -m src.data_loader

# Adım 2: 3 modeli eğit, değerlendir, 300-DPI grafikleri ve hata analizini üret
python run_pipeline.py --epochs 3 --batch-size 16 --max-length 160

# CPU'da hızlı deneme (alt küme modu):
python run_pipeline.py --epochs 1 --batch-size 8 --subset 600 --device cpu

# Yalnızca analiz & görselleri yeniden üret (eğitim sonuçları hazırsa):
python -m src.analysis
```

### 6.3 Çift Dilli (TR / EN) Web Uygulamasını Başlatma

```bash
streamlit run app.py
```

Tarayıcıda **`http://localhost:8501`** adresinde açılır. Sağ üstteki veya sol menüdeki **`🇹🇷 TR | 🇬🇧 EN`** anahtarı ile tüm arayüz, grafik eksenleri, sınıf tanımları ve hata analizi yorumları anlık olarak Türkçe veya İngilizce arasında geçiş yapar:

1. **Canlı Tahmin (Live Prediction):** İngilizce atıf cümlesi yazma veya 4 hazır örnekten birini seçme; **TF-IDF + LR** ve **SciBERT** tahminlerini, iki dilli etiketleri ve 3 sınıflı olasılık çubuk grafiklerini yan yana inceleme.
2. **Model Karşılaştırması & Metrikler (Model Comparison):** `Majority` vs `TF-IDF + LR` vs `SciBERT` tablosu, etkileşimli F1 ve Karmaşıklık Matrisi grafikleri ile 300-DPI rapor görselleri.
3. **Hata Analizi (Error Analysis):** Gerçek etiket, tahmin edilen etiket, hata çifti, makale bölümü (`sectionName`) ve minimum güven skoru filtreleriyle 20 dikkat çekici hatanın detaylı dilbilimsel incelemesi.
4. **Proje & Veri Hakkında (About Project & Dataset):** Veri kümesi istatistikleri, metodoloji, donanım/kütüphane özeti ve sınırlılıklar.

### 6.4 Otomatik Doğrulama Testleri / Automated Tests

```bash
pytest -v tests/
```

---

## 7. TÜBİTAK 2209-A / Akademik Rapor Kanıt Rehberi

Bu depodaki üretilen artefaktlar doğrudan proje raporunun ilgili bölümlerine kanıt olarak eklenebilir:

| Rapor Bölümü | Doğrudan Kullanılabilecek Kanıt Dosyası |
|---|---|
| **Veri Kümesi ve Sınıf Dengesizliği** | `results/dataset_stats.json`, `results/figures/class_distribution.png` |
| **Yöntem ve Hiperparametre Tekrarlanabilirliği** | `results/training_metadata.json`, `src/train_eval.py` |
| **Bulgular ve Model Kıyaslaması** | `results/metrics.json`, `results/figures/model_comparison.png` |
| **Sınıf Bazlı Hata / Karmaşıklık Analizi** | `results/figures/confusion_matrix_tfidf.png`, `results/figures/confusion_matrix_scibert.png`, `results/error_analysis.json` |
| **Uygulama Çıktısı / Demo Ekranı** | `app.py` (`streamlit run app.py`) |

---

## 8. Kaynakça / References

- **SciCite Dataset:** Arman Cohan, Waleed Ammar, Madeleine van Zuylen, and Field Cady (2019). *Structural Scaffolds for Citation Intent Classification in Scientific Publications*. NAACL-HLT 2019.
- **SciBERT Model:** Iz Beltagy, Kyle Lo, and Arman Cohan (2019). *SciBERT: A Pretrained Language Model for Scientific Text*. EMNLP-IJCNLP 2019.
