# Akademik Metinlerde Kaynak Gösterme Amacının Sınıflandırılması (SciCite)
### Citation Intent Classification in Academic Texts — End-to-End NLP Pipeline & Bilingual (TR/EN) Web App

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LogReg-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Bilingual%20TR%2FEN-FF4B4B?logo=streamlit&logoColor=white)
![Macro F1](https://img.shields.io/badge/TF--IDF%20Macro%20F1-74.91%25-10B981)
![Accuracy](https://img.shields.io/badge/TF--IDF%20Accuracy-76.92%25-2563EB)

- **Canlı Web Uygulaması (7/24 Live Demo):** https://dogaldilisleme-pujxmymwagkurukrdhvgxa.streamlit.app
- **GitHub Deposu:** https://github.com/ismailbugra1/dogal_dil_isleme

---

## 1. Proje Özeti / Project Overview

**[TR]** Bu proje, Bilgisayar Mühendisliği 4. sınıf **Doğal Dil İşleme (NLP)** dersi dönem projesi ve **TÜBİTAK 2209-A** akademik raporlama standartları kapsamında geliştirilmiş uçtan uca, hızlı ve tamamen tekrarlanabilir bir **Atıf Amacı Sınıflandırma (Citation Intent Classification)** sistemidir. Bilimsel makalelerdeki atıf cümlelerini **3 temel sınıfa** ayırır:

- `background` — **Arka Plan Bilgisi (Background Information):** Literatür özeti, temel kavramlar ve araştırma motivasyonu.
- `method` — **Yöntem Kullanımı (Method Usage):** Atıf yapılan çalışmanın algoritmasının, veri kümesinin, aracının veya deneysel protokolünün doğrudan kullanılması.
- `result` — **Sonuç Karşılaştırma (Result Comparison):** Deneysel bulguların önceki çalışmaların sonuçlarıyla kıyaslanması veya doğrulanması.

**[EN]** This repository provides an end-to-end, reproducible **Citation Intent Classification** system built on **SciCite** (`allenai/scicite`). It benchmarks a **Majority Class Baseline** (`DummyClassifier`) against a **TF-IDF (1–2 gram, 10K features) + Balanced Logistic Regression** classifier on the exact same test split, accompanied by 300-DPI publication figures, structured bilingual error analysis, and an interactive **bilingual (TR | EN) Streamlit web application**.

---

## 2. Proje Dosya Yapısı / Repository Structure

```text
.
├── app.py                              # Çift dilli (TR/EN) modern Streamlit web uygulaması
├── run_pipeline.py                     # Tek komutla tüm pipeline'ı çalıştıran giriş noktası
├── requirements.txt                    # Hafif Python bağımlılıkları
├── .streamlit/
│   └── config.toml                     # Streamlit tema ve sunucu ayarları
├── src/
│   ├── __init__.py
│   ├── config.py                       # Merkezi yollar, etiket sözlüğü ve hiperparametreler
│   ├── data_loader.py                  # allenai/scicite indirme, önbellekleme ve istatistikler
│   ├── train_eval.py                   # Majority Baseline & TF-IDF + LR eğitimi ve tahminler
│   ├── analysis.py                     # Metrikler, 300-DPI grafikler ve 20 örneklik hata analizi
│   ├── inference.py                    # Gerçek zamanlı (~1 ms) TF-IDF + LR çıkarım motoru
│   └── i18n.py                         # Tam Türkçe / İngilizce çeviri ve hazır örnek sözlüğü
├── data/
│   └── processed/                      # Önbelleğe alınmış train / validation / test parquet dosyaları
├── models/
│   ├── majority_baseline.joblib        # Baseline: DummyClassifier(strategy='most_frequent')
│   └── tfidf_lr.joblib                 # Ana Model: TF-IDF (1–2 gram, 10K) + Balanced LogisticRegression
├── results/
│   ├── dataset_stats.json              # Veri kümesi bölüm ve sınıf dağılımı istatistikleri
│   ├── metrics.json                    # Accuracy, Macro F1, Weighted F1 ve sınıf bazlı metrikler
│   ├── training_metadata.json          # Tohum (seed), hiperparametre ve eğitim süresi kayıtları
│   ├── test_predictions.parquet        # Test seti tahminleri ve 3 sınıf olasılıkları
│   ├── error_analysis.json             # En dikkat çekici 20 hata örneği + bölüm/çift özetleri
│   └── figures/
│       ├── class_distribution.png      # Veri kümesi sınıf dağılımı (300 DPI)
│       ├── model_comparison.png        # Majority vs TF-IDF + LR F1 karşılaştırması (300 DPI)
│       └── confusion_matrix_tfidf.png  # TF-IDF + LR Karmaşıklık Matrisi (300 DPI)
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

Tüm modeller aynı `allenai/scicite` eğitim kümesinde (`n = 8,194`, `seed = 42`) eğitilip aynı test kümesi (`n = 1,859`) üzerinde değerlendirilmiştir.

### 4.1 Genel Karşılaştırma Tablosu / Overall Comparison

| Model | Accuracy | **Macro F1** | Weighted F1 | Background F1 | Method F1 | Result F1 | Eğitim Süresi |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline — Majority Class (`DummyClassifier`)** | 53.58% | 23.26% | 37.38% | 69.77% | 0.00% | 0.00% | 0.02s |
| **Ana Model — TF-IDF (1–2 gram, 10K) + Balanced LR** | **76.92%** | **74.91%** | **77.30%** | **79.45%** | **78.08%** | **67.19%** | 1.30s |

> **Temel Bulgu / Key Finding:** Dengeli sınıf ağırlıkları (`class_weight='balanced'`) ve alt-doğrusal TF-IDF (`sublinear_tf=True`, 1–2 gram, 10.000 öznitelik) kullanan **TF-IDF + Lojistik Regresyon** modeli, çoğunluk sınıfı taban çizgisine göre **+51.65 puan Macro F1** ve **+23.34 puan Accuracy** artış sağlamış; azınlık sınıfı olan `result` üzerinde **%82.24 Recall** ve **%67.19 F1** elde etmiştir.

### 4.2 TF-IDF + Lojistik Regresyon — Sınıf Bazlı Detaylı Metrikler

| Sınıf / Class | Support | Precision | Recall | **F1 Skoru** |
|---|---:|---:|---:|---:|
| `background` (Arka Plan) | 996 | 83.59% | 75.70% | **79.45%** |
| `method` (Yöntem) | 604 | 79.55% | 76.66% | **78.08%** |
| `result` (Sonuç) | 259 | 56.80% | 82.24% | **67.19%** |

![Model Comparison](results/figures/model_comparison.png)

### 4.3 Karmaşıklık Matrisi / Confusion Matrix

![TF-IDF Confusion Matrix](results/figures/confusion_matrix_tfidf.png)

---

## 5. Hata Analizi Özeti / Error Analysis Highlights

TF-IDF + Lojistik Regresyon modeli, 1.859 test örneğinin **429'unda (%23.08 hata oranı)** yanlış tahmin yapmıştır (`results/error_analysis.json`):

- **En Sık Karışan Sınıf Çiftleri / Top Confusion Pairs:**
  1. `background -> result`: **134 örnek** — Yazar, kendi deneysel bulgusunu değil önceki çalışmaların bulgularını aktarırken (*"consistent with"*, *"similar"*, *"contrast"*) yüzeysel kıyaslama kelimeleri `result` sınıfını tetiklemektedir.
  2. `method -> background`: **113 örnek** — Yöntem kullanımı açık eylemler (*"using"*, *"following"*) yerine betimleyici ifadelerle yazıldığında model bunu genel literatür özeti (`background`) olarak yorumlamaktadır.
  3. `background -> method`: **108 örnek** — Bağlam içinde bir aracın, veri kümesinin veya algoritmanın adı geçtiğinde sözcüksel ipuçları modeli `method` sınıfına yönlendirmektedir.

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

### 6.2 Veri, Eğitim ve Değerlendirme Pipeline'ı

```bash
# Adım 1 (Opsiyonel): Yalnızca SciCite veri kümesini indir & istatistikleri çıkar
python -m src.data_loader

# Adım 2: Modelleri eğit, değerlendir, 300-DPI grafikleri ve hata analizini üret (~4 sn)
python run_pipeline.py

# Yalnızca analiz & görselleri yeniden üret:
python -m src.analysis
```

### 6.3 Çift Dilli (TR / EN) Web Uygulamasını Başlatma

```bash
streamlit run app.py
```

Tarayıcıda **`http://localhost:8501`** adresinde açılır (canlı yayın: https://dogaldilisleme-pujxmymwagkurukrdhvgxa.streamlit.app). Sağ üstteki veya sol menüdeki **`🇹🇷 TR | 🇬🇧 EN`** anahtarı ile tüm arayüz, grafik eksenleri, sınıf tanımları ve hata analizi yorumları anlık olarak Türkçe veya İngilizce arasında geçiş yapar:

1. **Canlı Tahmin (Live Prediction):** İngilizce atıf cümlesi yazma veya 4 hazır örnekten birini seçme; **TF-IDF + Lojistik Regresyon** tahminini, iki dilli etiketleri, çıkarım süresini (~1 ms) ve 3 sınıflı olasılık çubuk grafiğini canlı inceleme.
2. **Model Karşılaştırması & Metrikler (Model Comparison):** `Majority Class` vs `TF-IDF + LR` tablosu, etkileşimli F1 grafikleri, Karmaşıklık Matrisi ve 300-DPI rapor görselleri.
3. **Hata Analizi (Error Analysis):** Gerçek etiket, tahmin edilen etiket, hata çifti, makale bölümü (`sectionName`) ve minimum güven skoru filtreleriyle 20 dikkat çekici hatanın detaylı dilbilimsel incelemesi.
4. **Proje & Veri Hakkında (About Project & Dataset):** Veri kümesi istatistikleri, metodoloji, kullanılan kütüphaneler ve sınırlılıklar.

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
| **Sınıf Bazlı Hata / Karmaşıklık Analizi** | `results/figures/confusion_matrix_tfidf.png`, `results/error_analysis.json` |
| **Canlı Uygulama Demo Linki** | https://dogaldilisleme-pujxmymwagkurukrdhvgxa.streamlit.app |

---

## 8. Kaynakça / References

- **SciCite Dataset:** Arman Cohan, Waleed Ammar, Madeleine van Zuylen, and Field Cady (2019). *Structural Scaffolds for Citation Intent Classification in Scientific Publications*. NAACL-HLT 2019.
- **scikit-learn:** Fabian Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.
