"""Complete bilingual (Turkish / English) translations and UI presets for SciCite."""

from __future__ import annotations

from src.config import LABEL_META

SAMPLE_CITATIONS = [
    {
        "id": "bg_1",
        "expected": "background",
        "title_tr": "Arka Plan — Transformer Mimarisi",
        "title_en": "Background — Transformer Architecture",
        "section": "Introduction",
        "text": (
            "Self-attention mechanisms have become the dominant paradigm in sequence "
            "transduction and natural language understanding since their introduction "
            "by Vaswani et al. (2017)."
        ),
    },
    {
        "id": "method_1",
        "expected": "method",
        "title_tr": "Yöntem — Değerlendirme Metriği & Optimizasyon",
        "title_en": "Method — Algorithm & Protocol Adoption",
        "section": "Methods",
        "text": (
            "Following the preprocessing protocol of Devlin et al. (2019), we tokenize "
            "all scientific abstracts with WordPiece and optimize the network using "
            "AdamW with linear warmup."
        ),
    },
    {
        "id": "result_1",
        "expected": "result",
        "title_tr": "Sonuç — Performans Karşılaştırması",
        "title_en": "Result — Empirical Benchmark Comparison",
        "section": "Results",
        "text": (
            "Our proposed model achieves an 85.4% Macro F1 score on the test split, "
            "outperforming the bi-directional LSTM baseline reported by Cohan et al. "
            "(2019) by 3.6 percentage points."
        ),
    },
    {
        "id": "tricky_1",
        "expected": "result",
        "title_tr": "Zor Örnek — Bulgularla Uyum (Biyomedikal)",
        "title_en": "Tricky Case — Consistent Findings (Biomedical)",
        "section": "Discussion",
        "text": (
            "The elevated cytokine expression observed in our cohort is consistent "
            "with previous clinical findings in severe inflammatory responses "
            "(Smith et al., 2018)."
        ),
    },
]

TRANSLATIONS = {
    "tr": {
        "page_title": "SciCite | Akademik Atıf Amacı Sınıflandırma",
        "hero_badge": "NLP Dönem Projesi • SciCite & SciBERT",
        "hero_title": "Akademik Metinlerde Kaynak Gösterme Amacının Sınıflandırılması",
        "hero_subtitle": (
            "Bilimsel makalelerdeki atıf (citation) cümlelerini Arka Plan (Background), "
            "Yöntem (Method) ve Sonuç Karşılaştırma (Result) sınıflarına ayıran uçtan uca "
            "karşılaştırmalı Doğal Dil İşleme (NLP) sistemi."
        ),
        "lang_label": "Dil / Language",
        "sidebar_status_title": "Sistem ve Model Durumu",
        "sidebar_tfidf_ready": "TF-IDF + Lojistik Regresyon: Hazır",
        "sidebar_tfidf_missing": "TF-IDF + Lojistik Regresyon: Eğitilmedi",
        "sidebar_scibert_ready": "SciBERT (Fine-Tuned): Hazır",
        "sidebar_scibert_missing": "SciBERT (Fine-Tuned): Eğitilmedi",
        "sidebar_device": "Çıkarım Cihazı (Device)",
        "sidebar_quick_metrics": "Özet Test Performansı",
        "sidebar_legend_title": "Atıf Amacı Sınıfları (3 Sınıf)",
        "sidebar_footer": "Bilgisayar Mühendisliği — Doğal Dil İşleme (NLP) & TÜBİTAK 2209-A",
        # Tabs
        "tab_live": "Canlı Tahmin",
        "tab_compare": "Model Karşılaştırması & Metrikler",
        "tab_errors": "Hata Analizi",
        "tab_about": "Proje & Veri Hakkında",
        # Tab 1 - Live Prediction
        "live_header": "Etkileşimli Atıf Amacı Sınıflandırıcı (Live Demo)",
        "live_desc": (
            "İngilizce bir akademik atıf cümlesi girin veya aşağıdaki hazır örneklerden birini seçin. "
            "Sistem, **Baseline (TF-IDF + Lojistik Regresyon)** ile **İnce Ayarlı SciBERT** modellerini "
            "yan yana çalıştırarak olasılık dağılımlarını (Confidence Scores) karşılaştırır."
        ),
        "presets_label": "Hazır Akademik Örnek Cümleler:",
        "input_label": "Akademik Atıf Cümlesi (İngilizce / English Citation Sentence)",
        "input_placeholder": "Örn: We adopt the graph attention architecture proposed by Velickovic et al. (2018) to encode citation networks...",
        "btn_predict": "Atıf Amacını Sınıflandır",
        "btn_clear": "Temizle",
        "warn_empty": "Lütfen sınıflandırmak için bir akademik atıf cümlesi girin.",
        "models_missing_err": (
            "Eğitilmiş model dosyaları bulunamadı. Lütfen önce terminalde "
            "`python -m src.train_eval` komutunu çalıştırın."
        ),
        "agree_banner": "İki model de aynı sınıfta hemfikir (Model Agreement)",
        "disagree_banner": (
            "Modeller farklı tahmin üretti! Bağlamsal bilimsel anlamı yakalayan **SciBERT** "
            "genellikle örtük akademik ifadelerde daha güvenilirdir."
        ),
        "card_tfidf_title": "Baseline 2 — TF-IDF + Lojistik Regresyon",
        "card_tfidf_sub": "Geleneksel ML • 1–2 gram TF-IDF (10K özellik)",
        "card_scibert_title": "Gelişmiş Model — SciBERT (Fine-Tuned)",
        "card_scibert_sub": "Derin Öğrenme • allenai/scibert_scivocab_uncased",
        "predicted_class": "Tahmin Edilen Sınıf",
        "confidence": "Güven Skoru (Confidence)",
        "latency": "Çıkarım Süresi",
        "prob_chart_title": "Sınıf Olasılık Dağılımı (%)",
        "prob_axis_x": "Olasılık (%)",
        "class_guide_title": "Sınıf Tanımları ve Akademik Bağlam",
        # Tab 2 - Model Comparison
        "cmp_header": "Model Karşılaştırması ve Değerlendirme Metrikleri",
        "cmp_desc": (
            "Aynı SciCite test kümesi üzerinde değerlendirilen üç modelin (**Majority Class**, "
            "**TF-IDF + Lojistik Regresyon** ve **SciBERT**) doğruluk, Macro F1, Weighted F1 ve "
            "sınıf bazlı performans karşılaştırması."
        ),
        "kpi_best_macro": "En Yüksek Macro F1 (SciBERT)",
        "kpi_best_acc": "SciBERT Doğruluk (Accuracy)",
        "kpi_gain_tfidf": "SciBERT vs TF-IDF (Macro F1)",
        "kpi_test_size": "Test Kümesi Boyutu",
        "cmp_table_title": "Genel ve Sınıf Bazlı Karşılaştırma Tablosu",
        "col_model": "Model",
        "col_acc": "Doğruluk (Accuracy)",
        "col_macro_f1": "Macro F1",
        "col_weighted_f1": "Weighted F1",
        "col_train_time": "Eğitim Süresi (sn)",
        "chart_overall_title": "Genel Performans Metrikleri Karşılaştırması (%)",
        "chart_per_class_title": "Sınıf Bazlı F1 Skoru Karşılaştırması (%)",
        "chart_score_axis": "Skor (%)",
        "cm_section_title": "Karmaşıklık Matrisleri (Confusion Matrices)",
        "cm_tfidf_title": "TF-IDF + Lojistik Regresyon — Karmaşıklık Matrisi",
        "cm_scibert_title": "SciBERT (Fine-Tuned) — Karmaşıklık Matrisi",
        "cm_true_axis": "Gerçek Etiket (True Label)",
        "cm_pred_axis": "Tahmin Edilen Etiket (Predicted Label)",
        "per_class_detail_title": "Model Bazlı Detaylı Precision / Recall / F1 Raporu",
        "select_model_detail": "Detaylarını incelemek istediğiniz modeli seçin:",
        "col_class": "Sınıf",
        "col_precision": "Kesinlik (Precision)",
        "col_recall": "Duyarlılık (Recall)",
        "col_f1": "F1 Skoru",
        "col_support": "Örnek Sayısı (Support)",
        "pub_figures_expander": "Yüksek Çözünürlüklü Rapor Görselleri (300 DPI — TÜBİTAK 2209-A / GitHub)",
        "fig_caption_cmp": "model_comparison.png — Modellerin genel ve sınıf bazlı F1 karşılaştırması",
        "fig_caption_cm_tfidf": "confusion_matrix_tfidf.png — TF-IDF + LR Karmaşıklık Matrisi",
        "fig_caption_cm_scibert": "confusion_matrix_scibert.png — SciBERT Karmaşıklık Matrisi",
        # Tab 3 - Error Analysis
        "err_header": "Hata Analizi (Error Analysis — SciBERT)",
        "err_desc": (
            "SciBERT modelinin test kümesinde en yüksek güvenle yanlış sınıflandırdığı dikkat çekici "
            "örnekler, en sık karışan sınıf çiftleri ve bölüm bazlı (sectionName) hata dağılımları."
        ),
        "err_kpi_total": "Toplam Hatalı Tahmin",
        "err_kpi_rate": "Genel Hata Oranı",
        "err_kpi_top_pair": "En Sık Karışan Sınıf Çifti",
        "err_kpi_tfidf_saved": "TF-IDF'in Doğru Bildiği SciBERT Hataları",
        "err_pair_chart_title": "Hata Çiftlerine Göre Dağılım (Gerçek → Tahmin)",
        "err_section_chart_title": "Makale Bölümüne Göre Hata Oranı (%)",
        "err_count_axis": "Hata Sayısı",
        "err_rate_axis": "Hata Oranı (%)",
        "err_filters_title": "Örnekleri Filtrele",
        "filter_true": "Gerçek Etiket (True)",
        "filter_pred": "Tahmin Edilen Etiket (Pred)",
        "filter_pair": "Hata Çifti (Gerçek → Tahmin)",
        "filter_section": "Makale Bölümü (sectionName)",
        "filter_min_conf": "Minimum Tahmin Güveni (%)",
        "filter_all": "Tümü",
        "err_showing": "Filtreyle eşleşen örnek sayısı",
        "err_no_match": "Seçilen filtrelere uygun hatalı örnek bulunamadı. Filtreleri gevşetmeyi deneyin.",
        "err_table_title": "Filtrelenmiş Hata Örnekleri Tablosu",
        "err_cards_title": "Detaylı Hata İnceleme Kartları",
        "err_true_lbl": "Gerçek",
        "err_pred_lbl": "SciBERT Tahmini",
        "err_tfidf_lbl": "TF-IDF Tahmini",
        "err_section_lbl": "Bölüm",
        "err_note_lbl": "Dilbilimsel / Akademik Hata Yorumu",
        "err_tfidf_ok": "Doğru",
        "err_tfidf_wrong": "Yanlış",
        # Tab 4 - About
        "about_header": "Proje, Veri Kümesi ve Metodoloji Hakkında",
        "about_overview_title": "1. Proje Amacı ve Akademik Bağlam",
        "about_overview_body": (
            "Akademik literatürün hızla büyümesiyle birlikte, bir makalenin başka bir çalışmaya "
            "**neden** atıfta bulunduğunu otomatik olarak belirlemek (Citation Intent Classification); "
            "bilimsel arama motorları, literatür tarama asistanları ve atıf etkisi analizleri için kritik "
            "önem taşır. Bu proje, **SciCite** veri kümesi (Cohan vd., NAACL 2019) üzerinde basit taban "
            "çizgisinden geleneksel makine öğrenmesine ve alan-özgü Transformer (SciBERT) ince ayarına "
            "uzanan tam tekrarlanabilir bir deneysel karşılaştırma sunar."
        ),
        "about_dataset_title": "2. SciCite Veri Kümesi Özellikleri",
        "about_dataset_body": (
            "**allenai/scicite** veri kümesi, Bilgisayar Bilimleri ve Tıp/Biyomedikal alanlarındaki "
            "hakemli makalelerden derlenmiş **10.969** atıf cümlesi içerir. Her cümle 3 işlevsel sınıftan "
            "birine etiketlenmiştir: `background` (Arka Plan Bilgisi), `method` (Yöntem Kullanımı) ve "
            "`result` (Sonuç Karşılaştırma)."
        ),
        "dist_chart_title": "SciCite Veri Kümesi — Bölüm ve Sınıf Dağılımı",
        "split_train": "Eğitim (Train)",
        "split_val": "Doğrulama (Validation)",
        "split_test": "Test",
        "col_split": "Veri Ayrımı (Split)",
        "col_total": "Toplam",
        "col_avg_words": "Ort. Kelime Sayısı",
        "about_method_title": "3. Modelleme Mimarisi ve Deneysel Kurulum",
        "about_method_body": (
            "- **Baseline 1 — Majority Class (`DummyClassifier`):** Veri kümesindeki sınıf dengesizliğinin "
            "alt sınırını belirlemek için her örnekte en sık sınıfı (`background`) tahmin eder.\n"
            "- **Baseline 2 — TF-IDF + Lojistik Regresyon:** `TfidfVectorizer(max_features=10000, ngram_range=(1,2), stop_words='english')` "
            "ile çıkarılan sözcüksel n-gram öznitelikleri üzerinde `class_weight='balanced'` parametreli "
            "Lojistik Regresyon eğitilir.\n"
            "- **Gelişmiş Model — SciBERT (`allenai/scibert_scivocab_uncased`):** 1.14 milyon bilimsel makale "
            "üzerinde önceden eğitilmiş alan-özgü BERT mimarisi, HuggingFace `Trainer` ile SciCite üzerinde "
            "fine-tune edilir ve doğrulama kümesinde en yüksek **Macro F1** skorunu veren ağırlıklar seçilir."
        ),
        "about_stack_title": "4. Kullanılan Kütüphaneler ve Donanım Özeti",
        "about_limits_title": "5. Sınırlılıklar ve Gelecek Çalışmalar (TÜBİTAK 2209-A Perspektifi)",
        "about_limits_body": (
            "- **Sınıf Dengesizliği (Class Imbalance):** `result` sınıfı veri kümesinin yalnızca ~%13'ünü oluşturduğu için "
            "Macro F1 metriği temel değerlendirme ölçütü olarak benimsenmiştir.\n"
            "- **Tek Cümle Bağlamı:** Mevcut modeller yalnızca atıf cümlesini girdi olarak alır; önceki/sonraki "
            "cümlelerin ve makale bölüm adının (`sectionName`) modele girdi olarak eklenmesi özellikle "
            "`background ↔ method` karışıklığını azaltabilir.\n"
            "- **Türkçe Bilimsel Literatür Genişlemesi:** SciCite yalnızca İngilizce akademik metinlerden oluşur. "
            "Gelecek çalışmalarda DergiPark / TR Dizin makalelerinden Türkçe atıf veri kümesi oluşturularak "
            "**BERTurk / ConvBERTurk** ve çok dilli (**XLM-RoBERTa**) modellerle çapraz dil aktarımı (cross-lingual transfer) "
            "araştırılabilir."
        ),
        "fig_caption_dist": "class_distribution.png — SciCite Eğitim/Doğrulama/Test Sınıf Dağılımı",
        "data_missing_err": "Sonuç dosyaları bulunamadı (`results/metrics.json`). Lütfen önce pipeline'ı çalıştırın.",
        "model_names": {
            "majority": "Çoğunluk Sınıfı (Majority Baseline)",
            "tfidf_lr": "TF-IDF + Lojistik Regresyon",
            "scibert": "SciBERT (Fine-Tuned)",
        },
    },
    "en": {
        "page_title": "SciCite | Citation Intent Classification",
        "hero_badge": "NLP Term Project • SciCite & SciBERT",
        "hero_title": "Citation Intent Classification in Academic Texts",
        "hero_subtitle": (
            "An end-to-end comparative Natural Language Processing (NLP) system that classifies "
            "scientific citation sentences into Background Information, Method Usage, and Result Comparison."
        ),
        "lang_label": "Language / Dil",
        "sidebar_status_title": "System & Model Status",
        "sidebar_tfidf_ready": "TF-IDF + Logistic Regression: Ready",
        "sidebar_tfidf_missing": "TF-IDF + Logistic Regression: Not Trained",
        "sidebar_scibert_ready": "SciBERT (Fine-Tuned): Ready",
        "sidebar_scibert_missing": "SciBERT (Fine-Tuned): Not Trained",
        "sidebar_device": "Inference Device",
        "sidebar_quick_metrics": "Headline Test Performance",
        "sidebar_legend_title": "Citation Intent Classes (3 Classes)",
        "sidebar_footer": "Computer Engineering — Natural Language Processing (NLP) & TÜBİTAK 2209-A",
        # Tabs
        "tab_live": "Live Prediction",
        "tab_compare": "Model Comparison & Metrics",
        "tab_errors": "Error Analysis",
        "tab_about": "About Project & Dataset",
        # Tab 1 - Live Prediction
        "live_header": "Interactive Citation Intent Classifier (Live Demo)",
        "live_desc": (
            "Enter an English academic citation sentence or pick one of the curated presets below. "
            "Both **Baseline (TF-IDF + Logistic Regression)** and **Fine-Tuned SciBERT** run side by side "
            "to compare predicted intent and class probability distributions (Confidence Scores)."
        ),
        "presets_label": "Curated Academic Citation Presets:",
        "input_label": "Academic Citation Sentence (English)",
        "input_placeholder": "e.g., We adopt the graph attention architecture proposed by Velickovic et al. (2018) to encode citation networks...",
        "btn_predict": "Classify Citation Intent",
        "btn_clear": "Clear",
        "warn_empty": "Please enter an academic citation sentence before running classification.",
        "models_missing_err": (
            "Trained model artifacts were not found. Please run `python -m src.train_eval` first."
        ),
        "agree_banner": "Both models agree on the predicted citation intent (Model Agreement)",
        "disagree_banner": (
            "Models disagree on this citation! **SciBERT**, pre-trained on scientific literature, "
            "is generally more reliable on implicit or nuanced academic phrasing."
        ),
        "card_tfidf_title": "Baseline 2 — TF-IDF + Logistic Regression",
        "card_tfidf_sub": "Traditional ML • 1–2 gram TF-IDF (10K features)",
        "card_scibert_title": "Advanced Model — SciBERT (Fine-Tuned)",
        "card_scibert_sub": "Deep Learning • allenai/scibert_scivocab_uncased",
        "predicted_class": "Predicted Intent",
        "confidence": "Confidence Score",
        "latency": "Inference Latency",
        "prob_chart_title": "Class Probability Distribution (%)",
        "prob_axis_x": "Probability (%)",
        "class_guide_title": "Class Definitions & Academic Context",
        # Tab 2 - Model Comparison
        "cmp_header": "Model Comparison & Evaluation Metrics",
        "cmp_desc": (
            "Head-to-head evaluation of **Majority Class**, **TF-IDF + Logistic Regression**, and "
            "**Fine-Tuned SciBERT** on the exact same SciCite test split across Accuracy, Macro F1, "
            "Weighted F1, and per-class F1 scores."
        ),
        "kpi_best_macro": "Best Macro F1 (SciBERT)",
        "kpi_best_acc": "SciBERT Test Accuracy",
        "kpi_gain_tfidf": "SciBERT vs TF-IDF (Macro F1)",
        "kpi_test_size": "Test Set Size",
        "cmp_table_title": "Overall & Per-Class Benchmark Table",
        "col_model": "Model",
        "col_acc": "Accuracy",
        "col_macro_f1": "Macro F1",
        "col_weighted_f1": "Weighted F1",
        "col_train_time": "Train Time (s)",
        "chart_overall_title": "Overall Test Metrics Comparison (%)",
        "chart_per_class_title": "Per-Class F1 Score Comparison (%)",
        "chart_score_axis": "Score (%)",
        "cm_section_title": "Confusion Matrices",
        "cm_tfidf_title": "TF-IDF + Logistic Regression — Confusion Matrix",
        "cm_scibert_title": "SciBERT (Fine-Tuned) — Confusion Matrix",
        "cm_true_axis": "True Label",
        "cm_pred_axis": "Predicted Label",
        "per_class_detail_title": "Detailed Per-Class Precision / Recall / F1 Breakdown",
        "select_model_detail": "Select model to inspect detailed per-class metrics:",
        "col_class": "Class",
        "col_precision": "Precision",
        "col_recall": "Recall",
        "col_f1": "F1 Score",
        "col_support": "Support",
        "pub_figures_expander": "Publication-Grade Figures (300 DPI — Report & GitHub Ready)",
        "fig_caption_cmp": "model_comparison.png — Overall & Per-Class F1 Benchmark",
        "fig_caption_cm_tfidf": "confusion_matrix_tfidf.png — TF-IDF + LR Confusion Matrix",
        "fig_caption_cm_scibert": "confusion_matrix_scibert.png — SciBERT Confusion Matrix",
        # Tab 3 - Error Analysis
        "err_header": "Error Analysis (SciBERT Misclassifications)",
        "err_desc": (
            "Curated high-confidence SciBERT misclassifications from the test set, confusion-pair "
            "frequencies, and section-level (`sectionName`) error patterns."
        ),
        "err_kpi_total": "Total Misclassifications",
        "err_kpi_rate": "Overall Error Rate",
        "err_kpi_top_pair": "Most Frequent Confusion Pair",
        "err_kpi_tfidf_saved": "SciBERT Errors Corrected by TF-IDF",
        "err_pair_chart_title": "Error Distribution by Confusion Pair (True → Pred)",
        "err_section_chart_title": "Error Rate by Paper Section (%)",
        "err_count_axis": "Error Count",
        "err_rate_axis": "Error Rate (%)",
        "err_filters_title": "Filter Error Examples",
        "filter_true": "True Label",
        "filter_pred": "Predicted Label",
        "filter_pair": "Error Pair (True → Pred)",
        "filter_section": "Paper Section (sectionName)",
        "filter_min_conf": "Minimum Prediction Confidence (%)",
        "filter_all": "All",
        "err_showing": "Matching error examples",
        "err_no_match": "No error examples match the active filters. Try relaxing one or more criteria.",
        "err_table_title": "Filtered Misclassifications Table",
        "err_cards_title": "Detailed Error Inspection Cards",
        "err_true_lbl": "True",
        "err_pred_lbl": "SciBERT Pred",
        "err_tfidf_lbl": "TF-IDF Pred",
        "err_section_lbl": "Section",
        "err_note_lbl": "Linguistic / Academic Error Interpretation",
        "err_tfidf_ok": "Correct",
        "err_tfidf_wrong": "Wrong",
        # Tab 4 - About
        "about_header": "About Project, Dataset & Methodology",
        "about_overview_title": "1. Project Motivation & Academic Context",
        "about_overview_body": (
            "As scientific literature grows exponentially, automatically identifying **why** a paper "
            "cites a prior study (Citation Intent Classification) enables smarter literature search, "
            "automated survey generation, and nuanced bibliometric impact analysis. This project "
            "provides a fully reproducible benchmark on **SciCite** (Cohan et al., NAACL 2019), "
            "progressing from a majority-class baseline to TF-IDF + Logistic Regression and "
            "domain-specific SciBERT fine-tuning."
        ),
        "about_dataset_title": "2. SciCite Dataset Characteristics",
        "about_dataset_body": (
            "The **allenai/scicite** corpus contains **10,969** citation sentences extracted from "
            "Computer Science and Biomedical/Medicine research papers. Each citation sentence is "
            "annotated with one of three functional intents: `background` (Background Information), "
            "`method` (Method Usage), and `result` (Result Comparison)."
        ),
        "dist_chart_title": "SciCite Dataset — Split & Class Distribution",
        "split_train": "Train",
        "split_val": "Validation",
        "split_test": "Test",
        "col_split": "Split",
        "col_total": "Total",
        "col_avg_words": "Avg. Word Length",
        "about_method_title": "3. Modeling Architecture & Experimental Setup",
        "about_method_body": (
            "- **Baseline 1 — Majority Class (`DummyClassifier`):** Always predicts the most frequent "
            "class (`background`), establishing a lower bound under class imbalance.\n"
            "- **Baseline 2 — TF-IDF + Logistic Regression:** Extracts unigram & bigram TF-IDF features "
            "(`max_features=10000`, `stop_words='english'`) and trains a `class_weight='balanced'` "
            "Logistic Regression classifier.\n"
            "- **Advanced Model — SciBERT (`allenai/scibert_scivocab_uncased`):** Pre-trained on 1.14M "
            "scientific papers from Semantic Scholar, fine-tuned with HuggingFace `Trainer`, selecting "
            "the checkpoint with the highest validation **Macro F1**."
        ),
        "about_stack_title": "4. Tech Stack & Training Environment Summary",
        "about_limits_title": "5. Limitations & Future Work",
        "about_limits_body": (
            "- **Class Imbalance:** Because `result` comprises only ~13% of citations, **Macro F1** is "
            "used as the primary model-selection and reporting metric alongside Accuracy.\n"
            "- **Single-Sentence Context:** Models currently inspect only the citing sentence; adding "
            "surrounding context sentences and paper `sectionName` metadata can further reduce "
            "`background ↔ method` ambiguity.\n"
            "- **Turkish Scientific Corpus Extension:** SciCite covers English articles only. Future work "
            "(aligned with TÜBİTAK 2209-A) can curate a Turkish academic citation corpus from DergiPark / "
            "TR Dizin and benchmark **BERTurk** and cross-lingual **XLM-RoBERTa** transfer."
        ),
        "fig_caption_dist": "class_distribution.png — SciCite Train/Validation/Test Class Distribution",
        "data_missing_err": "Result artifacts not found (`results/metrics.json`). Please run the pipeline first.",
        "model_names": {
            "majority": "Majority Class (Dummy)",
            "tfidf_lr": "TF-IDF + Logistic Regression",
            "scibert": "SciBERT (Fine-Tuned)",
        },
    },
}


def t(lang: str, key: str):
    """Fetch localized string for `lang` ('tr' or 'en')."""
    return TRANSLATIONS.get(lang, TRANSLATIONS["tr"])[key]


def format_label(label: str, lang: str, bilingual: bool = True) -> str:
    """Format class label with optional bilingual parenthetical."""
    meta = LABEL_META[label]
    if bilingual:
        return meta["bilingual_tr"] if lang == "tr" else meta["bilingual_en"]
    return meta["tr_full"] if lang == "tr" else meta["en_full"]


def format_label_short(label: str, lang: str) -> str:
    meta = LABEL_META[label]
    return f"{meta['tr']} ({meta['en']})" if lang == "tr" else f"{meta['en']} ({meta['tr']})"


def label_description(label: str, lang: str) -> str:
    meta = LABEL_META[label]
    return meta["desc_tr"] if lang == "tr" else meta["desc_en"]
