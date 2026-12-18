"""Central configuration, paths, and bilingual label metadata for SciCite NLP."""

from pathlib import Path

# Project root & directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
SCIBERT_MODEL_DIR = MODELS_DIR / "scibert_scicite"
TFIDF_MODEL_PATH = MODELS_DIR / "tfidf_lr.joblib"
MAJORITY_MODEL_PATH = MODELS_DIR / "majority_baseline.joblib"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Key artifact paths
DATASET_STATS_PATH = RESULTS_DIR / "dataset_stats.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"
PREDICTIONS_PATH = RESULTS_DIR / "test_predictions.parquet"
ERROR_ANALYSIS_PATH = RESULTS_DIR / "error_analysis.json"
TRAINING_META_PATH = RESULTS_DIR / "training_metadata.json"

# Reproducibility
RANDOM_SEED = 42

# Canonical label ordering (used uniformly across all models, metrics, and UI)
LABELS = ["background", "method", "result"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

# Bilingual label metadata & visual palette
LABEL_META = {
    "background": {
        "en": "Background",
        "en_full": "Background Information",
        "tr": "Arka Plan",
        "tr_full": "Arka Plan Bilgisi",
        "bilingual_tr": "Arka Plan Bilgisi (Background)",
        "bilingual_en": "Background (Arka Plan Bilgisi)",
        "color": "#3B82F6",
        "soft_bg": "rgba(59, 130, 246, 0.14)",
        "desc_tr": (
            "Atıf yapılan çalışma; araştırma bağlamını, literatür özetini, "
            "temel kavramları veya problemin motivasyonunu desteklemek için kullanılır."
        ),
        "desc_en": (
            "The cited paper provides relevant domain context, prior literature "
            "overview, foundational concepts, or problem motivation."
        ),
    },
    "method": {
        "en": "Method",
        "en_full": "Method Usage",
        "tr": "Yöntem",
        "tr_full": "Yöntem Kullanımı",
        "bilingual_tr": "Yöntem Kullanımı (Method)",
        "bilingual_en": "Method (Yöntem Kullanımı)",
        "color": "#10B981",
        "soft_bg": "rgba(16, 185, 129, 0.14)",
        "desc_tr": (
            "Atıf yapılan çalışmanın algoritması, veri kümesi, aracı, metriği "
            "veya deneysel protokolü mevcut araştırmada doğrudan kullanılır ya da uyarlanır."
        ),
        "desc_en": (
            "The current work directly adopts, adapts, or applies a method, "
            "algorithm, tool, dataset, or experimental protocol from the cited paper."
        ),
    },
    "result": {
        "en": "Result",
        "en_full": "Result Comparison",
        "tr": "Sonuç",
        "tr_full": "Sonuç Karşılaştırma",
        "bilingual_tr": "Sonuç Karşılaştırma (Result)",
        "bilingual_en": "Result Comparison (Sonuç Karşılaştırma)",
        "color": "#F59E0B",
        "soft_bg": "rgba(245, 158, 11, 0.14)",
        "desc_tr": (
            "Mevcut çalışmanın deneysel bulguları, atıf yapılan çalışmanın "
            "sonuçlarıyla karşılaştırılır, doğrulanır veya çelişkileri tartışılır."
        ),
        "desc_en": (
            "The current paper compares, contrasts, corroborates, or extends "
            "its empirical findings against the results of the cited study."
        ),
    },
}

# Pretrained Transformer checkpoint
SCIBERT_CHECKPOINT = "allenai/scibert_scivocab_uncased"

# Public GitHub Release asset URL for cloud auto-download of fine-tuned SciBERT weights
SCIBERT_RELEASE_URL = (
    "https://github.com/ismailbugra1/dogal_dil_isleme/releases/download/v1.0/scibert_scicite.zip"
)

# Default training hyperparameters (tuned for 4GB+ GPU and CPU fallback)
DEFAULT_MAX_LENGTH = 160
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 3
DEFAULT_LR = 2e-5
DEFAULT_WEIGHT_DECAY = 0.01


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
