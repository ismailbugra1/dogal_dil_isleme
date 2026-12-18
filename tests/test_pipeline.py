"""Automated verification tests for the SciCite NLP pipeline and bilingual UI."""

from __future__ import annotations

import json

import pandas as pd

from src.config import (
    DATASET_STATS_PATH,
    ERROR_ANALYSIS_PATH,
    FIGURES_DIR,
    LABELS,
    MAJORITY_MODEL_PATH,
    METRICS_PATH,
    PREDICTIONS_PATH,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    TFIDF_MODEL_PATH,
)
from src.i18n import SAMPLE_CITATIONS, TRANSLATIONS, format_label, t
from src.inference import SciCitePredictor


def test_bilingual_i18n_key_parity() -> None:
    tr_keys = set(TRANSLATIONS["tr"].keys())
    en_keys = set(TRANSLATIONS["en"].keys())
    assert tr_keys == en_keys, f"Mismatched i18n keys: {tr_keys ^ en_keys}"
    for lbl in LABELS:
        assert lbl in format_label(lbl, "en").lower()
        assert format_label(lbl, "tr") != format_label(lbl, "en")
    assert len(SAMPLE_CITATIONS) >= 3
    assert t("tr", "tab_live") != t("en", "tab_live")


def test_cached_dataset_and_stats() -> None:
    for split in ("train", "validation", "test"):
        path = PROCESSED_DATA_DIR / f"{split}.parquet"
        assert path.exists(), f"Missing cached split: {path}"
        df = pd.read_parquet(path)
        assert len(df) > 0
        assert {"text", "label", "label_id", "section_name"}.issubset(df.columns)
        assert set(df["label"].unique()).issubset(set(LABELS))

    assert DATASET_STATS_PATH.exists()
    stats = json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8"))
    assert stats["total_samples"] > 10000


def test_saved_models_and_live_inference() -> None:
    assert MAJORITY_MODEL_PATH.exists()
    assert TFIDF_MODEL_PATH.exists()

    predictor = SciCitePredictor()
    assert predictor.has_tfidf

    sample = (
        "We adopt the AdamW optimization scheme proposed by Loshchilov and Hutter (2019) "
        "to optimize model weights."
    )
    res = predictor.predict(sample)
    assert res.predicted_label in LABELS
    assert 0.0 <= res.confidence <= 1.0
    assert abs(sum(res.probabilities.values()) - 1.0) < 1e-4


def test_metrics_figures_and_error_analysis() -> None:
    assert PREDICTIONS_PATH.exists()
    assert METRICS_PATH.exists()
    assert ERROR_ANALYSIS_PATH.exists()

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert set(metrics["models"].keys()) == {"majority", "tfidf_lr"}
    maj_f1 = metrics["models"]["majority"]["macro_f1"]
    tfidf_f1 = metrics["models"]["tfidf_lr"]["macro_f1"]
    assert tfidf_f1 > maj_f1, f"Unexpected Macro F1 order: {maj_f1}, {tfidf_f1}"

    expected_figs = [
        "class_distribution.png",
        "model_comparison.png",
        "confusion_matrix_tfidf.png",
    ]
    for fig_name in expected_figs:
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.exists() and fig_path.stat().st_size > 10_000, f"Invalid figure: {fig_path}"

    err = json.loads(ERROR_ANALYSIS_PATH.read_text(encoding="utf-8"))
    assert err["model_analyzed"] == "tfidf_lr"
    assert 15 <= len(err["examples"]) <= 20
    for ex in err["examples"]:
        assert ex["true_label"] != ex["pred_label"]
        assert ex["analysis_tr"] and ex["analysis_en"]


def test_no_scibert_references_remain() -> None:
    files_to_check = [
        PROJECT_ROOT / "app.py",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "run_pipeline.py",
        METRICS_PATH,
        ERROR_ANALYSIS_PATH,
        *list((PROJECT_ROOT / "src").glob("*.py")),
    ]
    for path in files_to_check:
        text = path.read_text(encoding="utf-8").lower()
        assert "scibert" not in text, f"Unexpected 'scibert' reference found in {path}"
