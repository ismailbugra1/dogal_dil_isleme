"""Training & evaluation pipeline for SciCite Citation Intent Classification.

Trains and evaluates two models on the exact same SciCite test split:
  1. Baseline (Majority Class): DummyClassifier(strategy='most_frequent')
  2. Main Model (Traditional ML): TF-IDF (1-2 grams, 10k) + Balanced LogisticRegression
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import (
    LABELS,
    LR_MAX_ITER,
    MAJORITY_MODEL_PATH,
    PREDICTIONS_PATH,
    RANDOM_SEED,
    TFIDF_MAX_FEATURES,
    TFIDF_MODEL_PATH,
    TFIDF_NGRAM_RANGE,
    TRAINING_META_PATH,
    ensure_directories,
)
from src.data_loader import load_scicite_splits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("scicite.train_eval")


def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _stratified_subset(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples <= 0 or len(df) <= max_samples:
        return df.reset_index(drop=True)
    parts = []
    counts = df["label_id"].value_counts()
    for label_id, cnt in counts.items():
        n_take = max(1, int(round((cnt / len(df)) * max_samples)))
        sub = df[df["label_id"] == label_id]
        parts.append(sub.sample(n=min(len(sub), n_take), random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def train_majority_baseline(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train Baseline: DummyClassifier(strategy='most_frequent')."""
    logger.info("=== Training Baseline: Majority Class (DummyClassifier) ===")
    t0 = time.perf_counter()
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(train_df["text"], train_df["label_id"])
    elapsed = time.perf_counter() - t0

    joblib.dump(clf, MAJORITY_MODEL_PATH)
    logger.info("Saved Majority Baseline -> %s (%.3fs)", MAJORITY_MODEL_PATH, elapsed)

    preds = clf.predict(test_df["text"])
    probs_raw = clf.predict_proba(test_df["text"])
    probs = np.zeros((len(test_df), len(LABELS)), dtype=np.float64)
    for col_idx, cls_id in enumerate(clf.classes_):
        probs[:, int(cls_id)] = probs_raw[:, col_idx]
    return preds.astype(int), probs, round(elapsed, 3)


def train_tfidf_logreg(
    train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train Main Model: TF-IDF (1-2 grams, 10k features) + Balanced LogisticRegression."""
    logger.info("=== Training Main Model: TF-IDF + Logistic Regression ===")
    t0 = time.perf_counter()
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=TFIDF_MAX_FEATURES,
                    ngram_range=TFIDF_NGRAM_RANGE,
                    stop_words="english",
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=LR_MAX_ITER,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(train_df["text"], train_df["label_id"])
    elapsed = time.perf_counter() - t0

    joblib.dump(pipeline, TFIDF_MODEL_PATH)
    logger.info("Saved TF-IDF + LR model -> %s (%.3fs)", TFIDF_MODEL_PATH, elapsed)

    preds = pipeline.predict(test_df["text"])
    probs = pipeline.predict_proba(test_df["text"])
    return preds.astype(int), probs.astype(np.float64), round(elapsed, 3)


def run_training_pipeline(
    subset: int = 0,
    seed: int = RANDOM_SEED,
    run_analysis_after: bool = True,
) -> Path:
    """Execute end-to-end training & test prediction export for both models."""
    ensure_directories()
    seed_everything(seed)

    train_df, val_df, test_df, _ = load_scicite_splits()
    if subset and subset > 0:
        logger.warning("Running in SUBSET mode (train=%d)", subset)
        train_df = _stratified_subset(train_df, subset, seed)
        val_df = _stratified_subset(val_df, max(150, subset // 5), seed)
        test_df = _stratified_subset(test_df, max(300, subset // 3), seed)

    maj_preds, maj_probs, maj_time = train_majority_baseline(train_df, test_df)
    tfidf_preds, tfidf_probs, tfidf_time = train_tfidf_logreg(train_df, test_df, seed=seed)

    pred_df = test_df[["id", "text", "section_name", "label", "label_id"]].copy().reset_index(drop=True)
    pred_df["majority_pred"] = maj_preds
    pred_df["tfidf_pred"] = tfidf_preds

    for idx, cls_name in enumerate(LABELS):
        pred_df[f"majority_prob_{cls_name}"] = maj_probs[:, idx]
        pred_df[f"tfidf_prob_{cls_name}"] = tfidf_probs[:, idx]

    pred_df.to_parquet(PREDICTIONS_PATH, index=False)
    logger.info("Saved unified test predictions -> %s", PREDICTIONS_PATH)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "subset_mode": bool(subset and subset > 0),
        "train_samples": int(len(train_df)),
        "validation_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "hyperparameters": {
            "majority": {"strategy": "most_frequent"},
            "tfidf_lr": {
                "max_features": TFIDF_MAX_FEATURES,
                "ngram_range": list(TFIDF_NGRAM_RANGE),
                "stop_words": "english",
                "sublinear_tf": True,
                "classifier": f"LogisticRegression(max_iter={LR_MAX_ITER}, class_weight='balanced')",
            },
        },
        "training_seconds": {
            "majority": maj_time,
            "tfidf_lr": tfidf_time,
        },
    }
    TRAINING_META_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved training metadata -> %s", TRAINING_META_PATH)

    if run_analysis_after:
        from src.analysis import run_full_analysis

        run_full_analysis()

    return PREDICTIONS_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Majority Baseline and TF-IDF + Logistic Regression on SciCite."
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=0,
        help="Optional train subset size for quick smoke tests (0 = full dataset).",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed (default: 42).")
    parser.add_argument(
        "--no-analysis",
        action="store_true",
        help="Skip running src.analysis automatically after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_training_pipeline(
        subset=args.subset,
        seed=args.seed,
        run_analysis_after=not args.no_analysis,
    )


if __name__ == "__main__":
    main()
