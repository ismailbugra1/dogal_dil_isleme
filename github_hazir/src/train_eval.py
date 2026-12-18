"""Training & evaluation pipeline for SciCite Citation Intent Classification.

Trains and evaluates three models on the exact same SciCite test split:
  1. Baseline 1 (Majority Class): DummyClassifier(strategy='most_frequent')
  2. Baseline 2 (Traditional ML): TF-IDF (1-2 grams, 10k) + Balanced LogisticRegression
  3. Advanced Model (Deep Learning): Fine-tuned SciBERT (allenai/scibert_scivocab_uncased)

Supports automatic device selection (CUDA / MPS / CPU) and CLI overrides for
epochs, batch size, max length, and subset size for fast CPU testing.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_WEIGHT_DECAY,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    MAJORITY_MODEL_PATH,
    MODELS_DIR,
    PREDICTIONS_PATH,
    RANDOM_SEED,
    SCIBERT_CHECKPOINT,
    SCIBERT_MODEL_DIR,
    TFIDF_MODEL_PATH,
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
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def resolve_device(requested: str = "auto") -> Tuple[str, str]:
    """Select computation device automatically or honor explicit CLI choice."""
    req = requested.lower().strip()
    if req == "auto":
        if torch.cuda.is_available():
            try:
                # Verify CUDA kernel execution works with installed driver
                _ = torch.zeros(1, device="cuda") + 1
                return "cuda", torch.cuda.get_device_name(0)
            except Exception as exc:
                logger.warning("CUDA reported available but failed runtime check: %s", exc)
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps", "Apple Silicon MPS"
        return "cpu", "CPU"
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return "cuda", torch.cuda.get_device_name(0)
    if req == "mps":
        return "mps", "Apple Silicon MPS"
    return "cpu", "CPU"


def _stratified_subset(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples <= 0 or len(df) <= max_samples:
        return df.reset_index(drop=True)
    # Stratified sample preserving class proportions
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
    """Train Baseline 1: DummyClassifier(strategy='most_frequent')."""
    logger.info("=== Training Baseline 1: Majority Class (DummyClassifier) ===")
    t0 = time.perf_counter()
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(train_df["text"], train_df["label_id"])
    elapsed = time.perf_counter() - t0

    joblib.dump(clf, MAJORITY_MODEL_PATH)
    logger.info("Saved Majority Baseline -> %s (%.2fs)", MAJORITY_MODEL_PATH, elapsed)

    preds = clf.predict(test_df["text"])
    probs_raw = clf.predict_proba(test_df["text"])
    probs = np.zeros((len(test_df), len(LABELS)), dtype=np.float64)
    for col_idx, cls_id in enumerate(clf.classes_):
        probs[:, int(cls_id)] = probs_raw[:, col_idx]
    return preds.astype(int), probs, round(elapsed, 3)


def train_tfidf_logreg(
    train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Train Baseline 2: TF-IDF (1-2 grams, 10k features) + Balanced LogisticRegression."""
    logger.info("=== Training Baseline 2: TF-IDF + Logistic Regression ===")
    t0 = time.perf_counter()
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    C=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(train_df["text"], train_df["label_id"])
    elapsed = time.perf_counter() - t0

    joblib.dump(pipeline, TFIDF_MODEL_PATH)
    logger.info("Saved TF-IDF + LR model -> %s (%.2fs)", TFIDF_MODEL_PATH, elapsed)

    preds = pipeline.predict(test_df["text"])
    probs = pipeline.predict_proba(test_df["text"])
    return preds.astype(int), probs.astype(np.float64), round(elapsed, 3)


def _compute_hf_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "weighted_f1": float(f1_score(labels, preds, average="weighted")),
    }


def train_scibert(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: str,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    max_length: int = DEFAULT_MAX_LENGTH,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, float, list[dict]]:
    """Fine-tune `allenai/scibert_scivocab_uncased` using HuggingFace Trainer."""
    logger.info(
        "=== Training Advanced Model: SciBERT (%s) on %s ===",
        SCIBERT_CHECKPOINT,
        device,
    )
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(SCIBERT_CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(
        SCIBERT_CHECKPOINT,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    def _make_hf_ds(df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_pandas(df[["text", "label_id"]].rename(columns={"label_id": "labels"}))

        def tokenize_fn(batch):
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=max_length,
            )

        return ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    train_ds = _make_hf_ds(train_df)
    val_ds = _make_hf_ds(val_df)
    test_ds = _make_hf_ds(test_df)

    tmp_ckpt_dir = MODELS_DIR / "_scibert_checkpoints"
    if tmp_ckpt_dir.exists():
        shutil.rmtree(tmp_ckpt_dir)

    use_fp16 = device == "cuda"
    use_cpu = device == "cpu"

    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict = {
        "output_dir": str(tmp_ckpt_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": max(batch_size * 2, 32),
        "learning_rate": lr,
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "logging_steps": 50,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 1,
        "fp16": use_fp16,
        "seed": seed,
        "data_seed": seed,
        "report_to": "none",
        "dataloader_num_workers": 0,
    }
    if "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = 0.1
    if "eval_strategy" in ta_sig:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"
    if "use_cpu" in ta_sig:
        ta_kwargs["use_cpu"] = use_cpu
    elif "no_cuda" in ta_sig:
        ta_kwargs["no_cuda"] = use_cpu

    training_args = TrainingArguments(**ta_kwargs)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=_compute_hf_metrics,
    )

    trainer.train()
    elapsed = time.perf_counter() - t0

    # Save best model & tokenizer in standard HuggingFace format
    if SCIBERT_MODEL_DIR.exists():
        shutil.rmtree(SCIBERT_MODEL_DIR)
    SCIBERT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(SCIBERT_MODEL_DIR))
    tokenizer.save_pretrained(str(SCIBERT_MODEL_DIR))
    logger.info("Saved best fine-tuned SciBERT -> %s (%.1fs)", SCIBERT_MODEL_DIR, elapsed)

    # Clean up temporary intermediate checkpoints to keep repo tidy
    if tmp_ckpt_dir.exists():
        shutil.rmtree(tmp_ckpt_dir)

    # Evaluate on test set
    test_out = trainer.predict(test_ds)
    logits = test_out.predictions
    probs = softmax(logits, axis=-1)
    preds = np.argmax(probs, axis=-1)

    # Extract concise epoch evaluation history
    eval_history = [
        entry
        for entry in trainer.state.log_history
        if "eval_macro_f1" in entry or "eval_loss" in entry
    ]
    return preds.astype(int), probs.astype(np.float64), round(elapsed, 2), eval_history


def run_training_pipeline(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    max_length: int = DEFAULT_MAX_LENGTH,
    subset: int = 0,
    device_arg: str = "auto",
    seed: int = RANDOM_SEED,
    run_analysis_after: bool = True,
) -> Path:
    """Execute end-to-end training & test prediction export for all 3 models."""
    ensure_directories()
    seed_everything(seed)

    device, device_name = resolve_device(device_arg)
    logger.info("Selected compute device: %s (%s)", device, device_name)

    train_df, val_df, test_df, _ = load_scicite_splits()
    if subset and subset > 0:
        logger.warning("Running in SUBSET mode (train=%d, val=%d, test=%d)", subset, max(150, subset // 5), max(300, subset // 3))
        train_df = _stratified_subset(train_df, subset, seed)
        val_df = _stratified_subset(val_df, max(150, subset // 5), seed)
        test_df = _stratified_subset(test_df, max(300, subset // 3), seed)

    maj_preds, maj_probs, maj_time = train_majority_baseline(train_df, test_df)
    tfidf_preds, tfidf_probs, tfidf_time = train_tfidf_logreg(train_df, test_df, seed=seed)
    sci_preds, sci_probs, sci_time, sci_history = train_scibert(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_length=max_length,
        seed=seed,
    )

    # Build unified test prediction artifact
    pred_df = test_df[["id", "text", "section_name", "label", "label_id"]].copy().reset_index(drop=True)
    pred_df["majority_pred"] = maj_preds
    pred_df["tfidf_pred"] = tfidf_preds
    pred_df["scibert_pred"] = sci_preds

    for idx, cls_name in enumerate(LABELS):
        pred_df[f"majority_prob_{cls_name}"] = maj_probs[:, idx]
        pred_df[f"tfidf_prob_{cls_name}"] = tfidf_probs[:, idx]
        pred_df[f"scibert_prob_{cls_name}"] = sci_probs[:, idx]

    pred_df.to_parquet(PREDICTIONS_PATH, index=False)
    logger.info("Saved unified test predictions -> %s", PREDICTIONS_PATH)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "device": device,
        "device_name": device_name,
        "subset_mode": bool(subset and subset > 0),
        "train_samples": int(len(train_df)),
        "validation_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "scibert_checkpoint": SCIBERT_CHECKPOINT,
        "hyperparameters": {
            "tfidf": {
                "max_features": 10000,
                "ngram_range": [1, 2],
                "stop_words": "english",
                "sublinear_tf": True,
                "classifier": "LogisticRegression(max_iter=1000, class_weight='balanced')",
            },
            "scibert": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": lr,
                "max_length": max_length,
                "weight_decay": DEFAULT_WEIGHT_DECAY,
                "fp16": device == "cuda",
            },
        },
        "training_seconds": {
            "majority": maj_time,
            "tfidf_lr": tfidf_time,
            "scibert": sci_time,
        },
        "scibert_eval_history": sci_history,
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
        description="Train and evaluate Majority, TF-IDF+LR, and SciBERT models on SciCite."
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="SciBERT fine-tuning epochs (default: 3).")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="SciBERT train batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="SciBERT learning rate (default: 2e-5).")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH, help="Max token length (default: 160).")
    parser.add_argument(
        "--subset",
        type=int,
        default=0,
        help="Optional train subset size for quick CPU smoke tests (0 = full dataset).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Compute device (default: auto).",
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
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        subset=args.subset,
        device_arg=args.device,
        seed=args.seed,
        run_analysis_after=not args.no_analysis,
    )


if __name__ == "__main__":
    main()
