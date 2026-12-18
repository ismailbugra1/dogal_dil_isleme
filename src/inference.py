"""Live inference engine for side-by-side TF-IDF + LR and SciBERT predictions.

Supports local model weights (`models/scibert_scicite/`) and automatic cloud
download from a GitHub Release `.zip` archive (`SCIBERT_RELEASE_URL`) when
running on free cloud platforms like Streamlit Community Cloud.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import requests
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    DEFAULT_MAX_LENGTH,
    ID2LABEL,
    LABELS,
    SCIBERT_MODEL_DIR,
    SCIBERT_RELEASE_URL,
    TFIDF_MODEL_PATH,
)

logger = logging.getLogger("scicite.inference")


@dataclass
class PredictionResult:
    model_key: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float


def _has_scibert_files(directory: Path) -> bool:
    if not directory.exists():
        return False
    has_config = (directory / "config.json").exists()
    has_weights = (directory / "model.safetensors").exists() or (
        directory / "pytorch_model.bin"
    ).exists()
    return has_config and has_weights


def _download_scibert_from_release(url: str, target_dir: Path) -> bool:
    """Download and extract fine-tuned SciBERT archive from GitHub Releases."""
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_zip = target_dir / "_download_scibert.zip"
    try:
        logger.info("Downloading SciBERT weights from %s ...", url)
        with requests.get(url, stream=True, timeout=180, allow_redirects=True) as resp:
            if resp.status_code != 200:
                logger.warning("Release download returned HTTP %s for %s", resp.status_code, url)
                return False
            with tmp_zip.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(target_dir)

        # Handle archives that contain a nested subfolder (e.g. scibert_scicite/config.json)
        if not _has_scibert_files(target_dir):
            for child in target_dir.iterdir():
                if child.is_dir() and _has_scibert_files(child):
                    for item in child.iterdir():
                        item.replace(target_dir / item.name)
                    break

        return _has_scibert_files(target_dir)
    except Exception as exc:
        logger.warning("Failed to download SciBERT weights from %s: %s", url, exc)
        return False
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass


class SciCitePredictor:
    """Loads saved TF-IDF + LR and fine-tuned SciBERT models for fast inference."""

    def __init__(self) -> None:
        self.device = self._pick_device()
        self.tfidf_pipeline = None
        self.scibert_tokenizer = None
        self.scibert_model = None
        self.scibert_source: Optional[str] = None
        self._load_models()

    @staticmethod
    def _pick_device() -> str:
        if torch.cuda.is_available():
            try:
                _ = torch.zeros(1, device="cuda") + 1
                return "cuda"
            except Exception:
                return "cpu"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_scibert_dir(self) -> Optional[Path]:
        if _has_scibert_files(SCIBERT_MODEL_DIR):
            self.scibert_source = "local"
            return SCIBERT_MODEL_DIR

        cache_dir = Path(tempfile.gettempdir()) / "scicite_scibert_model"
        if _has_scibert_files(cache_dir):
            self.scibert_source = "cache"
            return cache_dir

        release_url = os.environ.get("SCIBERT_RELEASE_URL", SCIBERT_RELEASE_URL).strip()
        if release_url and _download_scibert_from_release(release_url, cache_dir):
            self.scibert_source = "release"
            return cache_dir

        return None

    def _load_models(self) -> None:
        if TFIDF_MODEL_PATH.exists():
            self.tfidf_pipeline = joblib.load(TFIDF_MODEL_PATH)

        model_dir = self._resolve_scibert_dir()
        if model_dir is not None:
            self.scibert_tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            self.scibert_model = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir),
                low_cpu_mem_usage=True,
            )
            self.scibert_model.to(self.device)
            self.scibert_model.eval()

    @property
    def has_tfidf(self) -> bool:
        return self.tfidf_pipeline is not None

    @property
    def has_scibert(self) -> bool:
        return self.scibert_model is not None and self.scibert_tokenizer is not None

    def predict_tfidf(self, text: str) -> PredictionResult:
        if not self.has_tfidf:
            raise RuntimeError(f"TF-IDF model not found at {TFIDF_MODEL_PATH}")
        t0 = time.perf_counter()
        probs_arr = self.tfidf_pipeline.predict_proba([text])[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred_idx = int(np.argmax(probs_arr))
        probs = {LABELS[i]: float(probs_arr[i]) for i in range(len(LABELS))}
        return PredictionResult(
            model_key="tfidf_lr",
            predicted_label=ID2LABEL[pred_idx],
            confidence=float(probs_arr[pred_idx]),
            probabilities=probs,
            latency_ms=round(latency_ms, 2),
        )

    def predict_scibert(self, text: str, max_length: int = DEFAULT_MAX_LENGTH) -> PredictionResult:
        if not self.has_scibert:
            raise RuntimeError(f"SciBERT model not found at {SCIBERT_MODEL_DIR}")
        t0 = time.perf_counter()
        inputs = self.scibert_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.scibert_model(**inputs).logits[0].detach().cpu().numpy()
        probs_arr = softmax(logits)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred_idx = int(np.argmax(probs_arr))
        probs = {LABELS[i]: float(probs_arr[i]) for i in range(len(LABELS))}
        return PredictionResult(
            model_key="scibert",
            predicted_label=ID2LABEL[pred_idx],
            confidence=float(probs_arr[pred_idx]),
            probabilities=probs,
            latency_ms=round(latency_ms, 2),
        )

    def predict_both(self, text: str) -> Dict[str, PredictionResult]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Input citation sentence cannot be empty.")
        results: Dict[str, PredictionResult] = {}
        if self.has_tfidf:
            results["tfidf_lr"] = self.predict_tfidf(cleaned)
        if self.has_scibert:
            results["scibert"] = self.predict_scibert(cleaned)
        return results
