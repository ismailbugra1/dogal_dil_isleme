"""Live inference engine for side-by-side TF-IDF + LR and SciBERT predictions."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import joblib
import numpy as np
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    DEFAULT_MAX_LENGTH,
    ID2LABEL,
    LABELS,
    SCIBERT_MODEL_DIR,
    TFIDF_MODEL_PATH,
)


@dataclass
class PredictionResult:
    model_key: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float


class SciCitePredictor:
    """Loads saved TF-IDF + LR and fine-tuned SciBERT models for fast inference."""

    def __init__(self) -> None:
        self.device = self._pick_device()
        self.tfidf_pipeline = None
        self.scibert_tokenizer = None
        self.scibert_model = None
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

    def _load_models(self) -> None:
        if TFIDF_MODEL_PATH.exists():
            self.tfidf_pipeline = joblib.load(TFIDF_MODEL_PATH)

        has_weights = (SCIBERT_MODEL_DIR / "model.safetensors").exists() or (
            SCIBERT_MODEL_DIR / "pytorch_model.bin"
        ).exists()
        if SCIBERT_MODEL_DIR.exists() and (SCIBERT_MODEL_DIR / "config.json").exists() and has_weights:
            self.scibert_tokenizer = AutoTokenizer.from_pretrained(str(SCIBERT_MODEL_DIR))
            self.scibert_model = AutoModelForSequenceClassification.from_pretrained(
                str(SCIBERT_MODEL_DIR)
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
