"""Fast, lightweight live inference engine using TF-IDF + Logistic Regression."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import joblib
import numpy as np

from src.config import ID2LABEL, LABELS, TFIDF_MODEL_PATH


@dataclass
class PredictionResult:
    model_key: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    latency_ms: float


class SciCitePredictor:
    """Loads the saved TF-IDF + Balanced Logistic Regression pipeline for live prediction."""

    def __init__(self) -> None:
        self.tfidf_pipeline = None
        if TFIDF_MODEL_PATH.exists():
            self.tfidf_pipeline = joblib.load(TFIDF_MODEL_PATH)

    @property
    def has_tfidf(self) -> bool:
        return self.tfidf_pipeline is not None

    def predict(self, text: str) -> PredictionResult:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Input citation sentence cannot be empty.")
        if not self.has_tfidf:
            raise RuntimeError(f"TF-IDF model not found at {TFIDF_MODEL_PATH}")

        t0 = time.perf_counter()
        probs_arr = self.tfidf_pipeline.predict_proba([cleaned])[0]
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
