"""Evaluation metrics, publication-grade plots, and error analysis for SciCite.

Reads `results/test_predictions.parquet` and `results/dataset_stats.json`,
computes Accuracy, Macro F1, Weighted F1, and per-class Precision/Recall/F1,
saves `results/metrics.json`, generates four 300-DPI figures in `results/figures/`,
and exports structured error analysis (`results/error_analysis.json`).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import (
    DATASET_STATS_PATH,
    ERROR_ANALYSIS_PATH,
    FIGURES_DIR,
    ID2LABEL,
    LABEL_META,
    LABELS,
    METRICS_PATH,
    PREDICTIONS_PATH,
    TRAINING_META_PATH,
    ensure_directories,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("scicite.analysis")

MODEL_SPECS = [
    ("majority", "majority_pred", "Majority Class (Dummy)"),
    ("tfidf_lr", "tfidf_pred", "TF-IDF + Logistic Regression"),
    ("scibert", "scibert_pred", "SciBERT (Fine-Tuned)"),
]


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def compute_model_metrics(y_true: np.ndarray, y_pred: np.ndarray, display_name: str) -> dict:
    """Compute comprehensive classification metrics for one model."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    p_mac, r_mac, _, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(LABELS))),
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))

    per_class = {}
    for idx, label in enumerate(LABELS):
        per_class[label] = {
            "precision": round(float(precisions[idx]), 4),
            "recall": round(float(recalls[idx]), 4),
            "f1": round(float(f1s[idx]), 4),
            "support": int(supports[idx]),
        }

    return {
        "display_name": display_name,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(float(p_mac), 4),
        "macro_recall": round(float(r_mac), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def plot_class_distribution(stats: dict) -> None:
    """Save `results/figures/class_distribution.png`."""
    _configure_plot_style()
    splits = ["train", "validation", "test"]
    split_labels = ["Train", "Validation", "Test"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.5, 1.0], "wspace": 0.34}
    )

    x = np.arange(len(splits))
    width = 0.25
    colors = [LABEL_META[lbl]["color"] for lbl in LABELS]

    for i, label in enumerate(LABELS):
        counts = [stats["splits"][s]["class_counts"][label] for s in splits]
        bars = ax1.bar(
            x + (i - 1) * width,
            counts,
            width=width,
            label=f"{LABEL_META[label]['en']} ({LABEL_META[label]['tr']})",
            color=colors[i],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, cnt in zip(bars, counts):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(counts) * 0.015,
                f"{cnt:,}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"{lbl}\n(n={stats['splits'][s]['num_samples']:,})" for lbl, s in zip(split_labels, splits)]
    )
    ax1.set_ylabel("Number of Citation Sentences")
    ax1.set_title("SciCite Class Distribution Across Splits")
    ax1.legend(frameon=True, facecolor="white", loc="upper right")
    ax1.set_ylim(0, max(stats["splits"]["train"]["class_counts"].values()) * 1.16)
    ax1.grid(axis="x", visible=False)

    # Right panel: overall share horizontal bar
    overall_pcts = [stats["overall_distribution"]["percentages"][lbl] for lbl in LABELS]
    overall_cnts = [stats["overall_distribution"]["counts"][lbl] for lbl in LABELS]
    y_pos = np.arange(len(LABELS))
    bars2 = ax2.barh(
        y_pos,
        overall_pcts,
        color=colors,
        height=0.52,
        edgecolor="white",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(
        [f"{LABEL_META[lbl]['en']}\n({LABEL_META[lbl]['tr']})" for lbl in LABELS]
    )
    ax2.invert_yaxis()
    ax2.set_xlabel("Share of Full Dataset (%)")
    ax2.set_title(f"Overall Class Share (Total n={stats['total_samples']:,})")
    ax2.set_xlim(0, max(overall_pcts) * 1.28)
    ax2.grid(axis="y", visible=False)

    for bar, pct, cnt in zip(bars2, overall_pcts, overall_cnts):
        ax2.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1f}% ({cnt:,})",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )

    fig.suptitle(
        "SciCite Dataset — Citation Intent Distribution",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    out_path = FIGURES_DIR / "class_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved figure -> %s", out_path)


def plot_model_comparison(metrics: dict) -> None:
    """Save `results/figures/model_comparison.png`."""
    _configure_plot_style()
    models = metrics["models"]
    model_keys = ["majority", "tfidf_lr", "scibert"]
    model_names = ["Majority\n(Dummy)", "TF-IDF +\nLogReg", "SciBERT\n(Fine-Tuned)"]
    model_colors = ["#94A3B8", "#3B82F6", "#10B981"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), gridspec_kw={"wspace": 0.22})

    # Left panel: Overall Accuracy / Macro F1 / Weighted F1
    metric_keys = ["accuracy", "macro_f1", "weighted_f1"]
    metric_labels = ["Accuracy", "Macro F1", "Weighted F1"]
    x = np.arange(len(metric_keys))
    width = 0.25

    for idx, (m_key, m_name, color) in enumerate(zip(model_keys, model_names, model_colors)):
        vals = [models[m_key][mk] * 100.0 for mk in metric_keys]
        bars = ax1.bar(
            x + (idx - 1) * width,
            vals,
            width=width,
            label=m_name.replace("\n", " "),
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.3,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Overall Test Performance Comparison", pad=10)
    ax1.grid(axis="x", visible=False)

    # Right panel: Per-Class F1 comparison
    x2 = np.arange(len(LABELS))
    for idx, (m_key, m_name, color) in enumerate(zip(model_keys, model_names, model_colors)):
        vals = [models[m_key]["per_class"][lbl]["f1"] * 100.0 for lbl in LABELS]
        bars = ax2.bar(
            x2 + (idx - 1) * width,
            vals,
            width=width,
            label=m_name.replace("\n", " "),
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.3,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1E293B",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        [f"{LABEL_META[lbl]['en']}\n({LABEL_META[lbl]['tr']})" for lbl in LABELS]
    )
    ax2.set_ylabel("F1 Score (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("Per-Class F1 Score Comparison", pad=10)
    ax2.grid(axis="x", visible=False)

    handles, labels_leg = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels_leg,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=10,
    )

    fig.suptitle(
        "SciCite Test Set — Model Benchmark (Majority vs TF-IDF+LR vs SciBERT)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    fig.subplots_adjust(top=0.84)
    out_path = FIGURES_DIR / "model_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved figure -> %s", out_path)


def plot_confusion_matrix(
    cm_list: List[List[int]],
    title: str,
    out_filename: str,
    cmap: str = "Blues",
) -> None:
    """Save an annotated confusion matrix (counts + row-normalized percentages)."""
    _configure_plot_style()
    cm = np.array(cm_list, dtype=np.int64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, np.maximum(row_sums, 1)) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annot[r, c] = f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)"

    tick_labels = [f"{LABEL_META[lbl]['en']}\n({LABEL_META[lbl]['tr']})" for lbl in LABELS]

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap=cmap,
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Row-Normalized Recall (%)"},
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        linewidths=1.2,
        linecolor="white",
        annot_kws={"fontsize": 10.5, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label (Tahmin Edilen Etiket)", labelpad=10)
    ax.set_ylabel("True Label (Gerçek Etiket)", labelpad=10)
    ax.set_title(title, pad=14)
    plt.yticks(rotation=0)

    out_path = FIGURES_DIR / out_filename
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved figure -> %s", out_path)


def _generate_bilingual_error_note(
    text: str, section_name: str, true_label: str, pred_label: str, confidence: float
) -> tuple[str, str]:
    """Generate interpretable bilingual commentary explaining typical SciCite confusions."""
    low = text.lower()
    sec = section_name or "Unknown"

    pair_notes = {
        ("background", "method"): (
            f"Cümlede yöntem/araç çağrıştıran ifadeler geçtiği için model bunu 'method' olarak yorumlamış; "
            f"ancak atıf ('{sec}' bölümünde) aslında kavramsal arka plan bilgisi sunmaktadır.",
            f"Lexical cues associated with tools or techniques led the model to predict 'method', "
            f"whereas the citation (in section '{sec}') primarily introduces background context.",
        ),
        ("method", "background"): (
            f"Yöntem kullanımı dolaylı veya betimleyici bir dille ifade edildiğinden model bunu "
            f"genel literatür özeti ('background') sanmıştır (bölüm: '{sec}').",
            f"Because methodological adoption is phrased descriptively rather than with explicit "
            f"procedural verbs ('using', 'following'), the model treated it as general background (section: '{sec}').",
        ),
        ("result", "background"): (
            f"Sonuç karşılaştırması örtük bir ifadeyle yapıldığı için model bulgu kıyası yerine "
            f"arka plan atfı ('background') tahmin etmiştir (bölüm: '{sec}').",
            f"The empirical comparison is stated implicitly without overt contrast markers, causing "
            f"the model to classify it as background literature (section: '{sec}').",
        ),
        ("background", "result"): (
            f"Önceki çalışmanın bulgusundan bahsedilmesi modelde sonuç karşılaştırması ('result') "
            f"algısı yaratmış; ancak cümle yazarın kendi deneysel kıyaslamasını değil bağlamı aktarmaktadır.",
            f"Reporting a prior study's finding triggered a 'result' prediction, even though the "
            f"sentence presents background context rather than comparing the authors' own results.",
        ),
        ("method", "result"): (
            f"Deneysel değerlendirme veya metrik bağlamı nedeniyle model yöntem atfını sonuç karşılaştırması "
            f"('result') ile karıştırmıştır (bölüm: '{sec}').",
            f"Evaluation terminology or quantitative framing caused the model to confuse a methodological "
            f"reference with a result comparison (section: '{sec}').",
        ),
        ("result", "method"): (
            f"Karşılaştırma yapılan yaklaşımın adı veya deney düzeneği öne çıktığından model bunu "
            f"sonuç kıyası yerine yöntem kullanımı ('method') olarak etiketlemiştir (bölüm: '{sec}').",
            f"Prominent mention of a baseline technique or experimental setup steered the model toward "
            f"'method' instead of recognizing the result comparison (section: '{sec}').",
        ),
    }

    note_tr, note_en = pair_notes.get(
        (true_label, pred_label),
        (
            f"Model %{confidence * 100:.1f} güvenle '{pred_label}' tahmini yapmıştır (bölüm: '{sec}').",
            f"The model predicted '{pred_label}' with {confidence * 100:.1f}% confidence (section: '{sec}').",
        ),
    )

    # Enrich with concrete surface cue observation if present
    cues = [w for w in ("using", "used", "method", "algorithm", "similar", "consistent", "outperform", "previous", "compared") if w in low]
    if cues:
        cue_str = ", ".join(f"'{c}'" for c in cues[:3])
        note_tr += f" Dikkat çeken anahtar ipuçları: {cue_str}."
        note_en += f" Notable lexical cues: {cue_str}."

    return note_tr, note_en


def build_error_analysis(pred_df: pd.DataFrame, top_n: int = 20) -> dict:
    """Extract top misclassified SciBERT examples and aggregate error statistics."""
    errors_df = pred_df[pred_df["label_id"] != pred_df["scibert_pred"]].copy()
    errors_df["true_label"] = errors_df["label_id"].map(ID2LABEL)
    errors_df["pred_label"] = errors_df["scibert_pred"].map(ID2LABEL)
    errors_df["tfidf_pred_label"] = errors_df["tfidf_pred"].map(ID2LABEL)
    errors_df["error_pair"] = errors_df["true_label"] + " -> " + errors_df["pred_label"]

    def _row_conf(row, prefix: str, pred_col: str) -> float:
        lbl = ID2LABEL[int(row[pred_col])]
        return float(row[f"{prefix}_prob_{lbl}"])

    errors_df["confidence"] = errors_df.apply(
        lambda r: _row_conf(r, "scibert", "scibert_pred"), axis=1
    )
    errors_df["tfidf_confidence"] = errors_df.apply(
        lambda r: _row_conf(r, "tfidf", "tfidf_pred"), axis=1
    )
    errors_df["tfidf_correct"] = errors_df["tfidf_pred"] == errors_df["label_id"]

    # Aggregate confusion pair counts
    pair_counts = Counter(errors_df["error_pair"].tolist())
    section_totals = pred_df["section_name"].value_counts()
    section_errors = errors_df["section_name"].value_counts()
    section_breakdown = []
    for sec, total in section_totals.head(10).items():
        err_cnt = int(section_errors.get(sec, 0))
        section_breakdown.append(
            {
                "section_name": str(sec),
                "total": int(total),
                "errors": err_cnt,
                "error_rate": round(err_cnt / int(total), 4) if total else 0.0,
            }
        )

    # Select top_n diverse yet high-confidence notable errors across all error pairs
    selected_rows = []
    used_indices = set()

    # First ensure every existing error pair is represented (up to 3 high-confidence examples each)
    for pair, _ in pair_counts.most_common():
        sub = errors_df[errors_df["error_pair"] == pair].sort_values(
            "confidence", ascending=False
        )
        for idx, row in sub.head(3).iterrows():
            if len(selected_rows) < top_n and idx not in used_indices:
                selected_rows.append(row)
                used_indices.add(idx)

    # Fill remaining slots up to top_n with highest-confidence remaining errors
    remaining = errors_df.drop(index=list(used_indices), errors="ignore").sort_values(
        "confidence", ascending=False
    )
    for idx, row in remaining.iterrows():
        if len(selected_rows) >= top_n:
            break
        selected_rows.append(row)
        used_indices.add(idx)

    # Sort final selected examples by confidence descending
    selected_rows.sort(key=lambda r: float(r["confidence"]), reverse=True)

    examples = []
    for rank, row in enumerate(selected_rows, start=1):
        note_tr, note_en = _generate_bilingual_error_note(
            text=str(row["text"]),
            section_name=str(row["section_name"]),
            true_label=str(row["true_label"]),
            pred_label=str(row["pred_label"]),
            confidence=float(row["confidence"]),
        )
        examples.append(
            {
                "rank": rank,
                "id": str(row["id"]),
                "text": str(row["text"]),
                "section_name": str(row["section_name"]),
                "true_label": str(row["true_label"]),
                "pred_label": str(row["pred_label"]),
                "error_pair": str(row["error_pair"]),
                "confidence": round(float(row["confidence"]), 4),
                "probabilities": {
                    lbl: round(float(row[f"scibert_prob_{lbl}"]), 4) for lbl in LABELS
                },
                "tfidf_pred": str(row["tfidf_pred_label"]),
                "tfidf_confidence": round(float(row["tfidf_confidence"]), 4),
                "tfidf_correct": bool(row["tfidf_correct"]),
                "analysis_tr": note_tr,
                "analysis_en": note_en,
            }
        )

    return {
        "model_analyzed": "scibert",
        "total_test_samples": int(len(pred_df)),
        "total_errors": int(len(errors_df)),
        "error_rate": round(len(errors_df) / len(pred_df), 4) if len(pred_df) else 0.0,
        "tfidf_correct_on_scibert_errors": int(errors_df["tfidf_correct"].sum()),
        "confusion_pairs": dict(pair_counts.most_common()),
        "section_breakdown": section_breakdown,
        "examples": examples,
    }


def run_full_analysis() -> dict:
    """Compute metrics, generate all 4 figures, and write error analysis JSON."""
    ensure_directories()

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Test predictions not found at {PREDICTIONS_PATH}. Run `python -m src.train_eval` first."
        )

    pred_df = pd.read_parquet(PREDICTIONS_PATH)
    stats = json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8"))
    train_meta = (
        json.loads(TRAINING_META_PATH.read_text(encoding="utf-8"))
        if TRAINING_META_PATH.exists()
        else {}
    )

    y_true = pred_df["label_id"].to_numpy(dtype=int)
    models_metrics: Dict[str, dict] = {}
    for key, col, display_name in MODEL_SPECS:
        y_pred = pred_df[col].to_numpy(dtype=int)
        models_metrics[key] = compute_model_metrics(y_true, y_pred, display_name)

    metrics_payload = {
        "dataset": "allenai/scicite",
        "test_samples": int(len(pred_df)),
        "labels": LABELS,
        "models": models_metrics,
        "improvements": {
            "scibert_vs_tfidf_macro_f1_pp": round(
                (models_metrics["scibert"]["macro_f1"] - models_metrics["tfidf_lr"]["macro_f1"]) * 100.0,
                2,
            ),
            "scibert_vs_majority_macro_f1_pp": round(
                (models_metrics["scibert"]["macro_f1"] - models_metrics["majority"]["macro_f1"]) * 100.0,
                2,
            ),
            "scibert_vs_tfidf_accuracy_pp": round(
                (models_metrics["scibert"]["accuracy"] - models_metrics["tfidf_lr"]["accuracy"]) * 100.0,
                2,
            ),
        },
        "training_metadata": train_meta,
    }

    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved evaluation metrics -> %s", METRICS_PATH)

    # Generate all 4 publication-grade figures
    plot_class_distribution(stats)
    plot_model_comparison(metrics_payload)
    plot_confusion_matrix(
        models_metrics["tfidf_lr"]["confusion_matrix"],
        title="Confusion Matrix — TF-IDF + Logistic Regression",
        out_filename="confusion_matrix_tfidf.png",
        cmap="Blues",
    )
    plot_confusion_matrix(
        models_metrics["scibert"]["confusion_matrix"],
        title="Confusion Matrix — SciBERT (Fine-Tuned)",
        out_filename="confusion_matrix_scibert.png",
        cmap="Greens",
    )

    # Export structured error analysis
    error_payload = build_error_analysis(pred_df, top_n=20)
    ERROR_ANALYSIS_PATH.write_text(
        json.dumps(error_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved error analysis (%d curated examples) -> %s", len(error_payload["examples"]), ERROR_ANALYSIS_PATH)

    # Console summary
    print("\n=== SciCite Test Set Benchmark ===")
    for key, _, display_name in MODEL_SPECS:
        m = models_metrics[key]
        print(
            f"  {display_name:30s} | Acc: {m['accuracy']*100:5.2f}% | "
            f"Macro F1: {m['macro_f1']*100:5.2f}% | Weighted F1: {m['weighted_f1']*100:5.2f}%"
        )

    return metrics_payload


if __name__ == "__main__":
    run_full_analysis()
