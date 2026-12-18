"""SciCite dataset loader, normalizer, local cache manager, and stats exporter.

Loads `allenai/scicite` via HuggingFace `datasets` (with automatic parquet /
archive fallback for maximum compatibility across `datasets` versions), normalizes
class labels to the canonical ordering (`background=0, method=1, result=2`),
caches processed splits to `data/processed/`, and exports split & class
distribution statistics to `results/dataset_stats.json`.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import tarfile
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests
from datasets import DatasetDict, load_dataset

from src.config import (
    DATASET_STATS_PATH,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("scicite.data_loader")

OFFICIAL_SCICITE_ARCHIVE_URL = (
    "https://s3-us-west-2.amazonaws.com/ai2-s2-research/scicite/scicite.tar.gz"
)


def _normalize_label(raw_label, label_names: list[str] | None = None) -> str:
    """Normalize raw label value (int or string) to canonical lowercase label."""
    if isinstance(raw_label, int):
        if label_names and 0 <= raw_label < len(label_names):
            text_label = str(label_names[raw_label]).strip().lower()
        else:
            text_label = ID2LABEL[raw_label]
    else:
        text_label = str(raw_label).strip().lower()

    if text_label.startswith("result"):
        return "result"
    if text_label.startswith("method"):
        return "method"
    if text_label.startswith("background"):
        return "background"
    raise ValueError(f"Unexpected SciCite label value: {raw_label!r}")


def _clean_section_name(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "Unknown"
    cleaned = str(val).strip()
    return cleaned if cleaned else "Unknown"


def _hf_split_to_dataframe(split_ds) -> pd.DataFrame:
    """Convert a HuggingFace Dataset split into a clean, canonical DataFrame."""
    label_feature = split_ds.features.get("label")
    label_names = getattr(label_feature, "names", None)

    records = []
    for idx, row in enumerate(split_ds):
        text = str(row.get("string", "")).strip()
        if not text:
            continue
        label_str = _normalize_label(row["label"], label_names=label_names)
        records.append(
            {
                "id": str(row.get("id", idx)),
                "text": text,
                "label": label_str,
                "label_id": LABEL2ID[label_str],
                "section_name": _clean_section_name(row.get("sectionName")),
                "source": str(row.get("source", "") or ""),
                "cite_start": row.get("citeStart", -1),
                "cite_end": row.get("citeEnd", -1),
            }
        )
    return pd.DataFrame(records)


def _load_from_huggingface() -> Dict[str, pd.DataFrame]:
    """Load `allenai/scicite` using HuggingFace `datasets` with parquet fallback."""
    last_error: Exception | None = None
    attempts = [
        ("allenai/scicite (default)", lambda: load_dataset("allenai/scicite")),
        (
            "allenai/scicite (parquet ref)",
            lambda: load_dataset("allenai/scicite", revision="refs/convert/parquet"),
        ),
        ("scicite (alias)", lambda: load_dataset("scicite")),
    ]

    for desc, loader in attempts:
        try:
            logger.info("Attempting to load dataset via HuggingFace: %s", desc)
            ds_dict: DatasetDict = loader()
            splits: Dict[str, pd.DataFrame] = {}
            for split_name in ("train", "validation", "test"):
                if split_name in ds_dict:
                    splits[split_name] = _hf_split_to_dataframe(ds_dict[split_name])
                elif split_name == "validation" and "dev" in ds_dict:
                    splits["validation"] = _hf_split_to_dataframe(ds_dict["dev"])
            if set(splits.keys()) == {"train", "validation", "test"}:
                logger.info("Successfully loaded SciCite from HuggingFace (%s).", desc)
                return splits
        except Exception as exc:  # pragma: no cover - fallback path
            logger.warning("Loader %s failed: %s", desc, exc)
            last_error = exc

    logger.warning(
        "HuggingFace loaders failed (%s). Falling back to official AllenAI SciCite archive.",
        last_error,
    )
    return _load_from_official_archive()


def _load_from_official_archive() -> Dict[str, pd.DataFrame]:
    """Download and parse official AllenAI SciCite JSONL archive as fallback."""
    ensure_directories()
    archive_path = RAW_DATA_DIR / "scicite.tar.gz"
    if not archive_path.exists():
        logger.info("Downloading official SciCite archive from %s", OFFICIAL_SCICITE_ARCHIVE_URL)
        resp = requests.get(OFFICIAL_SCICITE_ARCHIVE_URL, timeout=120)
        resp.raise_for_status()
        archive_path.write_bytes(resp.content)

    split_map = {
        "train.jsonl": "train",
        "dev.jsonl": "validation",
        "test.jsonl": "test",
    }
    splits: Dict[str, pd.DataFrame] = {}
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            filename = Path(member.name).name
            if filename in split_map:
                f = tar.extractfile(member)
                if f is None:
                    continue
                records = []
                for idx, line in enumerate(io.TextIOWrapper(f, encoding="utf-8")):
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    text = str(row.get("string", "")).strip()
                    if not text:
                        continue
                    label_str = _normalize_label(row["label"])
                    records.append(
                        {
                            "id": str(row.get("unique_id", row.get("id", idx))),
                            "text": text,
                            "label": label_str,
                            "label_id": LABEL2ID[label_str],
                            "section_name": _clean_section_name(row.get("sectionName")),
                            "source": str(row.get("source", "") or ""),
                            "cite_start": row.get("citeStart", -1),
                            "cite_end": row.get("citeEnd", -1),
                        }
                    )
                splits[split_map[filename]] = pd.DataFrame(records)

    if set(splits.keys()) != {"train", "validation", "test"}:
        raise RuntimeError(f"Incomplete splits extracted from archive: {list(splits.keys())}")
    logger.info("Successfully loaded SciCite from official AllenAI archive.")
    return splits


def compute_dataset_stats(splits: Dict[str, pd.DataFrame]) -> dict:
    """Compute split sizes, value_counts class distributions, and text statistics."""
    stats: dict = {
        "dataset_name": "allenai/scicite",
        "labels": LABELS,
        "total_samples": int(sum(len(df) for df in splits.values())),
        "splits": {},
        "overall_distribution": {},
        "top_sections": {},
    }

    overall_counts = {label: 0 for label in LABELS}
    section_series_list = []

    for split_name in ("train", "validation", "test"):
        df = splits[split_name]
        vc = df["label"].value_counts()
        counts = {label: int(vc.get(label, 0)) for label in LABELS}
        total = len(df)
        percentages = {
            label: round((counts[label] / total) * 100.0, 2) if total else 0.0
            for label in LABELS
        }
        word_counts = df["text"].str.split().str.len()
        char_counts = df["text"].str.len()

        for label in LABELS:
            overall_counts[label] += counts[label]
        section_series_list.append(df["section_name"])

        stats["splits"][split_name] = {
            "num_samples": int(total),
            "class_counts": counts,
            "class_percentages": percentages,
            "avg_word_length": round(float(word_counts.mean()), 2),
            "median_word_length": round(float(word_counts.median()), 2),
            "p95_word_length": round(float(word_counts.quantile(0.95)), 2),
            "avg_char_length": round(float(char_counts.mean()), 2),
        }

    total_all = stats["total_samples"]
    stats["overall_distribution"] = {
        "counts": overall_counts,
        "percentages": {
            label: round((overall_counts[label] / total_all) * 100.0, 2) if total_all else 0.0
            for label in LABELS
        },
    }

    all_sections = pd.concat(section_series_list, ignore_index=True)
    top_sec = all_sections.value_counts().head(10)
    stats["top_sections"] = {str(k): int(v) for k, v in top_sec.items()}
    return stats


def load_scicite_splits(force_refresh: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load SciCite train/validation/test splits from local cache or download & cache.

    Returns:
        (train_df, val_df, test_df, stats_dict)
    """
    ensure_directories()
    cache_paths = {
        split: PROCESSED_DATA_DIR / f"{split}.parquet"
        for split in ("train", "validation", "test")
    }

    if not force_refresh and all(p.exists() for p in cache_paths.values()):
        logger.info("Loading cached SciCite splits from %s", PROCESSED_DATA_DIR)
        splits = {split: pd.read_parquet(path) for split, path in cache_paths.items()}
    else:
        splits = _load_from_huggingface()
        for split, df in splits.items():
            df.to_parquet(cache_paths[split], index=False)
            logger.info("Cached %s split (%d rows) -> %s", split, len(df), cache_paths[split])

    stats = compute_dataset_stats(splits)
    DATASET_STATS_PATH.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved dataset statistics -> %s", DATASET_STATS_PATH)

    return splits["train"], splits["validation"], splits["test"], stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, cache, and inspect SciCite dataset.")
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-download and overwrite cached parquet splits.",
    )
    args = parser.parse_args()

    train_df, val_df, test_df, stats = load_scicite_splits(force_refresh=args.force_refresh)
    print("\n=== SciCite Dataset Summary ===")
    print(f"Total samples: {stats['total_samples']:,}")
    for split_name in ("train", "validation", "test"):
        info = stats["splits"][split_name]
        print(
            f"  {split_name:10s}: {info['num_samples']:5d} | "
            f"counts={info['class_counts']} | pct={info['class_percentages']}"
        )
    print(f"Saved stats to: {DATASET_STATS_PATH}")
    _ = (train_df, val_df, test_df)


if __name__ == "__main__":
    main()
