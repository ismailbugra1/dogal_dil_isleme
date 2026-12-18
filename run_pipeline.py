"""One-command entry point to run the full SciCite NLP pipeline end-to-end.

Steps:
  1. Load, normalize, and cache `allenai/scicite` splits (`src.data_loader`)
  2. Train & evaluate Majority Baseline and TF-IDF + Logistic Regression (`src.train_eval`)
  3. Compute metrics, generate 300-DPI figures, and export error analysis (`src.analysis`)
"""

from src.train_eval import main

if __name__ == "__main__":
    main()
