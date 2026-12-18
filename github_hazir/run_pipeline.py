"""One-command entry point to run the full SciCite NLP pipeline end-to-end.

Steps:
  1. Download, normalize, and cache `allenai/scicite` splits (`src.data_loader`)
  2. Train & evaluate Majority, TF-IDF + LR, and SciBERT (`src.train_eval`)
  3. Compute metrics, generate 300-DPI figures, and run error analysis (`src.analysis`)
"""

from src.train_eval import main

if __name__ == "__main__":
    main()
