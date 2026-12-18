# Models Directory

- `majority_baseline.joblib`: Trained Baseline 1 (`DummyClassifier(strategy="most_frequent")`).
- `tfidf_lr.joblib`: Trained Baseline 2 (`TfidfVectorizer(max_features=10000, ngram_range=(1,2))` + Balanced `LogisticRegression`).
- `scibert_scicite/`: Fine-tuned SciBERT (`allenai/scibert_scivocab_uncased`, ~419 MB) is excluded from Git due to GitHub's 100 MB file size limit. Reproduce it locally with:

```bash
python run_pipeline.py --epochs 3 --batch-size 16 --max-length 160
```
