# Models Directory

- `majority_baseline.joblib`: Baseline 1 (`DummyClassifier(strategy="most_frequent")`).
- `tfidf_lr.joblib`: Main Model (`TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)` + `LogisticRegression(max_iter=1000, class_weight="balanced")`).

Reproduce both models locally with:

```bash
python run_pipeline.py
```
