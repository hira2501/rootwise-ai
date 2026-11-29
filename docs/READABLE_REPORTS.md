# RootWise AI — Readable Model Comparison

The project writes machine-readable results to `reports/`. You do **not** have to inspect CSV or JSON manually.

## Open the visual report

Activate your existing virtual environment in the project folder and run:

```bash
cd ~/Downloads/rootwise-ai-ml-cross-service
source .venv/bin/activate
python -m streamlit run rootwise/dashboard.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` **inside the Debian VM**. Choose the **ML evaluation reports** tab. This reads your current report files; it does not retrain a model or modify system services.

### What to compare

1. **Nginx + Apache held-out incidents:** metrics-only, logs-only, logs+metrics, and keyword rules. See macro F1 side by side.
2. **OpenSSH unseen-service test:** frozen combined ML model vs keyword rules. This is the key cross-service result.
3. **Class-by-class:** precision, recall and F1 for `normal`, `config_fault`, and `port_conflict`.
4. **Confusion matrices:** rows are actual classes; columns are predictions. Diagonal cells are correct.
5. **Wrong predictions:** inspect which incident types were misclassified instead of reporting accuracy alone.
6. **Export:** download the real results as CSV/JSON for tables and slides.

## If the report tab shows no results

You must first collect Nginx and Apache experiments, then train the model:

```bash
python -m rootwise.cross_train --skip-ssh
```

This gives **provisional** known-service results. Only after collecting genuine isolated OpenSSH experiments should you run:

```bash
python -m rootwise.cross_train
```

The latter produces your **external OpenSSH evaluation without retraining on SSH**.

## Interpretation cautions

- Do not compare training cross-validation F1 with a held-out or external-test F1 as though they were the same thing.
- Compare ML with rules on the **same** held-out dataset.
- High known-service performance does not establish OpenSSH generalization.
- All performance scores are specific to the three controlled lab classes; do not call them production Linux fault-diagnosis accuracy.
