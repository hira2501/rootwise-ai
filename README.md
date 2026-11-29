# RootWise AI — Don't Just Detect. Diagnose.

**ML-powered cross-service fault classification on Debian 12**

RootWise AI investigates whether **one supervised classifier trained on Nginx and Apache incidents** can classify common Linux service fault categories on a **held-out OpenSSH service, without SSH training data**.

It is an MS Machine Learning semester project and a hackathon prototype. It does **not** claim to diagnose every Linux service or unknown failure.

## What it does

- Collects real startup logs from isolated systemd user services and Linux system metrics.
- Generates labeled, reproducible incidents involving `normal`, `config_fault`, and `port_conflict`.
- Trains **Logistic Regression** and **Linear SVM**, with TF-IDF and numeric features.
- Compares metrics-only, logs-only, combined ML, and keyword-based rules.
- Tests one frozen model on **OpenSSH**, excluded from training and model selection.
- Displays fault predictions and interpretable evaluation reports in a Streamlit dashboard.

## Requirements

- Debian 12 in a disposable VM, with a **regular non-root login** and functioning `systemctl --user` session.
- Nginx, Apache2, and OpenSSH-server binaries, plus Python 3.11 and Git.
- Network access to install dependencies.

## Reproduce the experiments and ML results

These commands assume a fresh checkout into `~/Downloads/rootwise-ai-ml-cross-service`. If you cloned into another location, change the `cd` command accordingly.

### 1. Install Debian packages

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git nginx apache2 openssh-server iproute2 curl
```

### 2. Create the Python environment

```bash
cd ~/Downloads/rootwise-ai-ml-cross-service
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

### 3. Install isolated user-systemd laboratory services

```bash
python -m rootwise.cross_lab --install
```

The labs run as separate user-level services and use localhost-only high ports. **Do not use `sudo` for the `python -m rootwise...` commands.**

### 4. Smoke-test a real Nginx service

```bash
python -m rootwise.cross_lab --service nginx --scenario normal
python -m rootwise.cross_observe --service nginx
```

### 5. Collect Nginx and Apache training/evaluation incidents

```bash
python -m rootwise.cross_experiments --service nginx --repeats 8 --samples 3 --interval 0.5 --fresh
python -m rootwise.cross_experiments --service apache --repeats 8 --samples 3 --interval 0.5 --fresh
```

Each service generates **24 independent incident runs** (3 categories × 8 repeats), with up to **72 observations** (3 samples per incident), assuming no failed collection runs. `--fresh` replaces the generated dataset for that service; omit it if you don't intend to overwrite existing data.

### 6. Train and compare ML models (without OpenSSH data)

```bash
python -m rootwise.cross_train --skip-ssh
```

This produces **provisional known-service results**. Incident-level train/test separation is used; OpenSSH is not used for fitting, feature selection, or tuning.

### 7. Collect the completely held-out OpenSSH incidents

```bash
python -m rootwise.cross_experiments --service ssh --repeats 8 --samples 3 --interval 0.5 --fresh
```

### 8. Evaluate the existing training design on OpenSSH, without SSH retraining

```bash
python -m rootwise.cross_train
```

The training process still fits on **Nginx and Apache only**. OpenSSH is used strictly as an unseen-service evaluation dataset.

### 9. Run a live SSH classification example

```bash
python -m rootwise.cross_lab --service ssh --scenario config_fault
python -m rootwise.cross_predict --service ssh
```

### 10. Open the dashboard and ML report page

```bash
python -m streamlit run rootwise/dashboard.py --server.address 127.0.0.1
```

Inside the Debian VM, open **http://127.0.0.1:8501** and select **ML Evaluation Reports**. This page reads existing metrics; it does not retrain the model.

## Output files

| Artifact | Local path |
|---|---|
| Shared trained ML model | `models/rootwise_cross_service.joblib` |
| Comparison scores | `reports/cross_service_comparison.csv` |
| Per-class scores, confusion matrices | `reports/cross_service_results.json` |
| Incident predictions | `reports/cross_*.csv` |
| Collected data and private labels | `data/cross_service/<service>/...` |

Generated raw logs, labels, models, and reports are excluded from Git by default. This protects private VM data and keeps the public repository reproducible. Add only **reviewed, anonymized summary figures or screenshots** (for instance in `docs/results/`) if you want judges to see your measurements without rerunning the experiments.

## ML evaluation and limits

- Main metric: **incident-level macro F1**, plus per-class precision, recall, confusion matrices, and rule-baseline comparison.
- **Known-service test:** held-out incident runs from Nginx and Apache.
- **Cross-service test:** all OpenSSH incidents, without fitting or tuning on them.
- Service identifiers, run IDs, and injected labels are **not model features**.
- The study covers only three controlled fault categories, not arbitrary Linux incidents.
- **Results:** Insert your *actual measured* known-service and OpenSSH scores here after running the experiments. Do not publish illustrative or synthetic test scores.

## Safety

Run on a disposable Debian VM. The labs use isolated user-level systemd units, localhost-only ports, and separate configurations. They do not intentionally modify `/etc/nginx`, the standard Apache service, or your real `/etc/ssh/sshd_config`. OpenSSH lab authentication is disabled. Recommended recovery actions require administrator review; no production auto-repair is provided.

## Project documentation

- `docs/CROSS_SERVICE_MANUAL.md` — end-to-end setup and research procedure.
- `docs/READABLE_REPORTS.md` — report interpretation and screenshots.
- `docs/DEVPOST_DRAFT.md` — hackathon narrative template.

**Tagline:** Don't Just Detect. Diagnose.
