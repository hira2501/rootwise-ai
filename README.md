# RootWise AI — Final Two-Stage Cross-Service Diagnosis

**Research question:** Can a model trained on fault patterns from two Linux services classify similar faults on a third, previously unseen service?

This release extends the question to a **fourth, genuinely untouched service: Redis**. The earlier OpenSSH results are **development/pilot evidence** because SSH errors influenced the revision; Redis is reserved for the frozen final test.

## One official implementation

1. **systemd** detects whether the isolated service is active. This is *not ML*. Active is reported as `normal` for the operational-state task; functional health is verified separately.
2. If inactive, a **binary supervised TF-IDF classifier** predicts either `config_fault` or `port_conflict` from normalized journal text.
3. Model selection compares Logistic Regression and Linear SVM with 3-fold **incident-grouped** cross-validation, then saves **one final fitted classifier**.
4. **Nginx and Apache** supply development and known-service holdout evidence. **OpenSSH** is a development pilot. **Redis** is an isolated fourth-service final evaluation, excluded from fitting and model selection.

**Limitations:** This is a controlled research prototype; not a production troubleshooting tool. Unknown causes are forced into a known category. A running service can still fail a real function test. Fault templates are few and repeated. Do not equate high controlled-lab accuracy with broad Linux coverage.

## Install on Debian 12

Run as a **regular user, not root**. Requires a working `systemctl --user` manager. The labs use loopback high ports and never edit `/etc/nginx`, `/etc/apache2`, `/etc/ssh`, `/etc/redis`, or production unit configurations.

```bash
sudo apt update
sudo apt install -y python3-venv nginx apache2 openssh-server redis-server
cd ~/Downloads/RootWise-AI-Final-Clean
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests/test_final.py
python -m rootwise.final lab-install
```

> If your earlier RootWise project already has Nginx/Apache observations and private labels, **copy only these two known-service datasets** into `data/cross_service/{nginx,apache}/{raw,private}` here before training. Do **not** copy SSH or Redis into training. If starting without data, collect it as shown below.

### Collect data if needed

```bash
python -m rootwise.cross_experiments --service nginx --repeats 8 --samples 3 --interval 0.5 --fresh
python -m rootwise.cross_experiments --service apache --repeats 8 --samples 3 --interval 0.5 --fresh
```

> `--fresh` removes the *selected service's* old observation/label CSVs. Back them up first. Do **not** use this on your existing research datasets just to inflate sample counts.

### Use your existing verified classifier (preferred for your current VM)

Your current `models/rootwise_cross_two_stage.joblib` is the fitted model that you already tested on 36 SSH controlled incidents. **Adopt those exact model bytes without retraining** before Redis testing:

```bash
python -m rootwise.final adopt-validated
python -m rootwise.final model-info
sha256sum models/rootwise_final.joblib
```

This checks it is a **logs-only, binary failure classifier** trained on Nginx/Apache, then copies it unchanged to the one official filename. If the old model is missing, train as below instead. Do not do both.

### Alternative: train once and freeze

```bash
python -m rootwise.final train
python -m rootwise.final model-info
sha256sum models/rootwise_final.joblib
```

This alternative trains a new model only on Nginx/Apache development incidents; known-service holdout remains separate. Training refuses to overwrite an existing final model. For your current VM, prefer adoption so the model already checked on SSH is frozen exactly as-is. Model file is **not** stored in public Git by default.

### Confirm an SSH pilot without retraining

```bash
python -m rootwise.final lab --service ssh --scenario config_fault
python -m rootwise.final predict --service ssh
python -m rootwise.final lab --service ssh --scenario port_conflict
python -m rootwise.final predict --service ssh
python -m rootwise.final lab --service ssh --scenario normal
python -m rootwise.final predict --service ssh
```

These are **functional checks**, not a new untouched holdout.

### Fourth-service evaluation: Redis

Redis is intentionally a new application type. We use the real Redis binary, with a separate **user-level** `rootwise-redis-holdout.service`, high loopback ports, its own configuration and no persistence. The system's default Redis service is not used or modified by RootWise.

```bash
python -m rootwise.final redis-install
python -m rootwise.final redis-evaluate --repeats 12
sha256sum models/rootwise_final.joblib
```

The evaluator runs 12 normal, 12 config-fault and 12 port-conflict incidents and restores a healthy lab afterward. It rejects missing journal evidence or unexpected systemd states. It checks the model SHA-256 before and after the run and never calls `fit()`.

Results:

- `reports/redis_holdout_results.json`: **end-to-end accuracy/macro F1** (all 36 incidents) and **ML-only accuracy/macro F1** (24 failed incidents), confusion matrices, candidate model fingerprint, distinct normalized error-template counts.
- `reports/redis_holdout_incidents.csv`: local per-incident evidence; excluded from Git.

**Redis performance is unknown until you run this evaluation. Never report an invented score.** Run a single predeclared final evaluation; do not tune the model from its errors and still call Redis untouched.

### Diagnose a particular Redis lab condition (after final scoring)

```bash
python -m rootwise.final redis-scenario --scenario config_fault
python -m rootwise.final predict --service redis
python -m rootwise.final redis-scenario --scenario normal
```

### GitHub results

After validation, generate a sanitized public summary of the observed results:

```bash
python scripts/export_public_results.py
```

Only safe **aggregate metrics** are copied under `docs/results/`; raw journal logs, private labels and model files remain excluded. Read `docs/RESEARCH_RESULTS.md` for interpretation. Do not publish a metric until it has been measured.

### Existing GitHub repo

For a *single clean code version* in your existing `rootwise-ai` repository, see `docs/REPLACING_OLD_REPO.md`. The migration script backs up prior code locally and replaces the old competing modules but **does not touch** `.git`, `.venv`, `data`, `models`, `reports`, or your system service settings. It never commits or pushes automatically.

## Limitations to state during defense

- Stage 1 status is determined by systemd, not ML.
- The ML result measures **two known failure categories on failed services only**; report this alongside end-to-end scores.
- Healthy normal status and root-cause classification are different subtasks; avoid attributing `normal` to the classifier.
- Single-shot redis evaluation cannot prove generalization beyond controlled Redis configuration and port patterns.
- The 36/36 SSH pilot result is not independent validation of the revised model. Redis is the new external holdout only if not used for model selection or revision.
