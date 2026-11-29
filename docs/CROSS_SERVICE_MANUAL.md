---
title: "RootWise AI: Complete Debian 12 Cross-Service ML Manual"
author: "Project implementation and research guide"
date: "29 November 2026"
geometry: margin=0.76in
fontsize: 10pt
colorlinks: true
linkcolor: blue
urlcolor: blue
---

# RootWise AI: complete implementation manual

**Debian 12 (Bookworm) | MS Machine Learning semester project + Devpost hackathon**  
**Revised edition: One trained model, multiple real Linux services, held-out OpenSSH test**

## What changed and why

The earlier RootWise demo learned faults from a custom Python `rootwise-demo.service`. This was sufficient for testing the ML pipeline, but not convincing as a practical Linux fault-diagnosis product. The revised version makes one falsifiable cross-service claim:

> **Can a single supervised ML model trained on real Nginx and Apache incidents recognize the same failure types in OpenSSH incidents it has never trained on?**

| Role | Linux software | RootWise role | Data used for training? |
|:--|:--|:--|:--|
| Development service A | **Nginx** | Real startup faults | **Yes** |
| Development service B | **Apache HTTP Server** | Real startup faults | **Yes** |
| External evaluation service | **OpenSSH daemon** | Genuine held-out faults | **No** |
| Older Python service | `rootwise-demo.service` | Legacy development fixture | **No** |

Only **three initial classes** are evaluated: `normal`, `config_fault`, `port_conflict`. Each is generated in isolated user-level services with their own configurations and loopback ports. More classes and arbitrary service support are deliberately out of scope.

**No training on SSH** means no SSH log vocabulary fitting, model selection, scaler tuning, classifier fitting, or repeated redesign informed by SSH test scores. This is an *external holdout*, not a second SSH-specific classifier. Models might transfer poorly: report the actual results.

---

# Part I - Prepare Debian 12 safely

## Step 1 - Make a disposable VMware / VirtualBox VM

Use Debian 12, 2 virtual CPUs, 4 GiB RAM, about 25 GiB disk, NAT networking and a normal non-root desktop login. Create a VMware snapshot before any fault experiments. Do not install RootWise on a production server.

Debian 12 installer information: https://www.debian.org/releases/bookworm/debian-installer/

## Step 2 - Back up your earlier RootWise project

If you have already collected data in `~/Downloads/rootwise-ai-ml`, **do not overwrite that folder**. Run:

```bash
cd ~/Downloads
cp -a rootwise-ai-ml rootwise-ai-ml-backup-2026-11-29
```

The revised ZIP extracts to a *different* directory, `rootwise-ai-ml-cross-service`. The old folder, `runtime` files, and previous data remain intact. The earlier Python demo and Nginx-only modules are included for continuity but **are not part of the final research pipeline**.

## Step 3 - Sign in as your ordinary Debian user

Your terminal must show your regular account (for example `test@...`), **not** `root@...`. Run:

```bash
whoami
echo "$XDG_RUNTIME_DIR"
systemctl --user status
```

If you see `Failed to connect to bus: No medium found`, log in normally to the VM desktop or a proper user systemd session; do not use a `sudo -i` root shell or `sudo systemctl --user`.

## Step 4 - Install genuine Linux services and tools

```bash
sudo apt update
sudo apt install -y \
  python3 python3-venv python3-pip git curl unzip \
  nginx apache2 openssh-server iproute2
```

The package manager might install or start normal system services. **RootWise does not stop, reconfigure, or inject failures into those system services.** Its lab units use different, unprivileged localhost ports.

Verify actual binaries:

```bash
/usr/sbin/nginx -v
/usr/sbin/apache2 -v
/usr/sbin/sshd -V
command -v ssh-keygen
```

`sshd -V` may print its version to stderr; that is normal. Debian's `ssh.service` continues to be administered separately.

## Step 5 - Extract the revised ZIP

Copy the ZIP provided with this manual to `~/Downloads` inside Debian, then run:

```bash
cd ~/Downloads
unzip RootWise-AI-Cross-Service-Debian12.zip
cd rootwise-ai-ml-cross-service
pwd
ls rootwise
```

Expected new modules: `cross_lab.py`, `cross_observe.py`, `cross_experiments.py`, `cross_train.py`, and `cross_predict.py`.

## Step 6 - Create a Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

The unit tests exercise configuration generation, dataset safeguards, and ML logic. They **do not** replace actual service tests on your Debian VM.

## Step 7 - Install three isolated user-systemd units

```bash
python -m rootwise.cross_lab --install
systemctl --user cat rootwise-nginx-cross.service
systemctl --user cat rootwise-apache-cross.service
systemctl --user cat rootwise-ssh-cross.service
```

Each installed unit contains:

```ini
[Unit]
StartLimitIntervalSec=0

[Service]
Restart=no
```

The first setting prevents the earlier **5/32 experiment** start-limit failure. `Restart=no` prevents automatic restart loops. The lab uses `~/.config/systemd/user/` units rather than `/etc/systemd/system/`.

Check the applied setting for example:

```bash
systemctl --user show rootwise-nginx-cross.service \
  -p LoadState -p StartLimitIntervalUSec
```

Expected: `LoadState=loaded` and `StartLimitIntervalUSec=0`. The new cross-service units do not depend on your old `rootwise-demo.service` unit.

---

# Part II - Test the real Nginx service

## Step 8 - Healthy Nginx

```bash
python -m rootwise.cross_lab --service nginx --scenario normal
systemctl --user status rootwise-nginx-cross.service --no-pager
python -m rootwise.cross_observe --service nginx
```

Expected: service is active and the observer prints a JSON record with `service_source: nginx`, metrics, and normalized `log_text`. The command prints a generated localhost `port`. If it prints 19342, test:

```bash
curl --max-time 3 http://127.0.0.1:19342/
```

Use **your actual printed port**, not the illustrative one above.

## Step 9 - Nginx configuration error

```bash
python -m rootwise.cross_lab --service nginx --scenario config_fault
journalctl --user -u rootwise-nginx-cross.service -n 40 --no-pager
python -m rootwise.cross_observe --service nginx
```

Expected: a genuine Nginx failure such as `unknown directive`, invalid port, or invalid parameter. This is **not** a hand-written Python error message. The real binary handles the config and emits logs.

## Step 10 - Nginx port conflict

```bash
python -m rootwise.cross_lab --service nginx --scenario port_conflict
journalctl --user -u rootwise-nginx-cross.service -n 50 --no-pager
python -m rootwise.cross_observe --service nginx
```

Expected: Nginx reports a socket bind error (`Address already in use` or similar). The lab reserves an unused localhost port with a disposable helper process. **Nginx retries failed binds**, so this test takes several seconds. Do not interrupt it prematurely.

## Step 11 - Restore Nginx healthy state

```bash
python -m rootwise.cross_lab --service nginx --scenario normal
systemctl --user is-active rootwise-nginx-cross.service
```

Expected: `active`.

---

# Part III - Test the real Apache HTTP Server

## Step 12 - Healthy Apache

```bash
python -m rootwise.cross_lab --service apache --scenario normal
systemctl --user status rootwise-apache-cross.service --no-pager
python -m rootwise.cross_observe --service apache
```

Use the printed port with `curl http://127.0.0.1:PORT/`, substituting the actual port.

## Step 13 - Apache configuration error

```bash
python -m rootwise.cross_lab --service apache --scenario config_fault
journalctl --user -u rootwise-apache-cross.service -n 40 --no-pager
python -m rootwise.cross_observe --service apache
```

Expected: `Syntax error`, `Invalid command`, or an invalid `Listen` parameter from the genuine `apache2` process.

## Step 14 - Apache port conflict

```bash
python -m rootwise.cross_lab --service apache --scenario port_conflict
journalctl --user -u rootwise-apache-cross.service -n 50 --no-pager
python -m rootwise.cross_observe --service apache
```

Expected: a socket/listener failure. Notice how the **wording differs from Nginx**, even when the root cause is the same. That difference is what cross-service ML must handle.

## Step 15 - Restore Apache

```bash
python -m rootwise.cross_lab --service apache --scenario normal
systemctl --user is-active rootwise-apache-cross.service
```

---

# Part IV - Test OpenSSH without touching real SSH

## Step 16 - Understand OpenSSH safety

This lab runs the genuine `/usr/sbin/sshd` executable via **`rootwise-ssh-cross.service`** with a private host key, isolated configuration, a high-numbered `127.0.0.1` port, no password login, no root login and no authorized-key file. It does **not** edit `/etc/ssh/sshd_config`, run on port 22, or restart Debian's real `ssh.service`.

A genuine OpenSSH setup may require the runtime privilege-separation directory `/run/sshd`. If the healthy lab fails with a `Missing privilege separation directory` message, use the bounded fix in Step 27 below. SSH still must be tested locally on the VM, never by breaking the connection used to access it.

## Step 17 - Healthy OpenSSH

```bash
python -m rootwise.cross_lab --service ssh --scenario normal
systemctl --user status rootwise-ssh-cross.service --no-pager
python -m rootwise.cross_observe --service ssh
```

Expected: active service and a journal observation from the real `sshd` process. The lab's authentication settings intentionally prevent logins; we only need a healthy listening service for this experiment.

## Step 18 - OpenSSH configuration error

```bash
python -m rootwise.cross_lab --service ssh --scenario config_fault
journalctl --user -u rootwise-ssh-cross.service -n 40 --no-pager
python -m rootwise.cross_observe --service ssh
```

Expected: `Bad configuration option`, an invalid port, or another genuine `sshd` startup configuration error.

## Step 19 - OpenSSH port conflict

```bash
python -m rootwise.cross_lab --service ssh --scenario port_conflict
journalctl --user -u rootwise-ssh-cross.service -n 50 --no-pager
python -m rootwise.cross_observe --service ssh
```

Expected: socket bind error on the assigned high localhost port, without touching system port 22.

## Step 20 - Restore the OpenSSH lab

```bash
python -m rootwise.cross_lab --service ssh --scenario normal
systemctl --user is-active rootwise-ssh-cross.service
```

---

# Part V - Generate the real ML dataset

## Step 21 - What the sampling flags mean

| Option | Purpose |
|:--|:--|
| `--repeats 8` | Eight **independent incident runs** of each label per service |
| `--samples 3` | Three observations from each incident |
| `--interval 0.5` | Half-second pause between observation windows |
| `--fresh` | Replaces **only that service's** previously generated dataset |

For each service, three classes x eight repeats = **24 incidents** and x three samples = **72 observation rows**. Across three services: **72 incidents**, **216 observation rows**. Actual counts require every experiment to finish. Rows within one incident are *not independent* and cannot be randomly split across train and test.

## Step 22 - Collect real Nginx training incidents

```bash
python -m rootwise.cross_experiments \
  --service nginx --repeats 8 --samples 3 --interval 0.5 --fresh
```

Expected: progress to `24/24`, then the dataset files. A run with missing journal evidence stops rather than silently generating bad data.

## Step 23 - Collect real Apache training incidents

```bash
python -m rootwise.cross_experiments \
  --service apache --repeats 8 --samples 3 --interval 0.5 --fresh
```

Expected: `24/24`. These are the **two training services**, even though the training script also reserves held-out incidents from both.

## Step 24 - Collect OpenSSH evaluation incidents (NOT training)

```bash
python -m rootwise.cross_experiments \
  --service ssh --repeats 8 --samples 3 --interval 0.5 --fresh
```

Expected: `24/24`. These SSH records are kept in separate files and never merged into the training data by `rootwise.cross_train`.

**Reproducibility warning:** Using `--fresh` erases the selected service's previous observations and labels; copy the data first if it matters. Different runs vary ports and several configuration syntax variants, but the initial experiment remains deliberately limited to three causes.

## Step 25 - Inspect the three datasets

```bash
head -n 3 data/cross_service/nginx/raw/observations.csv
head -n 3 data/cross_service/apache/raw/observations.csv
head -n 3 data/cross_service/ssh/raw/observations.csv

head -n 3 data/cross_service/ssh/private/ground_truth.csv
```

**Model inputs:** `log_text` plus selected numerical features (`cpu_pct`, `memory_used_pct`, `host_disk_used_pct`, `service_active`, `rss_mb`, journal counts).

**Metadata, NOT inputs:** `run_id`, `service_source`, `sample_time`, `window_index`, and **ground-truth** `root_cause`. Paths, service names and numeric port identifiers are normalized in `log_text`. This prevents easy identity lookup, but distinctive error phrases may still make simple rules perform as well as ML. That must be measured.

---

# Part VI - Train ONE model and evaluate transfer

## Step 26 - Train and evaluate the one cross-service model

```bash
python -m rootwise.cross_train
```

The implementation performs the following operations **in this order**:

1. Read **Nginx and Apache only** for supervised training, model selection, and validation.
2. Split **complete incidents** into development and known-service test sets, separately within each service.
3. Use `StratifiedGroupKFold` on development data for hyperparameter selection. Train Logistic Regression and Linear SVM on metrics-only, logs-only and combined evidence. Fit all preprocessing within the pipeline, on training folds only.
4. Evaluate the selected models on held-out Nginx+Apache incidents; compare with simple keyword rules.
5. Freeze and save **one combined-input model** to `models/rootwise_cross_service.joblib`.
6. Load the entire SSH dataset **only after the model is selected**, and predict without refitting. Compare with the same keyword rules.
7. Produce incident-level macro F1, accuracy, confusion matrices and case-by-case predictions.

Read the results:

```bash
cat reports/cross_service_comparison.csv
cat reports/cross_service_results.json
```

The report has two very different scopes:

| Dataset in report | What it means |
|:--|:--|
| `known_services_heldout` | New Nginx/Apache incidents, related to the training domains |
| `unseen_ssh_NO_RETRAIN` | OpenSSH observations excluded from model fitting and tuning |

The result on OpenSSH is the **central research finding**. If the performance is weak, the right conclusion is that the chosen features do not yet generalize well - **not** to secretly train on SSH and then claim it was unseen.

### Why test ML against simple rules?

The service often logs human-readable errors, such as `Address already in use`. Keyword rules may perform very well. We are evaluating the value and limits of ML; do not pretend that calling a Linux command or parsing one obvious message is a research breakthrough.

### Optional: train before SSH data exist

```bash
python -m rootwise.cross_train --skip-ssh
```

This is **provisional**. It can verify Nginx/Apache model training but is **not** the final cross-service evaluation. Run the command again without `--skip-ssh` after collecting real OpenSSH incidents.

---

# Part VII - Demonstration, dashboard and submission

## Step 27 - Troubleshooting real Linux lab startup

### A. `Failed to connect to bus: No medium found`

Run as your ordinary Debian desktop user. `systemctl --user` requires the user's systemd session. Do not use root.

### B. `PermissionError` on `runtime/`

You previously used root in the same repository. Check ownership and correct **this project only**:

```bash
cd ~/Downloads/rootwise-ai-ml-cross-service
ls -ld runtime
sudo chown -R "$USER":"$(id -gn)" "$PWD"
```

Do not use recursive `chown` on `/home`, `/etc` or other system directories.

### C. `Start request repeated too quickly`

The **new cross-service units** already set `[Unit] StartLimitIntervalSec=0`. Verify:

```bash
systemctl --user show rootwise-nginx-cross.service -p StartLimitIntervalUSec
systemctl --user cat rootwise-nginx-cross.service
```

Run `systemctl --user daemon-reload` after unit changes. The value `0` disables the unit's start-rate limiting. This does not automatically fix missing journals from other causes.

### D. OpenSSH says `Missing privilege separation directory: /run/sshd`

Inspect the exact journal first. On a disposable Debian VM, if `/run/sshd` genuinely does not exist, the limited runtime fix is:

```bash
sudo install -d -m 0755 /run/sshd
```

Then retry **only the test lab**. This creates a standard runtime directory, not a new SSH configuration. Do not edit `/etc/ssh/sshd_config` or restart `ssh.service`. If OpenSSH still cannot start, stop and capture the journal; host-specific SSH requirements may need further adaptation.

### E. No new journal messages for a particular `run_id`

```bash
journalctl --user -u rootwise-apache-cross.service -n 80 --no-pager
systemctl --user show rootwise-apache-cross.service -p ActiveState -p Result
```

Substitute `nginx` or `ssh` for `apache`. Do not suppress the collector's exception: missing evidence invalidates the dataset. Ensure the incident unit was installed and the service actually started its binary.

### F. Old RootWise commands still work, but are not final experiments

The older `python -m rootwise.demo`, `rootwise.experiments`, and `rootwise.nginx_train` are preserved for reference. **Do not submit their scores as evidence that the new model transfers across services.** New final commands begin with `rootwise.cross_...`.

## Step 28 - Predict a fresh OpenSSH fault, no retraining

```bash
python -m rootwise.cross_lab --service ssh --scenario config_fault
python -m rootwise.cross_predict --service ssh
```

The prediction comes from `models/rootwise_cross_service.joblib`, whose training sources are **Nginx and Apache only**. This is a true new observation, not a hardcoded diagnosis. It can be **wrong**; compare with the real `sshd` log and scenario label.

Repeat with port conflict, then restore:

```bash
python -m rootwise.cross_lab --service ssh --scenario port_conflict
python -m rootwise.cross_predict --service ssh
python -m rootwise.cross_lab --service ssh --scenario normal
```

## Step 29 - Launch the Streamlit dashboard

```bash
python -m streamlit run rootwise/dashboard.py --server.address 127.0.0.1
```

Inside the Debian VM open `http://127.0.0.1:8501`. Select Nginx, Apache or OpenSSH and click **Analyze**. The dashboard uses the **same model** for all services and displays its prediction, supporting normalized journal evidence, selected feature contributions, recommendations and experiment results. It does not modify the system.

## Step 30 - Prepare your ML semester defense

Recommended slides: (1) problem, (2) why the old synthetic demo was insufficient, (3) real-service architecture, (4) ground truth and safety, (5) datasets and independent incidents, (6) TF-IDF + metrics, (7) Linear SVM vs Logistic Regression, (8) grouped CV and data-leakage prevention, (9) known-service results, (10) **unseen-SSH** results, (11) rules-vs-ML comparison, (12) live demo, (13) limitations and future work.

**Likely examiner questions and scientifically defensible answers:**

- **Q: Why not a separate model per service?** A: The experiment explicitly tests transfer of broad failure categories across services. We measure whether a single model can do this rather than assume.
- **Q: Why train Nginx+Apache and test OpenSSH?** A: Two real training domains allow some shared-pattern learning, and OpenSSH provides a distinct, unretrained external evaluation domain.
- **Q: Is this zero-shot learning?** A: It is *unseen-service / cross-domain generalization* using known fault classes; it is **not** arbitrary zero-shot fault discovery.
- **Q: Why group by incident?** A: Repeated measurements from one incident are correlated; a random row split would leak near-duplicates across train/test.
- **Q: Why TF-IDF + Linear SVM?** A: A manageable and interpretable way to model text patterns and compare with a linear baseline. Model selection is performed on development data only.
- **Q: Why not just grep journal messages?** A: We explicitly compare against keyword rules and acknowledge when they work equally well or better.
- **Q: Do OpenSSH validation commands prove ML works?** A: No. They are independent diagnostic evidence; the ML model is evaluated separately on previously unseen incidents.
- **Q: Can it diagnose all Linux services?** A: No. The experiment is intentionally limited to three known failure classes and three isolated service implementations.
- **Q: What if SSH accuracy is poor?** A: That is a valid research result and defines the limitation of cross-service transfer with our chosen features.

## Step 31 - GitHub publishing and Devpost

After verifying no logs, secrets or raw private datasets are tracked:

```bash
git init
git add .
git status
git commit -m "RootWise cross-service ML research edition"
git branch -M main
```

Create an **empty** GitHub repository manually and follow its remote instructions (replace `YOUR_USERNAME`):

```bash
git remote add origin https://github.com/YOUR_USERNAME/rootwise-ai.git
git push -u origin main
```

GitHub authentication is required. Raw journal logs, private injection labels, runtime host keys, and local trained models are ignored in `.gitignore`. The repository enables judges to reproduce results safely on their own Debian 12 VM.

Devpost must include: project title, problem, solution, features, technologies, target users, screenshots/video **showing actual functionality**, repository URL (if created), team members/roles, and actual measured evaluation (including negative or mixed results). `docs/DEVPOST_DRAFT.md` is an editable submission template.

## Step 32 - Increase experiment diversity *after* the pipeline works

The first `8` repeats are a **smoke-test dataset**, not conclusive research. Repeat with more independent runs, different ports, configuration variants, background loads and fresh snapshots. Suggested next target: 20-30 incidents per cause **per service** (subject to available time and safe execution). Preserve an untouched SSH test set and do **not** use it for iterative model tuning.

**Final acceptance criteria:** Real Nginx/Apache logs; separate OpenSSH external test; one model, no SSH training; incident-level grouped split; rule baseline; macro F1/confusion matrix; working dashboard; honest limitations; safe recovery after demonstrations.

---

# Repository reference

| File | Purpose |
|:--|:--|
| `rootwise/cross_lab.py` | Install / control isolated real Nginx, Apache and SSH user units |
| `rootwise/cross_observe.py` | Collect and normalize real service journal + metrics |
| `rootwise/cross_experiments.py` | Generate independent incidents and private labels |
| `rootwise/cross_train.py` | One model, grouped training, held-out SSH, rules baseline |
| `rootwise/cross_predict.py` | Predict using same saved model for all three services |
| `rootwise/dashboard.py` | Streamlit presentation UI |
| `tests/test_cross_service.py` | Offline safeguards and research-design checks |
| `data/cross_service/` | Separate per-service evidence and labels, excluded from Git |
| `models/rootwise_cross_service.joblib` | Selected trained model, generated after experiments |
| `reports/cross_service_results.json` | Real evaluation results, generated after experiments |

## Official references

- Debian Bookworm: https://www.debian.org/releases/bookworm/
- [systemd unit start-rate limits](https://www.freedesktop.org/software/systemd/man/systemd.unit.html)
- [scikit-learn grouped CV documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
- Nginx command-line reference: https://nginx.org/en/docs/switches.html
- Apache HTTP Server command line: https://httpd.apache.org/docs/2.4/programs/httpd.html
- OpenSSH daemon manual: https://man.openbsd.org/sshd

