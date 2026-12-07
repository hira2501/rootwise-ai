# RootWise AI — Final evaluation and research limitations

## Research question

> Can a model trained on fault patterns from two Linux services classify similar faults on a third, previously unseen service?

The project investigates transfer of **two known startup-failure causes**, not general-purpose diagnosis of arbitrary Linux incidents.

## Final design

- **Training services:** Nginx and Apache on Debian 12.
- **Development/pilot service:** OpenSSH. Its errors informed changes to the model design; it is **not** an untouched final holdout for the revised model.
- **Independent fourth-service test:** Redis, using an isolated user-level lab.
- **Stage 1 (not ML):** systemd `ActiveState` determines whether to report an active operational state or investigate a failure. An active unit may still be functionally broken.
- **Stage 2 (ML):** For inactive services, normalized journal text is represented with TF-IDF. A fitted **binary Logistic Regression** classifier predicts `config_fault` or `port_conflict`.
- The final root-cause model excludes host CPU, RAM, and disk metrics. The classifier was frozen before Redis evaluation; Redis did not contribute training data.

## Result chronology — do not merge the scores

| Evaluation | End-to-end score | Purpose / qualification |
| --- | ---: | --- |
| Historical three-class combined-feature model, OpenSSH | 22/24 correct; **91.67% accuracy**, **91.53% macro F1** | Original evaluation. Later live testing exposed sensitivity to unrelated VM memory changes. |
| Experimental logs-only three-class model, OpenSSH | 24/36 correct; **66.67% accuracy**, approximately **55.56% macro F1** | Development pilot. All 12 healthy SSH incidents were mislabeled `config_fault`. |
| Revised two-stage model, OpenSSH | **36/36 end-to-end**; **24/24 ML-only** failed incidents | Development pilot. SSH was used to diagnose and revise the model, so this is not a fresh independent test. |
| **Frozen final two-stage model, Redis** | **36/36 end-to-end**; **24/24 ML-only** failed incidents | **Fourth-service evaluation** on controlled Redis startup scenarios; Redis excluded from training and development fitting. |

## Redis fourth-service results

These results were reported by the Debian 12 experiment run and saved by the evaluator to `reports/redis_holdout_results.json` and `reports/redis_holdout_incidents.csv`.

| Metric | Redis result |
| --- | ---: |
| Incident runs | **36** |
| Normal incidents | 12/12 correctly reported using systemd |
| Configuration-fault incidents | 12/12 correctly classified by ML |
| Port-conflict incidents | 12/12 correctly classified by ML |
| End-to-end accuracy | **1.0000** |
| End-to-end macro F1 (3 classes) | **1.0000** |
| Failed-incident ML accuracy (24 incidents) | **1.0000** |
| Failed-incident ML macro F1 (2 fault classes) | **1.0000** |
| Distinct normalized Redis log texts | **5**: 3 configuration, 1 normal, 1 port conflict |

End-to-end confusion matrix, with rows and columns ordered `normal`, `config_fault`, `port_conflict`:

```
[[12, 0, 0],
 [ 0,12, 0],
 [ 0, 0,12]]
```

ML-only confusion matrix, with rows and columns ordered `config_fault`, `port_conflict`:

```
[[12, 0],
 [ 0,12]]
```

**Recorded frozen-model SHA-256:**
`cffd506093d8406052754618ba374b7d7ce056b53f03897d445df20bd90b33f7`

## Interpretation and caveats

1. A perfect test score over **five normalized log-message templates** should not be interpreted as universal diagnosis accuracy. Most runs repeat the same error wording.
2. Twelve `normal` cases were classified from systemd state, **not** by Machine Learning. ML performance should be reported **separately** on the 24 failed cases.
3. The binary classifier does not recognize unknown failure categories and could force other failure causes into `config_fault` or `port_conflict`.
4. The final revised model has not yet been directly benchmarked against a **frozen keyword-rule baseline on the same Redis incidents**. Its superiority to rules is unproven.
5. The experiment demonstrates controlled cross-service transfer to Redis, but robustness to genuinely new failure-message templates, unseen categories, different resource conditions, and other hosts remains untested.

## Next scientifically useful experiment

Freeze all models and feature extraction. Build a new test set with **unseen fault-message templates**, rather than repeated injections of the same patterns. Include unknown-fault cases and compare the ML system to a rule baseline on identical incidents. Report incident-level confusion matrices, precision, recall, macro F1, and uncertainty intervals.

## How to reproduce and publish reviewed aggregate results

From the final RootWise AI project root, with `.venv` active:

```bash
python -m rootwise.final model-info
python -m rootwise.final redis-install
python -m rootwise.final redis-evaluate --repeats 12
python scripts/export_public_results.py
```

The evaluator writes its original reports locally under `reports/`. The public export script copies only selected **aggregate fields** to `docs/results/` for publication. Review before uploading. Do not commit raw journals, user paths, credentials, or personal system data.
