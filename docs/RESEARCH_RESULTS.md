# What can be claimed from the experiments

## Historical iterations (do not mix their scores)

| Evaluation | Result | Role |
| --- | --- | --- |
| Original combined 3-class model on OpenSSH | 22/24 accuracy (91.67%) | Earlier controlled experiment; subject to host-memory distribution shift |
| Revised logs-only 3-class model on OpenSSH | 24/36 accuracy (66.67%) | Development pilot; healthy SSH incidents all classified as config fault |
| Final two-stage architecture on OpenSSH | 36/36 end-to-end; 24/24 ML on failed SSH | **Pilot only**: SSH influenced development and fault templates are repeated |
| Final two-stage model on Redis | **Pending** | New fourth-service final holdout; fill only after executing its evaluator |

### How the two-stage version works

ActiveState determines whether to classify. **Normal is not a model prediction**. Inactive service logs are transformed using TF-IDF unigrams/bigrams. Model selection compares Logistic Regression and Linear SVM using incident-grouped CV on failed Nginx/Apache training/development incidents. Host memory, CPU, disk, RSS, run IDs, service names and labels are excluded from ML features. The final fitted binary model is frozen before Redis testing.

### What to put on your slides after Redis evaluation

Replace the pending row with actual Redis end-to-end accuracy, ML-only macro F1, number of incidents, per-class recall, confusion matrix and count of distinct log templates. Include the baseline only if you evaluate the baseline on the same Redis incidents with a frozen rule set. Keep one sentence explaining that high accuracy on repeated templates is not evidence of universal Linux diagnosis.
