# RootWise AI — Devpost Draft (cross-service edition)

**Title:** RootWise AI — One ML Model for Linux Service Failure Diagnosis

**Problem:** Diagnosing Linux service failures takes expertise and context. Service-specific monitoring may recognize a failed process but not distinguish common startup failure mechanisms. A model trained on only one synthetic application has poor external validity.

**Solution:** RootWise studies whether a shared ML model trained on real Nginx and Apache startup logs and Linux metrics can distinguish normal service operation, configuration errors, and TCP port conflicts on **unseen OpenSSH** instances without SSH-specific training.

**What it demonstrates:** Safe isolated real-binary labs on Debian 12; real journal evidence; one shared classification model; linear SVM/Logistic Regression comparison; grouped incident-level evaluation; unseen-service generalization and simple baseline; diagnosis dashboard and manual recommendations.

**Technologies:** Debian 12, systemd --user, journald, Python 3, psutil, scikit-learn, TF-IDF, Pandas, Streamlit, Nginx, Apache HTTP Server, OpenSSH, GitHub.

**Who benefits:** Linux learners, small IT teams, educational laboratories, and researchers investigating operational monitoring; production deployment would require significantly more validation.

**Research honesty:** Generalization is a hypothesis, not an established feature. Publish **measured** held-out OpenSSH performance alongside the Nginx/Apache baseline; if transfer fails, report the failure and error analysis. No automatic repair.

**Screenshots/video:** Show real systemd status, journal errors, ML prediction, confusion matrix, test-service run, restoration. Replace this paragraph with genuine screenshots and video URLs after running Debian experiments.

**Repository/team:** Insert GitHub URL, members and roles, and actual measurements before submitting. Do not invent links or scores.
