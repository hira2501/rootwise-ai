# Replace the GitHub repository's competing versions with one final version

This is intentionally a **code migration**, not deletion of experimental evidence. The local `data/`, `models/`, `reports/`, `.venv/`, and Git history survive. Earlier implementations are backed up outside the repo so the GitHub default branch displays only the final implementation.

1. Extract this ZIP to `~/Downloads/RootWise-AI-Final-Clean` (a separate folder).
2. Ensure your existing Git repository at `~/Downloads/rootwise-ai-ml-cross-service` is clean (`git status --short`). If not, commit/stash your current work before migration.
3. Run:

```bash
bash ~/Downloads/RootWise-AI-Final-Clean/scripts/update_existing_git.sh \
  ~/Downloads/rootwise-ai-ml-cross-service
```

4. In the existing repo, activate your `.venv` and run the tests. The script **only stages changes**; review every deletion/creation using `git status --short` and `git diff --cached --stat`.
5. Run `python -m rootwise.final adopt-validated` to preserve the exact two-stage model already tested on SSH (or run `train` only if that model is unavailable). Use `python -m rootwise.final lab-install` to refresh user units after replacing code.
6. Evaluate Redis *only once*, after freezing the model. Run `python scripts/export_public_results.py`, inspect public aggregates and only then push.

```bash
git diff --cached --check
git status --short
git commit -m 'Consolidate RootWise AI into final two-stage model and Redis holdout'
git push origin main
```

**Note:** The scripts do not impersonate your GitHub account, and they cannot upload from the assistant's environment. Confirm your remote and identity locally with `git remote -v` and `gh auth status`.
