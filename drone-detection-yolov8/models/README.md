# Trained Models

Trained weights are not committed to this repo (binary `.pt` files bloat git history).

After running `src/train.py`, your best weights will be at:
```
runs/detect/<run_name>/weights/best.pt
runs/detect/<run_name>/weights/last.pt
```

Recommended: once trained, upload `best.pt` to a GitHub Release for this repo, or to
Google Drive / Hugging Face Hub, and link it here so others (and your internship
evaluators) can download the ready-to-use model without retraining, e.g.:

```
## Download
- best.pt (v1.0): <link-to-release-or-drive>
```

`runs/` and `*.pt` are already excluded via `.gitignore` — only add specific weight
files back with `git add -f` if you intentionally want to commit one.
