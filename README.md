# kaggle-attrition-lab

Competitive ML workspace for **Kaggle Playground Series S6E12 — Predicting Employee Attrition**
(binary classification, ROC AUC, deadline 2026-12-31 23:59 UTC). Built for reproducible, CV-driven experimentation by a
small multi-agent team: Claude Code (lead), Codex CLI (delegated engineering and second opinions), ChatGPT (external reviewer).

## Reviewer guide (start here)
Read in this order. Everything needed to judge progress is in Git; data and model artifacts are not.
1. [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md): current phase, best runs (auto-generated table), noise floor, blockers, priorities.
2. [`experiments/results.csv`](experiments/results.csv): every run with OOF CV AUC, per-fold AUCs, status (accepted/rejected/…), public LB if submitted.
   Full provenance per run (config, git sha, fold/data hashes, library versions) is in `experiments/registry.jsonl`.
3. [`docs/DECISIONS.md`](docs/DECISIONS.md): significant decisions and their evidence.
4. [`docs/RESEARCH.md`](docs/RESEARCH.md): hypotheses, outcomes including failures, external sources, lessons.
5. [`docs/reviews/`](docs/reviews/): previous Codex and ChatGPT reviews, with what was adopted or rejected and why.
6. [`docs/ROADMAP.md`](docs/ROADMAP.md) / [`docs/HANDOFF.md`](docs/HANDOFF.md): plan and latest session handoff.

**Feedback format:** numbered recommendations, each with (a) the problem or opportunity, (b) the evidence in the repo,
(c) a concrete, testable change. Each one is triaged with an evidence-based verdict.

## Setup
```bash
winget install astral-sh.uv          # or see https://docs.astral.sh/uv/
uv sync                               # Python 3.12 env + deps
uv run python scripts/install_git_hooks.py
# accept the competition rules on kaggle.com first; Kaggle CLI credentials stay in ~/.kaggle (never in the repo)
kaggle competitions download -c playground-series-s6e12 -p data/raw && unzip data/raw/*.zip -d data/raw
kaggle datasets download uditjain13/employee-attrition-and-hr-analytics-2026 -p data/external/original --unzip
uv run python -m attrition.manifest verify
uv run pytest
```

## Layout
| Path | Purpose |
|---|---|
| `src/attrition/` | data loading, fold schemes, features, model wrappers, train CLI, evaluation (DeLong), tracking, report, submission |
| `configs/experiments/E####.yaml` | one config per experiment; `configs/data_manifest.json` holds data checksums and schema fingerprints |
| `experiments/` | `results.csv` + `registry.jsonl` (written only by the CLI) |
| `docs/` | project memory (state, roadmap, decisions, research, handoff, reviews) |
| `tests/` | CV, leakage canary, DeLong, submission validation, end-to-end train, repo hygiene |
| `data/`, `artifacts/`, `submissions/` | local only (gitignored) |

Rules for agents are in [`AGENTS.md`](AGENTS.md).
