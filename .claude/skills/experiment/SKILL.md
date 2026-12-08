---
name: experiment
description: Run one CV experiment end-to-end (hypothesis → config → train → significance vs parent → record verdict). Use for any new model/feature/data idea.
---

1. `grep -n "<idea keyword>" docs/RESEARCH.md`. If the idea was already tested, stop and report the prior result.
2. Next id = highest `E####` in `uv run python -m attrition.report --top 999` + 1. Copy the parent config to
   `configs/experiments/E####.yaml`; set `id`, `parent`, `hypothesis` (one sentence, falsifiable). Change ONE thing.
3. Smoke test: `uv run python -m attrition.train --config <cfg> --subsample 0.1 --no-record`.
4. Full run (background if > 2 min): `uv run python -m attrition.train --config <cfg> [--device gpu]`.
5. `uv run python -m attrition.evaluate compare <parent> E####`. Verdict per AGENTS.md (D006): **accepted** only if Δ>0 AND DeLong p<0.05
   AND ≥4/5 fold wins; small positive Δ that fails either test → `inconclusive`; else `rejected`.
6. `uv run python -m attrition.report --set E#### status=<verdict> note="<Δ, folds, p>"`.
7. Append one line to RESEARCH.md "Outcomes" (date, run ids, idea, Δ/folds/p, verdict). If the idea changed the pipeline
   (new feature step / model), add a decision to DECISIONS.md only when it is accepted.
8. Commit: `exp(E####): <idea>, CV <auc> (Δ<±x>, <w>/5 folds) <verdict>` (config + results.csv + registry.jsonl + docs).
Never write a number you did not just read from command output.
