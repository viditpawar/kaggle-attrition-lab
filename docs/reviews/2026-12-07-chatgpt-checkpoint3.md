# Review: checkpoint #3 (commit 12a6f2e) — chatgpt — 2026-12-07

Scope: full repo at 12a6f2e (best blend nested CV 0.836802, public LB 0.83824). Relayed by the user.

## Recommendations (summarized)
1. Audit ensemble.py for indirect meta-validation leakage (Codex); implement a strictly nested or independent confirmation for the strongest ensembles.
2. Address H16 now (early stopping on the validation fold vs fixed iterations / inner ES); quantify the optimism before accepting ~1e-4 gains.
3. Confirm major improvements on the second locked fold scheme; account for multiple testing and adaptive CV overfitting.
4. Identify and reproduce the strongest permitted public S6E12 notebooks and prediction banks.
5. Investigate GenTF-style generative modeling, class-conditional density / likelihood-ratio features, synthetic-generation characteristics.
6. Prioritize TFMs, TabM, GA2M, regularized pairwise interactions, original-data features, stronger NNs.
7. Explain why shallow trees + per-value TE work; build specialized models that exploit the structure.
8. Use external prediction artifacts only after verifying license, provenance, fold compatibility, leakage; keep attribution.
9. Use Codex for genuinely different approaches, not near-identical GBDT tuning.
10. HANDOFF / hand-written PROJECT_STATE are stale; refresh automatically; fresh sessions must resume without scanning.
11. Maintain a competitive-intelligence register (URLs, methods, reproducibility, measured gain).
12. Continue autonomous commits/pushes; keep manual approval for submissions.

## Triage (by lead)
| # | Verdict | Evidence / action |
|---|---|---|
| 1 | Adopted (bounded + check) | Codex T009b already audited this (docs/reviews/2026-12-07-codex-leakage-audit.md #3). Measured bound: on the B0001 member set, equal weights with nothing fitted score 0.83676 vs fitted logit 0.83680, so weight fitting contributes ≤0.00004 and any indirect leakage is at most that. The public score moved in the same direction (E0005→B0001: ΔCV +0.00058, ΔLB +0.00041). For stacks with >20 inputs: compare against rankavg and against weights fitted on `skf_k5_s7` OOFs |
| 2 | **Done** | E0016 (fixed 2460 trees, no ES) vs E0014 (ES): Δ −0.000019, p=0.0006, 0/5 folds. ES optimism ≈2e-5, below the 1e-4 decision scale. D004 stands; final members may use fixed iterations |
| 3 | Adopted (running) | Re-runs on `skf_k5_s7`: E0006/E0009 (te_num) on CPU, E0008/E0015 (te_num on CatBoost) on GPU. AGENTS acceptance rule already requires periodic re-confirmation. A count of tested hypotheses is visible in results.csv (all outcomes recorded) |
| 4 | Adopted (in progress) | Top 8 public notebooks pulled (2026-12-07); Codex T013 is extracting methods, inputs, fold schemes and GenTF details → competitive-intelligence register in RESEARCH.md. Finding so far: the whole 0.83897 cluster comes from public 265-OOF-bank + GenTF stacks |
| 5 | Adopted | H10 (class-conditional generative LLR) raised to top priority; GenTF reimplementation after T013 |
| 6 | Adopted, ordered by cost | TabM (wrapper exists, cheap on GPU) next; GA2M ≈ our per-value LR + pairwise terms (H14/H15); TFMs limited by the 4 GB GPU → Kaggle notebooks if needed |
| 7 | Adopted | Working explanation: the original generator is additive per-value with Bernoulli noise (H01) and the synthetic generator sharpens per-value effects and adds low-order interactions (E0003 vs E0002). Exploited via per-value TE / per-value GLM / GLMBoost; E0013 analysis pending |
| 8 | Adopted (policy) | Public OOF banks only with a recorded license/attribution, fold-scheme check (must match or be refit), and a test-only usage mode if folds differ |
| 9 | Adopted | Codex assigned T013 (intel) and generative-model work, not GBDT tuning |
| 10 | Adopted | PROJECT_STATE "Key numbers" now points to the auto-generated block for best runs; HANDOFF refreshed at each milestone |
| 11 | Adopted | RESEARCH.md → "Competitive intelligence register" table |
| 12 | Adopted | unchanged |

## Status update — 2026-12-08 (review re-sent by the user; no new items)
| # | Status now |
|---|---|
| 1 | Reviewer #4 correctly noted that the rankavg↔logit gap is not a leakage bound. Strictly nested check implemented (`attrition.nested`, Codex T020, merged); running on B0001 outer fold 0. Bank members cannot be refit, so for bank stacks the parameter-free rankavg (0.83721) is the leak-free floor |
| 2 | Done: ES optimism ≈2e-5 (E0016) |
| 3 | Done for te_num: confirmed on skf_k5_s7 for LGBM (+0.00025) and CatBoost (+0.00027, 5/5). Every tested hypothesis is in results.csv (22 experiments, 8 rejected/inconclusive) |
| 4 | Done (first bank): CC0 bank `dimitriostsiakoulias/s6e12-attrition-oof-test-predictions` imported via `attrition.banks` (folds identical to skf_k5_s42, all 17 AUCs reproduced) → B0002 CV 0.83745, public 0.83870 |
| 5 | GenTF E0019 training (Codex T014 implementation) |
| 6 | Original-data features tested (E0021): rejected −0.00020. Pair TE (E0020): rejected for GBDT. TabM / RealMLP retraining next (bank versions beat ours by 0.0005–0.0007) |
| 7 | New lead from the bank: exact per-value splits (XGB max_bin 4096, m016 0.83687) → E0022 queued |
| 8 | Policy applied in `attrition/banks.py` (license, fold partition, AUC recomputation, attribution in RESEARCH) |
| 9–12 | Unchanged / ongoing |
