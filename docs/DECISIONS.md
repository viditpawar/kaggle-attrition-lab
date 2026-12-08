# Decisions (ADR-style, append-only)

Format: `D###` · date · decision · why (evidence) · status. Evidence = run ids, tests, measured outputs, review refs.

**D001 · 2026-12-07 · Validation = fixed StratifiedKFold(5) by id; OOF CV AUC is the selection signal.**
Why: public LB top-20 spread is 0.00048 (#1 0.83945 vs #20 0.83897, leaderboard 2026-12-07), which is at or below public-LB sampling
noise, so the public LB can't rank candidates. ~700k training rows give a much tighter CV estimate. Folds are locked only after the
shift, duplicate and ID checks (T004). Status: adopted (pending T004).

**D002 · 2026-12-07 · Acceptance rule = ΔAUC > 2·σ_seed AND ≥4/5 folds improve; periodic re-confirmation on a second fold seed.**
Why: guards against repeated-testing / CV-overfitting with dozens of hypotheses; σ_seed is measured, not assumed. DeLong p-value is reported
alongside as a secondary signal. Status: adopted.

**D003 · 2026-12-07 · Tooling = uv + Python 3.12; CSV/JSONL tracking in Git; no MLflow/W&B/Hydra/DVC.**
Why: system Python 3.14 lacks wheels for parts of the stack; plain files are diffable, and readable by every agent and the external reviewer. Status: adopted.

**D004 · 2026-12-07 · Early stopping on the validation fold (GBDTs).**
Why: standard practice. It adds a small optimistic bias that is the same across GBDT runs, so comparisons stay fair. Revisit for final models
(fixed iterations from CV). Status: adopted, known limitation.

**D005 · 2026-12-07 · Multi-agent roles: Claude lead (sole writer of main worktree + memory); Codex sandboxed (read-only reviews, worktree implementation); ChatGPT reviews pushed commits.**
Why: prevents conflicting edits and keeps one validated source of truth. Status: adopted.

**D006 · 2026-12-07 · Acceptance rule revised (supersedes D002's σ_seed criterion): accept iff Δ>0 AND paired DeLong p<0.05 on full OOF AND ≥4/5 folds improve.**
Why: measured σ_seed = 4.2e-6 (E0001 seeds 42/43/44: 0.835561/0.835558/0.835552), so a 2σ_seed rule would accept noise-level gains.
The relevant uncertainty is row sampling: full-OOF paired DeLong SE ≈ 5.4e-5 (seed twins). LB noise from 200 OOF resamples: public (20%) AUC sd 0.00191,
private (80%) 0.00083, public paired difference sd 0.00016 for near-identical models. Re-confirmation on `skf_k5_s7` is unchanged. Status: adopted.
