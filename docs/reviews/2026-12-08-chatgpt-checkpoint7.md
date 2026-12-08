# Review: checkpoint #7 + next-phase directive (commit 4820c78) — chatgpt — 2026-12-08

Relayed by the user. Full text below (headings kept), then triage.

## 1. Primary objective
Top-three finish on the FINAL PRIVATE leaderboard of S6E12. Not a respectable ranking, a high public score or roadmap completion; every
decision serves the private-LB objective. Deadline 2026-12-31 23:59 UTC (~23 days). Do not prematurely conclude that we have reached the
attainable performance ceiling.

## 2. Confirmed Kaggle submission results
User submitted B0003 and B0004.
| Submission | CV AUC | Public LB |
|---|---:|---:|
| E0005 | 0.836224 | 0.83783 |
| B0001 | 0.836802 | 0.83824 |
| B0002 | 0.837451 | 0.83870 |
| B0004 | 0.837561 | 0.83884 |
| B0003 | 0.837704 | 0.83888 |
B0003 is the best submission (+0.00105 public since the first). Record both results, update state/handoff/research, commit and push.

## 3. Independent repository review (through 4820c78)
Approved: bank integration; version + sha256 enforcement; external-data eligibility docs; tracking/reproducibility; alternative-fold
confirmation; B0003/B0004; strict nested validation for refittable models; Codex T022; B0003 residual analysis; evidence-based rejections;
persistent memory and multi-agent collaboration. Primary weakness: our independent models add ≈0 to the strongest public ensemble; no
independent competitive advantage yet.

## 4. Strategic correction
Do not enter finalization. Null results establish diminishing returns for the approaches tested, not a Bayes-optimal ceiling. Enter a
Competitive Differentiation Phase; most compute/tokens to genuinely new approaches, stronger independent models, measurable ensemble gains.
B0003 is the benchmark until beaten.

## 5. Refresh competitive intelligence
Sweep latest leaderboard, notebooks + revisions, discussions, public OOF/test datasets, GitHub repos, past Playground winners, recent tabular
ML research, TFMs; prioritize what earlier research did not cover; don't re-analyze unchanged notebooks. Per solution: URL/date, reported
CV/LB, approach, dependencies, licensing, folds, leakage/LB-overfit risk, duplication of existing members, reproducibility, compute,
potential add-one to B0003. Separate verified results from claims; keep the intel register.

## 6. Tabular foundation models — high priority
Evaluate TabPFN, TabICL and other credible TFMs. Not 700k rows directly: context selection (stratified subsampling, kNN retrieval, cluster
context), multiple-context ensembles, feature transforms, context-size optimization, bagging, distillation if justified. First compatibility,
licensing, resources, a small reproducible pilot; scale only on evidence. Evaluate local hardware and free Kaggle GPUs; ask before consuming
resources that need authorization; never incur costs.

## 7. Independent model differentiation
Codex: independent research + implementation of model families absent/under-represented in the 71-member ensemble (semi-supervised
representation learning, discriminative field-token transformers, interaction NNs, DeepFM, TabM/DCNv2 variants, regularized additive
interaction models, density-ratio estimation, distribution-aware synthetic modeling, conditional MoE, BPE/PMI representations, structured EB,
kernel/similarity methods). Ranked falsifiable hypotheses; Claude assesses before allocating compute; no duplicated research between agents.

## 8. Generator and distribution research
Continue on the synthetic nature (discretization, conditional distributions, value grids, dependencies between feature groups, hierarchy,
poorly represented interactions, original↔synthetic differences, latent populations, class-conditional dependencies) without repeating
rejected hypotheses absent new evidence. Only permitted data; no leaked labels, LB probing or private resources. Shallow-tree performance is
not proof of the generator's interaction order.

## 9. Complete the controlled kNN experiment
Frozen T022 #1 spec (distance, k, weight, validation, within-risk permutation controls); measure vs baseline and add-one to B0003; reject and
move on if it does not beat the placebo.

## 10. Variance reduction
Multi-seed bagging, alternative fold counts, repeated CV, larger training-fold coverage, different representations, complementary
regularization, lower LR, independent initialization, diversity-oriented selection; strongest bank families first; quantify gain vs runtime.

## 11. Public prediction bank expansion
Remaining strong banks (large OOF stacks) with eligibility/licensing, attribution, pinned versions + checksums, row alignment, finiteness,
scale, fold provenance, de-duplication, exclusion of undocumented fitted stacks; measure new information; no size for its own sake.

## 12. Ensemble optimization
Signed/non-negative/ridge/rank stacking, diversity-aware selection, group-level regularization, conditional stacking, robust weighting across
splits, calibration-aware transforms, pruning, residual-aware selection. Watch adaptive overfitting; never LB-fitted weights. Keep B0003 and
B0004 as stable benchmarks / provisional finals; do not select finals yet.

## 13. Validation and statistical rigor
Per candidate: standalone CV, add-one vs B0003, paired uncertainty, per-fold wins, alternative-fold confirmation, residual diversity, rank
correlation, runtime, memory, robustness, private-LB generalization. Correct PROJECT_STATE's claim that rankavg vs learned blend bounds
meta-leakage; B0001 one-fold nested check does not establish B0003's leakage. Distinguish strictly nested / ordinary OOF stacking /
mixed-fold public stacking / independent holdout.

## 14. Computational and token efficiency
Pilots first; compute by expected information gain; predefined stop criteria; no repeated rejected hypotheses; no full-repo rereads; short
planning; concise briefs; parallel CPU/GPU; watch memory; no unnecessary dependencies/infrastructure.

## 15. Persistent project memory
Keep AGENTS/CLAUDE/PROJECT_STATE/HANDOFF/ROADMAP/DECISIONS/RESEARCH/reviews/intel register/results/registry in sync; HANDOFF never lists
finished work as running; save and triage this review; concise session-start context.

## 16. Autonomous execution and GitHub
Continue autonomously (research, implement, run, delegate, merge, install appropriate deps, document, commit, push). Approval still required
for submissions, costs, resources needing authorization, destructive ops, force pushes, security-sensitive changes, visibility.

## 17. Immediate execution order
1 record scores · 2 update memory · 3 save/triage review · 4 refresh intel · 5 Codex novel-model research · 6 TFM feasibility · 7 kNN
experiment · 8 highest-value new hypotheses · 9 measure add-one vs B0003 · 10 iterate, document, commit, push. Do not finalize; do not settle
for 0.83888.

## Triage (by lead)
| # | Verdict | Evidence / action |
|---|---|---|
| 2 | **Done** | results.csv: B0003 public 0.83888 (offset +0.00118, ≈#122/1071 on the Dec-8 04:39 snapshot), B0004 0.83884 (+0.00128, ≈#165). CV order = LB order for all 5 submissions |
| 4 | Adopted, with a stated disagreement | We stay in differentiation mode. Our evidence still says the remaining gap to #3 (0.83907 public, Dec 8) is mostly LB noise among teams sharing the same banks; we will report that honestly while searching. Stop criteria per hypothesis below |
| 5 | Adopted (T024) | Delta sweep only: notebooks/datasets updated after the T013 cut-off (2026-12-07), new banks de-duplicated against our 104 pinned files |
| 6 | Adopted (T025, pilot first) | TabPFN v2 / TabICL: license check, CPU/4 GB-GPU feasibility, pilot on 10k-row contexts for one fold; scale (kNN-retrieved contexts, multi-context bagging) only if the pilot member adds > +2e-5 to B0003 on that fold. Kaggle GPU asked separately |
| 7 | Adopted (Codex T026) | Codex: ranked, falsifiable novel families + implementation of the top one in a worktree; lead assesses before full runs |
| 8 | Adopted | Only hypotheses not in RESEARCH/T022 |
| 9 | Adopted (T023) | Frozen spec from T022 #1, s42 + s7, within-risk permutation placebo; stop if real ≤ placebo |
| 10 | Adopted (cheap first) | Seed-bag our strongest refittable family (XGB d2 te_num) ×5 → add-one vs runtime; also 10-fold version (larger training coverage) |
| 11 | Adopted | Via T024 sweep |
| 12 | Adopted | Group-regularized + pruned stackers evaluated with nested weight CV; adaptive-overfitting guard: every stacker choice re-scored on `skf_k5_s7`-assigned weight folds |
| 13 | **Done** (PROJECT_STATE corrected) | Wording now distinguishes the four validation types |
| 14–16 | Adopted | — |
