# Research log — hypotheses, outcomes, external sources, lessons

Grep here before researching or re-running an idea. One line per outcome; link run ids. Failed ideas stay here permanently.

## Competition & data facts (verified)
- Metric ROC AUC on P(attrition). Test ids start at 699689. Files: train 101 MB, test 42 MB, sample 8 MB (`kaggle competitions files`, 2026-12-07).
- Rules: team ≤3, 5 subs/day, 2 final picks, external data allowed if public and equally accessible, AutoML allowed, no private code sharing.
- **Original dataset is itself synthetic:** author's description says "synthetic dataset generated with NumPy (see gen.py)", 5,000 rows,
  29 columns, CC0, and "a plain gradient boosting model reaches roughly 0.78 ROC-AUC". `gen.py` is **not** among the dataset files, and the author's
  EDA notebook (`uditjain13/employee-attrition-2026-full-hr-analytics-eda`) has no generator code (checked 2026-12-07).
- Original columns: employee_id, age, gender, marital_status, education_level, department, job_role, job_level, monthly_income,
  stock_option_level, salary_hike_pct, years_at_company, total_working_years, years_since_promotion, num_prior_companies, work_mode,
  commute_minutes, overtime_hours_per_week, business_travel_days_per_year, training_hours, manager_support_score, burnout_score,
  engagement_score, work_life_balance_score, performance_rating, last_review_score, uses_ai_tools_at_work, perceived_ai_job_risk, attrition (Yes/No).

## Open hypotheses (untested)
| ID | Hypothesis | Test plan | Priority |
|---|---|---|---|
| H01 | The original label follows a simple NumPy rule (e.g. logistic of linear terms + thresholds); recovering its functional form gives strong features | Fit LR / GAM-style / shallow trees on the original and inspect partial dependences; add the recovered score as a feature | high |
| H02 | Original rows appended to training (flagged) help | E-run `original: rows` vs parent | med |
| H03 | Original-derived per-value target rates (lookup features) help | Fold-safe lookup step vs parent | high |
| H04 | Synthetic-generator artifacts (values off the original grid, rounding, out-of-range) carry signal | EDA, then feature step | med |
| H05 | Treating numerics as categoricals (high-cardinality TE) helps GBDTs | Fold step `te_numcat` | med |
| H06 | Count/frequency encodings help | `features.steps: [count]` | low-med |
| H07 | LR fitted on the original, applied to competition rows, works as a prior-score feature | fold-safe feature step | med |
| H08 | **GLM init score + shallow GBDT** (boost from a logistic-regression margin; low depth) beats deep GBDT, since the signal is additive | LR OOF margin as `init_score`/base_margin inside folds; depth sweep 1–4 | **high** |
| H09 | "Staircase" artifacts at integer boundaries of score features (e.g. engagement, burnout) carry signal: frac part, is-integer, distance to integer | EDA, then label-free global step | high |
| H10 | Class-conditional generative likelihood-ratio features (per-class density models of x, "model the generator") | per-class NB/KDE/GMM LLR fitted in-fold → feature | med-high |
| H11 | Per-value and pairwise target encoding (cross-fit) | fold step `te_value`, `te_pair` | med |
| H12 | Tabular foundation models (TabPFN/TabICL) add ensemble diversity; more context rows help | Kaggle GPU or subsampled contexts; OOF into blend | med (compute-bound on 4 GB GPU) |
| H13 | Ridge/LogReg stacking over many diverse OOFs beats hill climbing for private-LB stability | Phase 6 nested-CV blend comparison | high (phase 6) |
| H14 | Ridge LR on one-hot exact numeric values (per-value additive GLM) is a strong, diverse blend member (Codex T009b) | model kind logreg on numerics-as-categoricals | med |
| H17 | Hierarchical per-value TE (exact value shrunk toward integer-part rate) + digit TE beats flat te_num | `te_hier` fold step | tested E0017/E0018: inconclusive (+0.00005–7); keep as optional blend member |
| H18 | GenTF class-conditional generative transformer LLR adds diversity | Codex T014 implementation, then GPU runs | high (cost: hours) |
| H15 | A small prespecified set of strongly shrunk pairwise TEs helps depth-2 trees (Codex T009b) | `te_pair` with top pairs from E0006 split gains | tested E0020 (screened, 16 bins): rejected −0.00012 for GBDT; pairs may still serve a GA2M-style LR |
| H16 | Early-stopping optimism ≥1e-4 (Codex T009b) | fixed-iteration refit vs ES | med (affects final models) |

## Outcomes (append one line per tested idea)
| Date | Run(s) | Idea | Result | Verdict |
|---|---|---|---|---|
| 2026-12-07 | probe (scratch, not a tracked run) | H01: original label rule. 5k rows, pos rate 0.179, 7 categoricals, 20 numerics. RepeatedSKF 5×3 AUC: LR linear 0.7721±0.020, LR splines 0.7680±0.021, LGBM shallow 0.7697±0.020, LGBM depth-1 (additive) 0.7739±0.022 | No measurable gain from nonlinearity or interactions → original label ≈ additive, roughly linear-logistic + Bernoulli noise (Bayes AUC on original ≈0.77–0.78). Competition LB ≈0.839 ≫ 0.77, so the competition generator has **stronger/different** structure than the original. | H01 partially confirmed (form ≈ linear-logistic). Implication: deprioritize H02 (original rows); test an "original-fitted LR score" feature (H07) |

| 2026-12-07 | T004 (scratch) | Data validation before locking folds | train 699,689 / test 299,867, 27 features (7 cat), 0 nulls, pos rate 0.17792. Adversarial AUC train↔test **0.5011** (no shift); synthetic↔original 0.7827. 0 duplicates (within train, train↔test, train↔original). AUC(id→target) 0.4994, flat rate across id deciles. Numeric values ≈100% on the original's value grid (monthly_income 98.2%); test has no new category values. | Random StratifiedKFold valid → folds `skf_k5_s42` (+`skf_k5_s7`) locked |
| 2026-12-07 | H09 (scratch) | Integer "staircase" in decimal score columns | Integer vs non-integer target rates differ globally (e.g. last_review_score 0.147 vs 0.184, manager_support 0.147 vs 0.182), but local contrast vs ±0.1 neighbours is small and of mixed sign (−0.035…+0.026). Big masses at clip bounds (burnout_score=1.0: 23,437 rows, rate 0.011) → NumPy `clip` artifacts, which trees can already isolate. | H09 weak as a standalone; subsumed by per-value encoding (H05/H11). Low priority |
| 2026-12-07 | E0001 (+s43,s44) | LGBM baseline, 31 leaves, raw features | CV 0.835561 / 0.835558 / 0.835552 (σ_seed 4.2e-6), fold sd 0.00056, ~1 min/run | baseline |
| 2026-12-07 | E0002 vs E0001 | Shallow trees: max_depth 3, 7 leaves | 0.83599 vs 0.83556, Δ+0.00043, p=5e-14, 5/5 | **accepted** |
| 2026-12-07 | E0003 vs E0002 | Purely additive (depth-1 stumps) | 0.83560, Δ−0.00039, p=1e-9, 0/5 → **interactions exist on 700k rows** (answers review item 6; H01's "linear" conclusion held only on the 5k original) | rejected |
| 2026-12-07 | E0004 vs E0002 | H08 GLM init score (linear LR, cross-fitted) + depth 3 | 0.83608, Δ+0.00009, p=0.062, 4/5 | inconclusive (try spline GLM / lower LR) |
| 2026-12-07 | E0005 vs E0002 | H05 te_num (cross-fitted per-value TE of numerics) | 0.83622, Δ+0.00023, p=5e-5, 5/5. **Public LB 0.83783** (offset LB−CV +0.00161) | **accepted** |
| 2026-12-07 | E0006 vs E0002 | Depth 2 (4 leaves) | 0.83615, Δ+0.00016, p=6e-6, 5/5 → shallower keeps helping; low-order interactions | **accepted** |
| 2026-12-07 | E0007 vs E0002 | XGBoost depth 3, GPU (RTX 3050) | 0.83598, Δ−0.00002, p=0.69. Runtime 61 s vs LGBM-CPU 199 s → **use XGB-GPU for fast iteration** (T007 partial) | inconclusive (equivalent) |
| 2026-12-07 | E0008 vs E0002 | CatBoost depth 4, GPU | 0.83617, Δ+0.00018, p=0.0024, 5/5; OOF Spearman vs others 0.995–0.997 (most diverse so far) | **accepted** (as a blend member) |
| 2026-12-07 | blend probe (not recorded) | Blend E0005+E0006+E0007+E0008, weights fitted out-of-fold | rankavg 0.83649 · logit 0.83657 · hill 0.83656 (picks E0005+E0008 50/50) → +0.00035 over best single | blending pays; diversity > more similar GBDTs |
| 2026-12-07 | E0009 vs E0006 | depth 2 + te_num (combine accepted changes) | 0.83635, Δ+0.00020, p=1.6e-4, 5/5 (vs E0005 +0.00013, p=7e-4) → gains stack | **accepted** (best single) |
| 2026-12-07 | E0010 vs E0009 | + te_cat (TE of categoricals) | 0.83630, Δ−0.00006, p=0.04, 0/5 | rejected |
| 2026-12-07 | E0012 | H14 per-value ridge LR (one-hot every exact value, C=0.05) | 0.83504 alone (additive-only ceiling ≈0.835 → interactions worth ≈0.0013); OOF ρ 0.989–0.991 vs GBDTs; logit blend E0009+E0008 0.83661 → +E0012 0.83671 | **accepted** (blend member) |

| 2026-12-07 | E0011 | RealMLP (pytabkit, GPU, 20 epochs, batch 1024) | 0.83296; ρ 0.977–0.989; logit-blend weight −0.05, no gain; 949 s | inconclusive (likely undertrained; revisit on Kaggle GPU) |
| 2026-12-07 | E0013 vs E0009 | GLMBoost: depth-2 + te_num boosted from cross-fitted per-value ridge-LR margin | 0.83603, Δ−0.00033, p=5e-6, 0/5; blend +0.00007 (0.83671→0.83678). Suspect: training-row margins (inner 3-fold, 2/3 data) are noisier than val/test margins (full fold) → train/serve mismatch | rejected (single); test "margin as feature" or full-fit margins later |
| 2026-12-07 | E0014 vs E0009 | XGB-GPU depth 2 + te_num | 0.83636, Δ+0.00001, p=0.79 (same as LGBM, 167 s on GPU) | accepted as blend member |
| 2026-12-07 | E0015 vs E0008 | CatBoost-GPU depth 4 + te_num | 0.83643, Δ+0.00025, p=7.5e-7, 5/5 | **accepted** (best single) |
| 2026-12-07 | B0001 | Logit blend of E0014, E0009, E0015, E0008, E0012, E0013 (nested CV) | 0.83680 (9-member variant 0.83681, no gain). Estimated public LB ≈0.8384 using the +0.0016 offset | submission candidate #2 |
| 2026-12-07 | E0016 vs E0014 | H16 early-stopping optimism: fixed 2460 trees, no ES | 0.836342 vs 0.836362, Δ−0.000019, p=6e-4, 0/5 → ES optimism ≈2e-5 | H16 resolved: immaterial at our 1e-4 decision scale |
| 2026-12-07 | E0006.f7 vs E0009.f7 | Re-confirm te_num on 2nd fold scheme skf_k5_s7 | 0.83609→0.83635, Δ+0.00025, p=7.8e-7, 4/5 (s42 Δ was +0.00020) | **confirmed** |
| 2026-12-08 | E0008.f7 vs E0015.f7 | Re-confirm te_num on CatBoost d4 GPU, skf_k5_s7 | 0.83620→0.83647, Δ+0.00027, p=1.2e-7, 5/5 (s42 Δ was +0.00025) | **confirmed** |
| 2026-12-08 | E0014 vs E0017 / E0018 | H17 hierarchical per-value TE + decimal-digit TE (te_hier), alone / added to te_num, XGB-GPU d2 | 0.83636→0.83643 (Δ+0.00007, p=0.066, 3/5) / 0.83641 (Δ+0.00005, p=0.14, 4/5) | inconclusive: hierarchy adds little beyond flat per-value TE at 700k rows (cells are already large) |
| 2026-12-08 | E0014 vs E0020 | H15 pairs screened inside each training fold (excess chi-square vs additive log-odds) + cross-fit TE on 16-bin pair keys, k=10, XGB d2 | 0.83636→0.83624, Δ−0.00012, p=0.026, 1/5 | **rejected**. Optimism check (review #4-3, fold 0): selected-pair TE AUC train−val gap +0.0004 mean (max +0.0013) vs −0.0008 for te_num controls: small, within single-fold noise; the loss is more likely redundancy with depth-2 trees (coarse pair cells compete with exact per-value splits). Pairs picked: burnout×{wlb, engagement, performance, work_mode, overtime}, manager_support×engagement |
| 2026-12-08 | E0014 vs E0021 | H19 original-data-derived features: per-value attrition rates from the original (m=20) + original-fitted LR margin (alone 0.814 AUC on train), with te_num, XGB d2 | 0.83636→0.83616, Δ−0.00020, p=1.5e-5, 0/5; blend leave-one-out −0.000004 | **rejected**: noisier proxies of what te_num already learns from 700k synthetic rows (the generator sharpened per-value effects vs the original) |
| 2026-12-08 | B0001 vs B0002 | T017: public CC0 OOF bank (dimitriostsiakoulias/s6e12-attrition-oof-test-predictions, 17 members) stacked with our 6 under our CV; fold partition verified identical to skf_k5_s42, all 17 reported AUCs reproduce exactly | bank alone (logit) 0.83743; ours+bank 0.83745 (+0.00065 vs B0001); parameter-free rankavg 0.83721; **public 0.83870** (offset +0.00125, rank ≈242/1071) | **accepted**. Our members add only +0.00002 on top of the bank. Best bank single m016 XGB d2 bin4096 0.83687 > our best 0.83643 → H20 |
| 2026-12-08 | E0019 | T014/T015 GenTF (class-prefixed causal transformer, LLR over 4 random field orders), d128×3, 10 epochs, RTX 3050, 59 min | CV 0.83170 (folds 0.8300–0.8330); add-one to B0003 set −0.000001; rank corr 0.98 with public GenTF/Bayes-AR members | **rejected as member**. Undertrained vs public 192–256-wide/20-epoch versions (0.8361–0.8362), but even those add only +0.00003 to the bank stack (qiuqiuh group) → GenTF scaling is not a differentiator; deprioritized |
| 2026-12-08 | Stacker comparison (B0002 set, 23 members) | Review #5-3: rankavg / logitavg / hill / logit C∈{1e-4..1} / non-negative logit C∈{0.01..100}, nested-CV scored | logit 0.837451 (C=1) ≈ nnlogit 0.837443 ≈ logit C=1e-3 0.837445; hill 0.837402 (6 members); rankavg 0.837215 | all fitted stackers within 1e-5; prefer non-negative for final picks unless the signed gap grows |
| 2026-12-08 | B0003 | T017 expansion: CC0 banks qiuqiuh (26 members; folds verified bijective; `champion_stack` excluded), zebra 5-fold (16; folds declared), zebra 10-fold (30; flagged mismatched folds); de-dup at rank corr ≥0.999 (only within-bank duplicates found) → 71 members | **signed logit 0.837704** (+0.00025 vs B0002), nnlogit 0.837586, rankavg 0.837226. Group contributions (nnlogit LOO): dimitrios +0.00024, zebra10 +0.00009, zebra5 +0.00003, qiuqiuh +0.00003, **ours −0.00001** | accepted (ordinary OOF stacking on shared folds, NOT nested). Our models add nothing: differentiation must come from new model families |
| 2026-12-08 | Nested check B0001 (outer fold 0) | Reviews #3-1/#4-1: strictly nested confirmation (`attrition.nested`, 24 inner refits; inner models never see fold 0 rows or labels, incl. early stopping) vs standard OOF weight fitting, logit blend of 6 | nested 0.8369496 vs standard 0.8369494 (Δ +2e-7); weights E0008 0.30, E0013 0.30, E0015 0.22, E0014 0.10, E0009 0.05, E0012 0.03 | **indirect meta-leakage not measurable** for a 6-member logit blend on 560k rows. Extends to our refittable members only; bank stacks (71 members) remain ordinary OOF stacking |
| 2026-12-08 | E0014 vs E0022 | H20 exact per-value splits: XGB d2 + te_num with max_bin 4096 (bank m016 uses bin4096) | 0.83636→0.83631, Δ−0.000056, p=0.013, 0/5; add-one to B0003 set −0.000007 | **rejected**: with te_num already carrying per-value rates, finer raw bins add variance, not signal. m016's edge must come from its other parts (npt5 RF-in-boosting, 190 features) |
| 2026-12-08 | B0003 error analysis | Review #6-1 (experiment-analyst; docs/analysis/2026-12-08-b0003-errors.md): residual maps per value / pair / triple, rank errors, member disagreement, row-consistency indicators; every correction estimated on folds ≠ k, scored on fold k | max single-cell |z| 2.17 over 443 cells; pair cell max z 4.70 of ~22k (chance level); 0 duplicate rows; residual LightGBM on raw features + stack logit as init: d2 −3.7e-5, d3 −5.3e-5 (0/5 folds) | **no exploitable low-order residual structure**: the stack is at the P(y\|x) ceiling reachable with per-value + low-order models. Remaining levers: member variance (seeds/bagging), genuinely different information (T022 challenge) |
| 2026-12-08 | E0014 vs E0023 | Review #6-2 / Codex T021: rebuild of zebra k8/k9 (EB staircase per-value log-odds TE, exact pair residual tokens screened per inner fold, 3-way residual TE; LightGBM extra-trees d5, lr 0.03), 10.6 min CPU | 0.83550 (Δ−0.00086 vs E0014, 0/5); add-one to B0003 set +0.000006 (logit) / −0.000005 (nnlogit); max rank corr 0.9946 | **rejected**. Spec-level rebuild misses zebra's 0.83705 by 0.0016 (exact recipe/hyperparameters unpublished; 10-fold training also helps the original). Not pursued further: even the original is already in B0003, and the error analysis shows no residual structure for it to add |
| 2026-12-08 | B0003 / B0004 public LB | User submissions | B0003 CV 0.837704 → public 0.83888 (+0.00118); B0004 (no 10-fold bank) 0.837561 → 0.83884 (+0.00128) | CV ranking reproduced on public LB for all 5 submissions; zebra10 inclusion +0.00014 CV / +0.00004 public (within paired LB noise 0.00016) |
New hypothesis from this probe: **H07** — an LR fitted on the original and applied to competition rows (prior score feature) helps GBDTs. Test after E0001.

## External sources
| Source | License | Provenance | Relevance | Measured ΔCV | Status |
|---|---|---|---|---|---|
| kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026 | CC0-1.0 | NumPy-synthetic; generator of the competition data's distribution | direct (same schema) | — | downloaded, untested |
| S6E12 public discussions (titles via `kaggle competitions topics list`, 2026-12-07): "signal is additive, shallow trees win (CV ~0.835)"; "dropping tree depth + GLM init score +0.00111 LB"; "GLMBoost + RealMLP CV 0.83705/LB 0.83849"; "staircase at integer boundaries of scores"; "per-value + pair TE CV 0.8363"; "Pure-Bayes GenTF + CatBoost 0.83867 LB"; "TabPFN-4: more rows > FE"; "20/80 split simulated on OOF"; stacking pitfalls (nested 10-in-5 folds, rank-scaled test files) | public forum (rules allow public sharing) | community claims, **unverified** | → H08–H12 | — | ideas only; never import their OOFs/folds |
| Past PS winners: S6E2 1st (diversity, Optuna OOF selection, **Ridge** blender > hill climbing; "signals from the original"), S5E12 1st (hill climbing + ridge), S6E3 1st (4-level stack; KNN, DAE, PCA, TE features; "synthetic generation process as signal"), S6E10 1st (tabular foundation models + tabular LLMs; secondary claim of generative-LLR winners) | Kaggle writeups (JS-rendered; read via search snippets only) | public | → H10, H12, H13 | — | ideas only |

## Competitive intelligence register
Public S6E12 notebooks (pulled 2026-12-07 via `kaggle kernels list --competition playground-series-s6e12 --sort-by scoreDescending`). Code is public; reproduce ideas in our own CV.
| Source | Method (summary) | Inputs | Reported | Reproducibility | Our measured Δ |
|---|---|---|---|---|---|
| goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83897 | 265-OOF public bank + GenTF bag stack | public OOF datasets | LB 0.83897 | see docs/intel/2026-12-07-codex-T013-public-notebooks.md | — |
| jinusun/s6e12-generative-tf-265-bank-lb-0-83891 | Generative transformer + 265 bank | public OOF datasets | LB 0.83891 | see docs/intel/2026-12-07-codex-T013-public-notebooks.md | — |
| megayak/s6e12-per-value-te-glm-boosted-shallow-trees | per-value TE + GLM-boosted shallow trees | competition data | — | reproduced in spirit (E0009, E0013) | te_num +0.0002; GLMBoost −0.0003 single |
| lucifer19/s6e12-the-generator-sharpened-every-driver | generator analysis | competition + original | — | see docs/intel/2026-12-07-codex-T013-public-notebooks.md | — |
| shahriarahmedseam/s6e12-genar-hier-pvte-242-stack-0-83887 | GenAR + hierarchical per-value TE + 242 stack | public OOFs | LB 0.83887 | see docs/intel/2026-12-07-codex-T013-public-notebooks.md | — |
| asteriospanoras/s6e12-eda-oof-bank-best-public-score-explained | OOF bank explained | public OOFs | — | see docs/intel/2026-12-07-codex-T013-public-notebooks.md | — |
| davutkursun/s6e12-nested-stack-of-public-oofs-cv-0-8377 | nested stack of public OOFs | public OOFs | CV 0.8377 | see docs/intel/2026-12-07-codex-T013-public-notebooks.md | — |
| zhurunda/s6e12-non-tree-diversity-oof-bank-0-83897 | non-tree diversity + OOF bank | public OOFs | LB 0.83897 | see docs/intel/2026-12-07-codex-T013-public-notebooks.md | — |
Findings (Codex T013, read-only; numbers are author claims, unverified):
- The 0.83897 cluster is largely variants of one shared prediction file (Areeb V47), often with LB-tuned rank corrections → **public-LB overfit risk** for those teams. Honest stack CVs ≈ 0.8377–0.8379 (vs our 0.83680).
- Best own-model notebooks: Megayak own stack CV 0.83716; Seam Own-6 0.837383. Ideas: **hierarchical per-value TE**, **screened pair TE (+0.00050 from 10 pairs on an additive model)**, digit TE, GLM-margin trees, GenTF/GenAR.
- **GenTF**: class-prefixed causal transformer over field tokens (one-decimal fields → integer + digit tokens; income → leading-3-digits + tail), random field orders in training; score = Σ log p(x|y=1) − Σ log p(x|y=0) averaged over K orders + log prior odds. 192–256 wide, 4–6 layers, 20–30 epochs OneCycle; 2.4–4.4 h/seed. Ensemble lift reported +0.00006 to +0.00011 (Good · Part 4).
- **Shared-fold stacking leak measured publicly: +0.000155 apparent lift** (Davut). Our 6-member bound was ≤4e-5, but large banks need outer-contained refits.

## Lessons
- (none yet)
