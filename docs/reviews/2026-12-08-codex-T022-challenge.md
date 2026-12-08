## T022 · Read-only modeling challenge

The clearest structural finding is that **an exact salary match to a unique original row carries information about that row’s department and role**. The strongest ranking lead is **smoothing label residuals across similar competition rows**. Its gain was positive on four B0003 fold samples and mixed on the second fold seed. Neither result establishes a material improvement over B0003.

I used the locked folds and existing OOF predictions. For the B0003 offset probes, I fitted the correction on one half of each fold and scored the other. The shared and mismatched base folds still limit what these probes establish. Gain ranges below are observed pilot spreads in absolute ROC AUC, used as planning ranges. No files were edited. [Project state](D:/GitHub/kaggle-attrition-lab/docs/PROJECT_STATE.md) · [Checkpoint 6](D:/GitHub/kaggle-attrition-lab/docs/reviews/2026-12-08-chatgpt-checkpoint6.md)

### Ranked hypotheses

**1. Similar synthetic rows share label residuals across the full feature vector.**  
I added `0.25 × mean residual of 32 neighbors` to the base logit using standardized numeric distances and categorical mismatches. Against B0003 on 18,000 queries per fold, s42 folds 1–4 gained **+0.00002225, +0.00000744, +0.00005688, +0.00000205**. Against E0009 on s7, the first three folds gave **−0.00005788, +0.00004816, +0.00003190**. Within-risk residual permutations matched or beat those results **34/40, 6/40, 5/40** times. Health-only neighbors lost AUC at the same weight on the initial E0014 probe.  
Per-value and pair encodings pool predefined cells. A full-row neighbor graph can link rows that agree across many fields without sharing a token. **25-minute test:** Freeze the distance, neighbor count and weight. Complete the s7 folds with disjoint reference and query rows, add within-risk permutation controls, and require an add-one gain on B0003 as well as a matched single-model baseline. **Gain range: −0.000058 to +0.000057.**

**2. The generator preserves parts of a source row, and the closest matches may retain its label residual.**  
Among **45,545** sampled rows with a unique exact original salary match and the same job level, department agreed **35.4660%** of the time and role **14.8798%**. A nearby different salary at the same level gave **28.2446%** and **10.6181%**. In a separate **3,554-row** sample passing the fixed closeness gate, the donor label had AUC **0.538259** and the donor’s source-model residual correlated **0.014084** with the B0003 residual. The gated offset gained **+0.00000440** pooled.  
Salary TE pools all competition rows with that value. The donor hypothesis uses agreement across the rest of the row to decide when the source label is relevant. **20-minute test:** Fit one gated donor-residual coefficient, hold out whole source donors during calibration, and shuffle donor labels within grade and source-risk bands as a control. **Gain range: −0.000019 to +0.000022.**

**3. Source-like rows follow a different mix of label drivers.**  
On the same standardized inputs, synthetic-to-original logistic coefficient ratios were **1.638** for burnout, **2.271** for engagement, **0.741** for overtime and **0.809** for manager support. A synthetic score recalibrated on source folds reached **0.779036** source AUC, versus **0.767359** for a source-only refit. I projected out the shared score and gated the remaining original-versus-synthetic contrast by an original-domain classifier. That offset gave **−0.00001406** pooled against B0003.  
E0021 supplied a global source score. The gated hypothesis asks whether the *relative weights* of drivers change with source resemblance. **20-minute test:** Freeze a contrast using those four drivers, cross-fit the domain gate, and compare the gated and ungated contrasts against the same baseline. **Gain range: −0.000039 to +0.000010.**

**4. Field boundaries hide continuous variation that other fields can recover.**  
Promotion exceeded tenure in **876 train, 366 test and 0 original** rows. Their observed train attrition was **0.26598174**, versus **0.26696771** from B0003 after global recalibration. A source-trained proxy for pre-clip burnout reached **0.679206** AUC among the **23,437** rows at `burnout_score=1`, but its B0003 residual correlation was **0.004405**. The combined pre-clip proxy correction lost **0.00006246** pooled.  
A boundary token merges potentially different latent scores. A structural proxy can order rows inside that token with a single feature. **15-minute test:** Fit a censored burnout model using source covariates, freeze it, and test one offset within the `burnout_score=1` slice. Score both slice AUC and global add-one AUC. **Gain range: −0.000177 to −0.000014** for the pre-clip pilot.

**5. Rare combinations have different label reliability.**  
I formed label-free joint surprise scores from five blocks of fields using pooled train and test counts. In the fifth risk decile, the high joint-surprise slice had **0.09186679** observed attrition versus **0.08391996** predicted, across **8,828** rows. Across the full sample, the surprise-by-risk temperature correction lost **0.00004894**. An asymmetric flip proxy based on marginal rarity and rounding lost **0.00005653**.  
A row can be unusual across several fields even when its individual values are common. A reliability gate would change the risk slope or tail probabilities for that row. **20-minute test:** Freeze one joint-surprise score and fit two parameters for lower- and upper-tail calibration. Require held-out log-loss and AUC gains across folds. This tests risk compression directly. **Gain range: −0.000107 to +0.000028** for the flip proxy.

**6. Test-like combinations deserve extra weight in training.**  
A held-out train-versus-test classifier using pooled value and pair frequencies gave AUC **0.50318732** at depth 2 and **0.49859339** at depth 6. Propensity weighting improved a shallow LightGBM by **+0.00013162** on average. Shuffling the same weights improved it by **+0.00009315**, leaving **+0.00003847** attributable to the alignment of weights in this pilot, with wins on **2/5** folds.  
Standard training weights the labeled population equally. Density-ratio weighting could emphasize combinations that matter more at test time. **25-minute test:** Preselect a few slices, verify domain discrimination on held-out rows, and compare real and shuffled weights on the same fits. Stop if the real weights fail to beat the placebo. **Gain range: −0.000183 to +0.000290** against shuffled weights on the shallow pilot. The observed domain AUCs put the expectation near zero.

**7. IDs encode generation batches or phases.**  
Raw ID AUC was **0.49941569**. Lag-one label correlation was **0.00106058**, and lag-one B0003 residual correlation was **0.00031583**. The largest absolute residual correlation among lags 1–1,024 was **−0.00418766** at lag 557. The ID spline and modulo-8 correction lost **0.00003372** pooled.  
Feature-only models omit row order, so they would miss a recurring batch effect. **10-minute test:** Within the locked folds, learn one predeclared phase correction on earlier ID blocks and score it on later blocks against permuted phases. **Gain range: −0.000084 to +0.000020.** The measurements make this the lowest-priority candidate.

### Process assumptions I would revise

- **“The generator sharpened every driver.”** Burnout and engagement coefficients grew while overtime and manager support coefficients shrank in the same fitted specification. A global scalar can still be a useful calibration, but the fitted changes are direction-specific.
- **“Zero duplicate rows closes the copying question.”** The same-grade salary control shows measurable source linkage in department and role. Duplicate counts answer the whole-row copying question. A source-block join tests a different mechanism, and its label value looks small.
- **“Shallow trees identify the interaction order of the generator.”** Tree depth measures which approximation generalizes best under that representation. Full-row residual neighbors improved the s42 probes where health-only neighbors did not, and the s7 results were mixed. That makes local residual structure worth a controlled test before drawing a conclusion about the generator. [Research log](D:/GitHub/kaggle-attrition-lab/docs/RESEARCH.md) · [Public notebook audit](D:/GitHub/kaggle-attrition-lab/docs/intel/2026-12-07-codex-T013-public-notebooks.md)
## Triage (by lead)
| # | Verdict | Reason / action |
|---|---|---|
| 1 kNN residual smoothing | **Test (one controlled run)** | Only candidate with a different inductive bias from everything in B0003; pilot −0.000058..+0.000057, permutation controls weak (34/40 on one fold). Frozen spec (distance, k=32, weight 0.25) on s7 + add-one on B0003; stop if it fails the placebo |
| 2 Source-row donors | Rejected for now | Linkage is real (department agreement 35.5% vs 28.2% control) but label value ≈0 (+0.000004) |
| 3 Domain-gated driver mix | Rejected | −0.000014; insight kept: generator changes are driver-specific (burnout ×1.64, engagement ×2.27, overtime ×0.74, manager support ×0.81) |
| 4 Boundary/clip proxies | Rejected | −0.00006 |
| 5 Joint-surprise reliability | Rejected | −0.00005 |
| 6 Test-propensity weights | Deferred | +0.00004 beyond placebo on 2/5 folds; train↔test AUC 0.503 → expectation ≈0 |
| 7 ID phases | Rejected | Confirms earlier finding (id uninformative) |
| Process: "generator sharpened every driver" | Accepted correction | RESEARCH wording updated: driver-specific |

**Lead summary:** together with the B0003 error analysis (no OOF-surviving residual structure; residual GBM −3.7e-5), this says the shared public stack is close to the attainable P(y|x) ceiling. Remaining levers are variance reduction (seed bags of the strongest member types) and robust final-pick selection; the private-LB spread among top teams will be dominated by noise (private sd ≈0.0008 absolute, paired differences far smaller).
