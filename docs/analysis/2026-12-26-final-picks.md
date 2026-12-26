# Final-pick memo — 2026-12-26 (overnight, Claude lead)

Final selection is the user's, on Kaggle, Dec 28–30. Every number below comes from `experiments/results.csv`, `registry.jsonl`,
or command output from this session (logs in `artifacts/logs/`).

## 1. The public leaderboard can no longer guide selection
- Board 2026-12-26 07:36 UTC: #1 0.84711, #3 0.84573, #20 0.84534, 2931 teams. Our B0003 0.83888 ≈ #608.
- The ≥ 0.84 public scores come from inferring public labels via hundreds of public-score submissions and re-sorting files
  (forum threads 769820, 769787). That only lifts the public 20%. **The private 80% is decided by honest model quality.**
- Honest files sit at public ≈ OOF + 0.0011 ± 0.0002, ours included (B0003 0.837704 → 0.83888). The best honest validated public
  stacks are at OOF 0.8377–0.8379.
- Consequence: pick by CV evidence only. lbsim's public-board competitor model is invalid for this board. Only its paired
  candidate-vs-candidate resampling is used below.

## 2. Candidates (nested CV AUC, skf_k5_s42)
| Run | What | CV | Status |
|---|---|---|---|
| **B0013** | B0012 + GPT-2 fixed-order (vedant26s) | **0.837864** | accepted vs B0012 (+2.96e-5, p=0.013, 5/5) |
| B0012 | B0008 + 19 Dec-26 sweep members | 0.837835 | accepted vs B0008 (+6.0e-5, p=2.6e-4, 5/5) |
| B0011 | clean (no zebra10) + 19 | 0.837793 | accepted vs B0010 (+1.33e-4, p=2.6e-9, 5/5) |
| B0008 | B0003 + 182 super-bank, C=0.01 | 0.837774 | inconclusive vs B0007 |
| B0007 | B0003 + 21 super-bank | 0.837751 | accepted; public 0.83884 |
| B0003 | 71-member bank stack | 0.837704 | public 0.83888 |

Selection-optimism checks (members selected on folds A, gain measured on unseen folds B):
- Dec-14 sweep: +5.3e-5 / +4.3e-5. Survives fully.
- Dec-26 sweep: +2.5e-5 / +3.5e-5. About half of the in-sample +6e-5 survives.

## 3. Risks checked tonight
- **Fold-mismatch inflation (T037).** A member trained on a different 5-fold split inflates stack CV by +0.3–1.3e-5 for nothing.
- **zebra10 is not mismatched.** StratifiedKFold(10, shuffle, 42) is nested in our 5-fold split. Our own E0014 swapped for its
  nested 10-fold twin: −0.4e-5, i.e. no inflation. All imported members pass a fold-lineage detector, or ship fold files that we
  verified bijectively.
- **Stacks of other people's stacks are excluded.** amanatar `meta_stack` (screen +3.4e-4, too good to be true), giraffe
  `pure_nonneg` / `pure_moe`.

## 4. Paired private resampling (400 IID draws, 80% private, same rows for all candidates)
| vs B0013 | mean Δ private | sd | P(beats B0013) |
|---|---|---|---|
| B0012 | −0.000030 | 0.000020 | 0.075 |
| B0011 | −0.000071 | 0.000028 | 0.000 |
| B0007 | −0.000114 | 0.000049 | 0.015 |
| B0003 | −0.000159 | 0.000056 | 0.005 |

- Under row noise alone, the second pick adds < 1e-6. Its job is to hedge **model risk**: some public bank members' OOF may look
  better than their test predictions (unverifiable training), which would hurt the big stacks more.
- Test rank correlations are all ≥ 0.9994. The least similar to B0013 is B0003 (0.99946).

## 5. Recommendation (provisional; revisit if a Dec 28 sweep finds more)
- **Pick 1: B0013**, the best honest CV, with all gains passing D006. File: `submissions/B0013.csv`.
- **Pick 2: B0003**, the most structurally different, with the fewest external members, and an honest public score (0.83888) on the OOF+0.0011 line.
  Alternative: B0007, if you prefer a hedge closer to B0013.
- Optional sanity check: submit B0013 once. An honest file should land near public ≈ 0.8389–0.8391. A much lower score means a
  broken file. A higher score means nothing.
- Expected private rank: not forecastable. Competitors' honest scores are hidden behind the public-probing scores. If most
  top-public teams select probed files, honest stacks at OOF ≈ 0.8379 should rank well on private. Top 3 needs the best honest
  model in a 2931-team field, and we are at the public validated frontier, not clearly above it.
