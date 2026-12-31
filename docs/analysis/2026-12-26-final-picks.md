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
| **B0018** | B0017 + 6 remaining amanatar base models (all non-meta_stack after dedup), C=0.003 | **0.838015** | accepted vs B0017 (+4.70e-5, p=5.3e-6, 5/5); no per-member selection |
| B0017 | B0015 + 26 super-bank members with verified fold files (25 amanatar base models + 1 dimitrios), C=0.003 | 0.837968 | accepted vs B0015 (+7.37e-5, p=7.8e-9, 5/5); no per-member selection |
| B0015 | B0013's 267 members, stronger L2 (C=0.003) | 0.837895 | accepted vs B0013 (+3.06e-5, p=0.013, 4/5); selection-aware C choice +1.6e-5 |
| B0013 | B0012 + GPT-2 fixed-order (vedant26s), C=0.01 | 0.837864 | accepted vs B0012 (+2.96e-5, p=0.013, 5/5) |
| B0014 | B0013 − 16 split-mismatched members | 0.837846 | inconclusive vs B0013 (−1.9e-5, p=0.11); clean twin |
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
- **Codex audit (overnight supervisor) flagged 44 B0013 members as having "documented" fold mismatches.** 26 are zebra/giraffe
  10-fold models: nested, as above. The other 16 (samet fo10/fieldllr, Subodh multi-split-seed / 10-fold models, giraffe
  clean_glm94) could inflate CV. All 16 show strong s42 alignment in the lineage detector (ratio 40–390, vs 190 for our own s42
  model E0008); the one weak case is Subodh d256_5f3s at 7.3. Direct test: **B0014 = B0013 without those 16 scores 0.837846**,
  and B0013 is +1.9e-5 above it (p=0.11, 4/5). So even if all of their contribution were inflation, B0013 is overstated
  by ≤ 2e-5, and B0014 still beats B0012. The ranking of candidates does not change. `submissions/B0014.csv` is built as a
  "fully clean" alternative.
- **Independent replay (Codex).** Codex recomputed B0013 at 0.8378642681. It confirmed that all 267 members match the official
  id sets and that all 261 imported members reproduce exactly from their pinned sources. Its own best contender (next2060-based
  T036 + fitted GPT-2 weight) reached 0.837849; B0013 beats it by +1.5e-5 (p=0.42, 3/5), so the two are equal within noise.
  Codex's other overnight tests were all rejected: four-order GenTransformer (−2.3e-5, 0/5), architecture-group shrinkage
  (−5.4e-6, 0/5), GPT-2 weight by risk level (−2.7e-6). Its sibling Claude worker rejected QDA (−3.5e-6, 0/5).
- **GPT-2 per-field LLRs (27 fields + end-of-row) as extra level-2 features on B0013:** −2 to −4e-5, 2/5 folds. Rejected.
- **Stacks of other people's stacks are excluded.** amanatar `meta_stack` (screen +3.4e-4, too good to be true), giraffe
  `pure_nonneg` / `pure_moe`.

## 4. Paired private resampling (400 IID draws, 80% private, same rows for all candidates)
Computed against B0013 before B0015 existed. B0015 and B0013 have test rank correlation 0.99997, so the table applies to B0015 too.

| vs B0013 | mean Δ private | sd | P(beats B0013) |
|---|---|---|---|
| B0012 | −0.000030 | 0.000020 | 0.075 |
| B0011 | −0.000071 | 0.000028 | 0.000 |
| B0007 | −0.000114 | 0.000049 | 0.015 |
| B0003 | −0.000159 | 0.000056 | 0.005 |

- Under row noise alone, the second pick adds < 1e-6. Its job is to hedge **model risk**: some public bank members' OOF may look
  better than their test predictions (unverifiable training), which would hurt the big stacks more.
- Test rank correlations are all ≥ 0.9994. The least similar to B0013 is B0003 (0.99946). B0015 vs B0003: 0.99956.

## 5. Recommendation (provisional; revisit if a Dec 28 sweep finds more)
Kaggle scores the **better of the two picks** on private. So Pick 2 should be the file most likely to win in the scenarios where
Pick 1 fails, not simply the second-best CV.
- **Pick 1: B0018**, the best honest CV (0.838015), with every step passing D006. File: `submissions/B0018.csv`. Its predecessor
  B0017 beat every other candidate in 400/400 paired row-noise draws (B0015 −7.4e-5, B0003 −2.6e-4); B0018 adds +4.7e-5 more.
- **Pick 2: B0015** (`submissions/B0015.csv`) — recommended. B0017/B0018's new gain comes from one publisher (amanatar, 31 models,
  Apache-2.0) who ships verified fold files but no training code. If those models carry hidden leakage, B0015 is the same stack
  without them. Alternative Pick 2: **B0003** (`submissions/B0003.csv`) hedges the broader risk that public banks in general
  look better on OOF than on test. It is −2.6e-4 behind under row noise, but it is the most structurally different
  (test rank corr with B0018 0.99944) and has an honest public score of 0.83888.
- Optional sanity check: submit B0018 once. An honest file should land near public ≈ 0.8391–0.8393 (OOF + 0.0011 ± 0.0002). A much
  lower score means a broken file. A higher score means nothing.
- Expected private rank: not forecastable. Competitors' honest scores are hidden behind the public-probing scores. If most
  top-public teams select probed files, honest stacks at OOF ≈ 0.8380 should rank well on private. Top 3 needs the best honest
  model in a 2931-team field, and we are at the public validated frontier, not clearly above it.

## 6. Stack L2 strength (added overnight)
- Same 267 members, varying C: 0.03 → 0.83783, 0.01 → 0.837864 (B0013), **0.003 → 0.837895 (B0015)**, 0.001 → 0.837878 (B0016).
- Selection-aware check (`scripts/pilots/nested_C.py`). For each outer fold, pick C by inner nested CV on the other 4 folds, then
  score the held-out fold. Inner CV picked 0.003 on 4/5 folds. On the fifth, 0.001 won by 1e-6 and then lost out of sample.
  Result: 0.8378804 vs fixed C=0.01 0.8378643 (+1.6e-5). The true gain is likely between +1.6e-5 and +3.1e-5.

## 7. Kitchen-sink super-bank add (T040, added overnight)
- Rule, fixed before looking: add **all** eligible Dec-17 super-bank members not already in B0015. Eligible means not excluded by the
  aggregator, folds_check exact/assumed, no stack/blend/meta words, and |r| < 0.9995 to any existing member. That leaves 141
  members (after dropping giraffe `v4_pure_nested`, a 7-family stack). Probe at C=0.003: +9.0e-5 (4/5). The subset with verified fold
  files ("exact", 26 members) gives +8.6e-5 on 5/5 alone, so the 115 "assumed" members add ~0.4e-5 and were left out.
- Leakage checks on the 26: T037 lineage ratio ≥ 50 (aligned with s42). OOF-vs-test consistency proxy (corr with the B0015 stack,
  OOF vs test; residual sd ratio) is indistinguishable from trusted members (median gap 0.0017 vs 0.0014). No training code is
  published, so their training cannot be audited further.
- Formal import `superbank1226x` (pinned; AUCs reproduce) → **B0017 0.837968, +7.37e-5 vs B0015, p=7.8e-9, 5/5.**
- Then all 6 remaining amanatar base members (direct from its bank, `amanatar1226`, folds verified): **B0018 0.838015, +4.70e-5
  vs B0017, p=5.3e-6, 5/5.**
- Extra leakage checks on the amanatar exposure (+1.2e-4 in total from one publisher):
  - Stack-delta ratio sd(Δ_oof)/sd(Δ_test) (`delta_ratio.py`): B0017−B0015 1.32, B0018−B0017 1.40, vs 1.11–1.49 for earlier honest
    additions.
  - amanatar's 40 base models stacked **alone** under our stacker reach 0.83705: normal bank strength, far below B0015. So the
    gain is diversity, not extraordinary collective power. Their own reported meta-stack, 0.83812, is not reproducible from their
    base models with our stacker, which is one more reason the meta_stack family stays excluded.

## 8. Public check of B0018 and B0015 (Dec 26 17:55 UTC; supersedes the §5 sanity-check expectation)
| File | CV | Public | Public − CV |
|---|---|---|---|
| B0003 | 0.837704 | 0.83888 | 0.00118 |
| B0015 | 0.837895 | 0.83893 | 0.00104 |
| B0018 | 0.838015 | 0.83889 | 0.00088 |

Paired row-noise sims for a random 20% public split (300 draws over OOF rows): B0018−B0015 expected +1.20e-4 ± 5.6e-5, observed −4e-5
(P=0.007); B0018−B0003 expected +3.20e-4 ± 1.13e-4, observed +1e-5 (0/300); B0015−B0003 expected +2.01e-4 ± 1.06e-4, observed +5e-5 (P=0.063).
Read: B0018 landed below its expected 0.8391–0.8393. Most of the bank-stack CV gain since B0003 is not showing on test,
and the amanatar step (B0015→B0018) least of all. This is beyond row noise, so it is evidence of CV inflation, not a
public-LB selection within noise. Caveat: the sims assume public is a random 20% and test rows behave like OOF rows.
**Pick 1 = B0018 is on hold** pending T041 (find which members inflate CV; candidates: amanatar, then the super-bank members).

## 9. FINAL recommendation (Dec 31, T041) - supersedes sections 5 and 8
**Pick 1: B0023** = logit mean of B0019 (no amanatar, + #383 nets, C=0.003) and B0020 (also without the 46 fold-mixed members, C=0.002).
**Pick 2: B0024** = the same without the #383 nets (logit mean of B0021 and B0022).
- amanatar (31 members in B0017/B0018) is out: outlier in our leave-one-publisher-out test, fails the copy test, reported by three other teams, and its
  removal raised another team's public score. B0018's higher CV is therefore not evidence of a better model.
- Fold-mixed members (10-fold / multi-split) enter at half weight: their CV gain only partly transfers.
- #383 is the one ambiguous new source, so it sits in Pick 1 only.
- Simulated best-of-two private gain over the clean stack: B0023|B0024 +43e-6; B0023|B0018 is better only if P(amanatar real) > ~40% (Codex: 25-56%
  depending on the scenario). Codex review (artifacts/logs/codex_final_out.md) independently endorses the same pair.
- The candidates differ by a few 1e-5, i.e. within private sampling noise. The point of the change is to avoid a known trap, not a guaranteed gain.

## 10. Update 23:35 UTC
Picks changed to **B0025 + B0023**: B0025 adds the CC0 361v3 stacks at a fixed 50% weight (CV +8.7e-5, 5/5 folds; public 0.83915). B0023 stays as the hedge without them. Evidence and caveats: RESEARCH 2026-12-31.
