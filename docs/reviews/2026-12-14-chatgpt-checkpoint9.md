# Review: checkpoint #9 (commit 5f51246) — chatgpt — 2026-12-14

Relayed by the user. Approves lbsim, the T029 audit fixes, the T031 review and the rejection of the direct-AUC contrast. B0003 stays the benchmark.
1. Guide the user through the official TabPFN authentication + licence acceptance; the user reviews/accepts personally; no acceptance on
   their behalf, no bypass.
2. Once authorized, run the prepared controlled TabPFN pilot with the existing acceptance/stop criteria; expand to more folds or Kaggle GPU only if justified.
3. Keep B0003, B0004, B0005, B0006 as provisional candidates; do not finalize.
4. Before final selection, strengthen lbsim: selection-aware competitor model; joint public/private relative errors; public-LB tuning with
   correlated submission trials; candidate-specific OOF→test transfer uncertainty; shared model-family dependence; competitor-window
   sensitivity; late entrants and improvements; actual tiebreak rules; uncertainty about the public/private split.
5. Zero top-3 hits in finite Monte Carlo ≠ probability zero.
6. Scenario-dependent top-3 probabilities are not calibrated forecasts.
7. B0003/B0005 test rank corr 0.99996 → no meaningful hedge diversity; keep looking for genuinely complementary candidates.
8. Next public notebook + bank sweep ≈ Dec 11; prioritize genuinely novel, eligible predictions.
9. New hypotheses only with credible evidence; don't repeat rejected experiments or waste resources.
10. Save + triage this review, update memory docs, commit and push.
Conclude the session after the TabPFN pilot and justified follow-ups if no credible leads remain. Final selection stays Dec 28–30.

## Triage (by lead)
| # | Verdict | Action / evidence |
|---|---|---|
| 1 | Adopted | User-facing steps from tabpfn 10.3.0's own auth code (`ensure_license_accepted`): log in at ux.priorlabs.ai, accept the licence there, set the API key in the user's own terminal once; the lead never sees or reads the key/cache. The browser-callback path crashes on Windows (`select` on stdin, WinError 10038), so the library's documented API-key route is used |
| 2 | Not done — user declined the licence registration (D008 update) | `scripts/pilots/tabpfn_pilot.py` fold 0 → `fold0_addone` probe, +2e-5 screen; positive ⇒ all-5-fold replication (RESEARCH lesson) before anything larger |
| 3 | Adopted | No change to candidates |
| 4 | Adopted (T034) | lbsim v2 before Dec 28 |
| 5–6 | Accepted | Wording: "no top-3 hits in N draws (95% upper bound 3/N)"; probabilities always labelled scenario-conditional |
| 7 | Accepted | Hedge diversity reported as test rank correlation next to each pair; B0005 is not counted as a hedge |
| 8 | Adopted (T032) | Sweep run 2026-12-14 (Dec 11 slot missed: no session) |
| 9 | Adopted | |
| 10 | Adopted | |
