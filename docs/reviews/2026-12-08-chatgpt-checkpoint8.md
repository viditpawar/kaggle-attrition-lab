# Review: checkpoint #8 (commit 26ae496) — chatgpt — 2026-12-08

Relayed by the user. Summary of the 14 sections:
1. Approves all three directions (bank monitoring, private-LB simulation + final-pick framework, free Kaggle GPU). **User explicitly
   authorizes the free Kaggle GPU quota**; no financial costs, no platform-restriction bypass.
2. Audit through 26ae496: reported outcomes consistent with the repo; E0031/E0032 rejection approved; B0003 stays the benchmark.
3. Diminishing returns ≠ proven ceiling; better estimation/regularization/representations/variance reduction/ensembling may still help.
4. Monitor public intel ~every 3 days; prioritize authors that already added value (dimitrios); full eligibility/pinning/dedup pipeline.
5. Private-LB simulation: paired resampling on identical rows, documented split, absolute vs paired uncertainty, OOF-stacking limits,
   B0003 CV not assumed unbiased, competitors not independent, scenario-based ranges only (top-3 probability not identifiable);
   Codex audits methodology; verify how Kaggle scores two final picks.
6. Candidates: B0003, B0004, B0005, robust non-negative/regularized variants; quantify diversity; finalize Dec 28–30.
7. Kaggle GPU: determine types/quota/limits; only evidence-backed pilots; don't scale rejected architectures.
8. TabPFN untested: check versions, weight licensing, access, memory; one controlled pilot if eligible and executable; no gate bypass.
9. One targeted Codex literature/method review with falsifiable, stop-conditioned proposals; accept a null result.
10. Standards: +2e-5 add-one is a screen, not significance; don't reject a different model on standalone score alone.
11. Fix stale ROADMAP (T015/T016 active), RESEARCH meta-leak-bound line, outdated hypothesis/external-data statuses, HANDOFF.
12. No compute/tokens just to stay active; end the session with an accurate handoff when justified work is done.
13–14. Autonomy unchanged (approval still for submissions, costs, destructive ops, force push, security, visibility); execution order.

## Triage (by lead)
| # | Verdict | Action / evidence |
|---|---|---|
| 1, 7 | Adopted | Kaggle GPU used only for pilots that pass a local feasibility check first |
| 3 | Accepted correction | PROJECT_STATE wording changed from "needs a new information source" to "no surviving lead; open to fundamentally different estimators" |
| 4 | Adopted | `scripts/pilots/scout_banks.py` is the screen; next sweep ≈ Dec 11 |
| 5 | Adopted (T028) | `attrition.lbsim` + Codex read-only audit (T029). Kaggle scoring of two picks: rules text only says "select up to two Final Submissions"; the Kaggle docs page is JS-rendered (not quotable). Platform convention = the better private score of the selected submissions counts — modeled as an assumption and the simulation also reports the single-pick case. Public share not stated on fetchable pages: scenarios 20% (Playground convention, D006) and 30% |
| 6 | Adopted | B0003, B0004, B0005 + nnlogit variant of B0003 enter the simulation; picks not before Dec 28 |
| 8 | Adopted (T030) | License + gating check via public HF metadata; local pilot at the TabICL-comparable context; Kaggle GPU only if it beats TabICL's curve |
| 9 | Adopted (T031) | One read-only Codex method review, run separately after the T029 audit; output under docs/reviews/ |
| 10 | Adopted | +2e-5 add-one is described as a screen (not significance) in RESEARCH; different families are judged by add-one, never standalone CV alone |
| 11 | Done in this commit | ROADMAP, RESEARCH (leak line, hypothesis status table), HANDOFF |
| 12 | Adopted | Session concluded with handoff once justified work was done |
