# Handoff — 2026-12-14 (stopped by user to save tokens)

**Lead:** claude · **Codex worktrees:** none. Leftover sandbox-owned `.pytest_cache` folders in
`../kaggle-attrition-lab-{codex,gentf,nested,t021,t026,t027}` need an elevated takeown (user has the command).

## State (numbers: PROJECT_STATE results block + key numbers)
- **Benchmark = B0003** (ordinary OOF logit stack, 71 members: ours + 4 pinned CC0 banks). Public 0.83888. Candidates for the picks:
  B0003, B0005 (+3 dimitrios v2 members, inconclusive), B0004 (no 10-fold bank), B0006 (nnlogit).
- Review #8 executed: lbsim (T028) + Codex audit (T029, fixes applied), Codex method review (T031, null + pilot rejected), TabPFN
  feasibility (T030, blocked on user licence acceptance, D008). Every differentiation candidate so far adds ≈0 to B0003.

## Done this session (late)
- `attrition.lbsim` audit fixes: iid sampling default (finite = sensitivity), midrank `fast_auc`, exact own-row match (`rtol=0`),
  explicit `--cluster-score`, input validation, 1000 draws, paired MC SE, "tie" unless best pair leads by > 2 SE. Tests: 7 in test_lbsim.
- lbsim results (artifacts/lbsim/2026-12-08-{iid,finite}.json; board snapshot 2026-12-08 21:35 UTC): B0004/B0006 dominated
  (paired private −1.4e-4 / −1.2e-4); B0005 +1.0e-5 (P>0 0.72). P(top-3) ≈ 0 except when competitors share a large private shock.
- T031 pilot `scripts/pilots/auc_contrast.py`: fold 0 +5.3e-5, folds 1–4 ≤ 0 → rejected. Lesson in RESEARCH: fold-0-only probes swing ±5e-5.
- codex-delegate skill: always `< /dev/null` (a background `codex exec` hung 3 h on stdin).
- `tabpfn` added to the optional `tfm` extra (pyproject/uv.lock).

## In flight (all STOPPED 2026-12-14 ~12:45 by the user; restart when resuming)
- T032 bank sweep: 9 eligible banks downloaded to data/external/banks/sweep1214/ (dariushafshar super-bank: 339 members, folds identical
  to ours, per-member licences in members.csv). Screen not finished; restart with `$(cat artifacts/logs/scout1214.cmd)` (~25–40 min).
- T034 lbsim v2 (Codex): stopped mid-run; worktree ../kaggle-attrition-lab-codex/wt (branch codex/T034-lbsim-v2) holds partial,
  unvalidated edits. Rerun the brief artifacts/logs/brief-T034.txt (< /dev/null) or finish by hand.
- TabPFN: dropped by the user (D008 update). Review #9 saved + triaged.

## Next actions
1. ≈ Dec 11, T032 bank sweep: `kaggle datasets list` for new/updated S6E12 OOF banks (dimitrios first) → pin in configs/bank_pins.json →
   `uv run python scripts/pilots/scout_banks.py` → add-one > +2e-5 → full `evaluate compare` + all-fold check.
2. Monitor public LB every ~3 days (snapshot CSV, never committed).
3. Dec 28–30, T033: address lbsim audit #2/#3 (selection-aware competitor model, joint public/private errors), re-run lbsim on the
   then-current board: `uv run python -m attrition.lbsim --runs B0003 B0004 B0005 B0006 --anchor B0003 --anchor-public 0.83888 --lb <csv>`.
   Then recommend 2 picks to the user (user submits/selects manually).
4. T030 only if the user accepts the Prior Labs licence: `uv run python scripts/pilots/tabpfn_pilot.py 10000 20000 4`, then all-fold check.

## Open issues
- lbsim competitor model is scenario-only (EB prior on a truncated board; no LB-tuning model) — see audit triage.
- Stacks with bank members are ordinary OOF stacking (not nested); outer-contained confirmation impossible for frozen banks.
