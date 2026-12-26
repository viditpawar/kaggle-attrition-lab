# Handoff: 2026-12-26 overnight (Claude lead, working alongside the user-launched Codex supervisor)

**Lead:** claude. **Codex:** the overnight supervisor in `../kaggle-attrition-lab-codex/t036` (branch codex/T036-late-bank) stops
at 08:00 local. Don't touch it while it runs. The permanent Codex worktree for briefs is `../kaggle-attrition-lab-codex/wt`.

## State
- **New best: B0017** (CV 0.837968) = B0015 + 26 verified-fold super-bank members (25 amanatar base + 1 dimitrios), C=0.003.
  Vs B0015: +7.37e-5, p=7.8e-9, 5/5; no per-member selection (T040). B0015 (0.837895) = B0013's members at C=0.003.
  Submissions built and validated: B0017, B0015, B0014, B0013, B0012, B0011, B0007.
- **Morning memo for the user:** `docs/analysis/2026-12-26-final-picks.md`. Default picks: 1 = B0017, 2 = B0015 (hedges the amanatar members; alt B0003).
  The picks are the user's decision (Dec 28–30). Never submit; the user submits manually.
- **Public LB is unusable** since Dec 26: top scores ≥ 0.84 come from probing public labels. Honest files land at public ≈ OOF + 0.0011.

## Done tonight (details in RESEARCH 2026-12-26 rows)
- T037: fold-mismatch inflation measured (+0.3–1.3e-5 per s7-trained member). zebra10's StratifiedKFold(10, 42) is nested in
  skf_k5_s42, so no inflation. Lineage detector `scripts/pilots/fold_lineage.py`. New fold scheme `skf_k10_s42`.
- Clean stacks B0009 (accepted) and B0010 (inconclusive). Dec-26 sweep of 14 banks (data/external/banks/sweep1226): 19 members
  imported (`superbank1226`, `giraffe1226`), plus GPT-2 (`gpt2_vedant`, row-ordered parquet). → B0011, B0012, B0013 accepted.
- banks.py: `fold_csv`, `rows_in_order`, selection-only banks (`members: None`). scout_banks.py: `BASE=`, `SB_ONLY=`, `_suffix` output.
- Held-out selection check (Dec-26 members): +2.5e-5 / +3.5e-5 out of sample, about half of in-sample.
- Codex audit flagged 16 possibly split-mismatched members → B0014 without them: −1.9e-5 (p=0.11). Inflation is bounded at ≤ 2e-5.
- Rejected: GPT-2 per-field LLR level-2 features (−2 to −4e-5); C=0.001 (B0016). Codex supervisor: four-order transformer,
  group shrinkage and risk-dependent GPT-2 weight were all rejected. Its best contender, 0.837849, is below B0013.
- `report`: long member lists are truncated, so PROJECT_STATE stays small.
- T040: kitchen-sink probe (`scripts/pilots/kitchen_sink.py`), leakage proxy (`leak_gap.py`), bank `superbank1226x` → B0017.

## Next actions
1. Morning: give the user the memo summary and an optional B0017 sanity submit (expect public ≈ 0.8390–0.8392).
2. Dec 28: T039 re-sweep. `BASE=B0017 uv run python scripts/pilots/scout_banks.py _1228` (download new versions of the
   super-bank and other CC0/CC-BY banks first; pin sha256; exclude stacks/blends/meta). Joint-probe winners
   (`scripts/pilots/joint_probe2.py`), import, then D006 vs B0017 at C=0.003.
3. Dec 29–30: final memo update; the user picks 2 files. Freeze additions after Dec 29.

## Open issues
- The lbsim competitor model is obsolete (probing); only `lbsim.paired_draws` is used.
- Our own families add ≈ 0. Remaining upside is mainly new public banks with verified s42-aligned folds.
- Cron job 77ad98a3 (overnight check-ins) is session-only; delete it once the morning report is done.
