# Handoff: 2027-01-01 competition finished

**Competition over: 55th of 3,524, private 0.83903 (B0025).** Details and lessons: docs/analysis/2027-01-01-final-results.md. No open tasks.

# Previous handoff (2026-12-31 final day) (Claude lead)

**Final picks: B0025 and B0023** (RESEARCH 2026-12-31, last-check row; supersedes B0023 + B0024). B0025 submitted 23:34 UTC with the user's approval, public 0.83915.
Submitted 2026-12-31 23:25 UTC with the user's approval: public B0023 0.83899, B0024 0.83894. The user ticks both as final on Kaggle (not confirmed here).
- B0017/B0018 are no longer trusted: amanatar's OOF files carry label information (T041, RESEARCH 2026-12-31).
- New: `--method logitnc` (exact solver), bank `anshu383`, runs B0019-B0024. Pilots: scripts/pilots/{lopo,celltest,funcmatch,audit383,pairs1231}.py.
- After the deadline: record private scores for B0003, B0015, B0018, B0023, B0024, B0025 to check the amanatar conclusion.

# Previous handoff (2026-12-26)
## State
- **New best: B0018** (CV 0.838015) = B0017 + 6 remaining amanatar base models (+4.70e-5, p=5.3e-6, 5/5). B0017 (0.837968) =
  B0015 + 26 verified-fold super-bank members (25 amanatar + 1 dimitrios; +7.37e-5, p=7.8e-9, 5/5). No per-member selection (T040).
  B0015 (0.837895) = B0013's members at C=0.003. Submissions built: B0018, B0017, B0015, B0014, B0013, B0012, B0011, B0007.
- **Morning memo for the user:** `docs/analysis/2026-12-26-final-picks.md`. Default picks: 1 = B0018, 2 = B0015 (hedges the amanatar members; alt B0003).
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
