# Roadmap

Owner: `claude` (lead), `codex`, `user`. **Files** = what the task claims while active; no two active tasks claim the same file.

## Phases (targets)
| Phase | Dates | Exit criterion |
|---|---|---|
| 0 Setup (MVP workspace) | Dec 7–8 | tests green, data + manifest, folds locked, pushed |
| 1 EDA + shift/dup/ID checks + original-data probe | Dec 8 | findings in RESEARCH; Codex challenge #1 triaged |
| 2 Baselines + noise floor + HW benchmark | Dec 8–9 | σ_seed known; device choices recorded |
| 3 Feature engineering & external data | Dec 9–14 | each idea accepted/rejected with run ids |
| 4 Diverse models (CatBoost-cat, XGB, RealMLP/TabM, LR crosses) | Dec 13–19 | low-correlation OOFs |
| 5 HPO (subsample search → full-CV confirm) | Dec 15–21 | tuned configs |
| 6 Ensembling (rank-avg, CV'd hill-climb, stacking, seed bags) | Dec 20–27 | best ensemble CV; Codex challenge #2 |
| 7 Error analysis | ongoing | feeds phase 3 |
| 8 Final selection (freeze Dec 30; A = best CV, B = robust hedge) | Dec 28–31 | 2 picks selected (user approves submits) |

## Active
| ID | Task | Owner | Files |
|---|---|---|---|
| T012 | Experiments E0002–E0004 (depth, additivity, GLM init) | claude | configs/experiments |


## Next
| ID | Task | Owner |
|---|---|---|
| T007 | Hardware benchmark: LGBM-CPU vs XGB/CatBoost CPU/GPU | claude |
| T009 | Codex challenge #1: CV/leakage design review (read-only) | codex |

## Done
| T008 | Original label probe (H01) | RESEARCH outcomes |
| T010 | External research sweep (first pass) | RESEARCH external sources |
| ID | Task | Evidence |
|---|---|---|
| T001 | MVP workspace | commits 9ba4de1, 3539a9b |
| T003–T005 | Data download, manifest, validation, folds locked | 72e5ac7; RESEARCH T004 row |
| T006 | E0001 baseline + σ_seed | results.csv; D006 |
| T011 | RealMLP + TabM wrappers (Codex, reviewed) | 7ff730f; tests 20/20 |
