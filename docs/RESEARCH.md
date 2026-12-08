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

## Outcomes (append one line per tested idea)
| Date | Run(s) | Idea | Result | Verdict |
|---|---|---|---|---|

## External sources
| Source | License | Provenance | Relevance | Measured ΔCV | Status |
|---|---|---|---|---|---|
| kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026 | CC0-1.0 | NumPy-synthetic; generator of the competition data's distribution | direct (same schema) | — | downloaded, untested |

## Lessons
- (none yet)
