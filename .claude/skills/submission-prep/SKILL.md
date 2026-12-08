---
name: submission-prep
description: Prepare a Kaggle submission file and ask the user for approval before submitting. Use when a candidate is worth an LB check or a final pick.
---

1. Candidate = a recorded run or blend id with OOF CV in results.csv. State why it is worth one of the 5 daily submissions.
2. `uv run python -m attrition.submission build <RUN>`, which writes and validates `submissions/<RUN>.csv`.
3. **STOP and ask the user**, showing: run id, CV AUC, fold sd, what it adds over the last submission, remaining daily subs
   (`kaggle competitions submission-limits playground-series-s6e12`). Submitting without an explicit "yes" in this conversation is forbidden.
4. The USER submits manually on the website (Submit Prediction). Give them the full file path, a description `<RUN> cv=<auc>`, and an estimated public score/rank with uncertainty. Never run `kaggle competitions submit`.
5. Poll `kaggle competitions submissions playground-series-s6e12 | head -5`, then
   `uv run python -m attrition.report --set <RUN> public_lb=<score>`. Note the CV↔LB pair in PROJECT_STATE key numbers. Commit.
Final picks (Dec 30–31): A = best CV ensemble, B = robust hedge. Never choose by public LB inside noise.
