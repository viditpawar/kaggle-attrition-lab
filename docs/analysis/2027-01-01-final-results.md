# Final results: 55th of 3,524 (private 0.83903)

Source: `kaggle competitions submissions` and the private leaderboard (`leaderboard -s`, top 800), read 2027-01-01 00:10 UTC.
Rank = teams strictly above + 1 (ties ignored) on the final private board; for B0025 the official rank is given.

| File | CV | Public | Private | Rank | Role |
|---|---|---|---|---|---|
| **B0025** | 0.838017 | 0.83915 | **0.83903** | **55** (official) | Pick 1 |
| B0023 | 0.837930 | 0.83899 | 0.83892 | 144 | Pick 2 |
| B0024 | 0.837867 | 0.83894 | 0.83887 | 253 | replaced by B0025 |
| B0015 | 0.837895 | 0.83893 | 0.83886 | 278 | Dec 26 pick 2 |
| B0018 | 0.838015 | 0.83889 | 0.83883 | 380 | Dec 26 pick 1 (amanatar members) |
| B0003 | 0.837704 | 0.83888 | 0.83875 | 717 | |

Top of the private board: #1 0.83952, #2 0.83934, #3 0.83926, #10 0.83913, #100 0.83895. We were 454th on public.

## What the private scores say
- **Removing amanatar was right.** B0018 had +12e-5 CV over B0015 but scored 3e-5 lower on private (and 4e-5 lower on public).
- **The 361v3 stacks were a real gain.** B0025 over B0023: CV +8.7e-5, private +11e-5.
- **Public order matched private order** for all six files, so honest public scores carried signal.
- **Probing gave no private advantage by itself.** The private top 4 had public scores of 0.8393-0.8397. Of the 335 teams at public >= 0.84, 33 are in the
  private top 100; some combined probing with strong models (public #1 finished 5th).

## Lessons
1. Audit every external OOF bank for label information (copy test, leave-one-publisher-out) at import time, not in the last week.
2. Fold-nested stacks by others can be worth a fixed-weight average; the blanket exclusion cost us time.
3. Final-day public releases mattered: the best file came from data published on Dec 30. Keep a submission slot and a tested blend script ready.
4. Our own models added almost nothing over public banks; the gap to the top three (0.00023) needed something original.
