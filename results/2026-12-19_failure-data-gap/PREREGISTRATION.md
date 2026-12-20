> **English translation.** The original was written in Chinese on 2026-12-19, before any evaluation result was read (sha256 `0756ca1b5ba2dfb836fab5cdc4902f6eae2ef2350455f082e8d36d1db1b844d3`). It was never uploaded to HF; the author keeps the original. These rules were not uploaded in advance, so there is no independent proof of when they were written. Rules, thresholds and numbers are unchanged; only the language differs.

# Interpretation rules written in advance (2026-12-19, written before reading any evaluation result)

Measure: for each evaluation start, the distance d (mm) from the green bridge (x, y) to the nearest demo in the training data (start positions of merged-62 + lighting-supplement-24).
The three R40 correction segments have no start position and are not included in the distance calculation.

Test: d of failed starts vs successful starts, Mann-Whitney U, one-sided (alternative hypothesis: failures have larger d), alpha = 0.05.
The two R42 runs and R53 are tested separately, plus a combined test (a version where a start shared by the two R42 runs counts only once is reported separately). The primary interpretation uses the combined test.

Rules:
- A (the gap is in "behaviour after a missed grasp"; supports recovery demos): the failures' median d is not larger than the successes' median d, or one-sided p >= 0.05.
- B (the gap is in position coverage; those positions need more demos): the failures' median d is larger than the successes', and one-sided p < 0.05.
- If A holds but there are < 10 failures or the test clearly lacks power, the conclusion is written as "a position gap is not supported, but cannot be ruled out", not as "proven not to be position".
- Whether A or B, also check whether the state gap (item 4) exists; the A conclusion may say "supports recovery demos" only if, in addition, "the training data has no post-miss retry segments".
