Split: held_out  (60 rows)

| System | n | Verdict acc. | Cause acc. | False alarms | Over-warn | Misses | Errors | Valid 1st try | Grounded | Ran recon | Median s | Tokens/req | LLM calls | Recovered |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 30 | 0.733 | 0.87 | 0.0 | 0.0 | 0.071 | 0.0 | - | - | 0.0 | 0.69 | 0 | 0 | 0 |
| rules_recon | 30 | 0.9 | 0.87 | 0.0 | 0.0 | 0.0 | 0.0 | - | - | 1.0 | 10.29 | 0 | 0 | 0 |

Verdict accuracy by variant:

| System | blur | blur_partial | clean | dark | dark_partial | duplicates | foreign | low_overlap |
|---|---|---|---|---|---|---|---|---|
| rules | 1.0 | 0.75 | 1.0 | 1.0 | 0.5 | 0.667 | 0.333 | 0.5 |
| rules_recon | 1.0 | 1.0 | 1.0 | 1.0 | 0.75 | 0.667 | 1.0 | 0.75 |

Confusion (true outcome -> predicted verdict):

- **rules**: borderline->borderline: 7, borderline->good: 2, failing->borderline: 5, failing->failing: 8, failing->good: 1, good->good: 7
- **rules_recon**: borderline->borderline: 8, borderline->good: 1, failing->borderline: 2, failing->failing: 12, good->good: 7
