Split: held_out  (40 rows)

| System | n | Verdict acc. | Cause acc. | False alarms | Over-warn | Misses | Errors | Valid 1st try | Grounded | Ran recon | Median s | Tokens/req | LLM calls | Recovered |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent_checks [openai/gpt-oss-120b] | 20 | 0.8 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.95 | 1.0 | 0.0 | 10.41 | 2330 | 2.05 | 1 |
| agent_recon [openai/gpt-oss-120b] | 20 | 0.95 | 0.929 | 0.0 | 0.0 | 0.0 | 0.0 | 0.95 | 1.0 | 0.7 | 20.48 | 3554 | 2.75 | 2 |

Verdict accuracy by variant:

| System | blur | blur_partial | clean | dark | dark_partial | duplicates | foreign | low_overlap |
|---|---|---|---|---|---|---|---|---|
| agent_checks [openai/gpt-oss-120b] | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 | 0.5 | 0.5 |
| agent_recon [openai/gpt-oss-120b] | 1.0 | 1.0 | 1.0 | 1.0 | 0.75 | 1.0 | 1.0 | 1.0 |

Confusion (true outcome -> predicted verdict):

- **agent_checks [openai/gpt-oss-120b]**: borderline->borderline: 4, failing->borderline: 4, failing->failing: 6, good->good: 6
- **agent_recon [openai/gpt-oss-120b]**: borderline->borderline: 4, failing->borderline: 1, failing->failing: 9, good->good: 6
