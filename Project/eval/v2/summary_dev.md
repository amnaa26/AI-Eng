Split: dev  (16 rows)

| System | n | Verdict acc. | Cause acc. | False alarms | Over-warn | Misses | Errors | Valid 1st try | Grounded | Ran recon | Median s | Tokens/req | LLM calls | Recovered |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| agent_checks [openai/gpt-oss-120b] | 8 | 0.875 | 0.8 | 0.0 | 0.0 | 0.5 | 0.0 | 1.0 | 1.0 | 0.0 | 9.54 | 2070 | 2 | 1 |
| agent_recon [openai/gpt-oss-120b] | 8 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.875 | 1.0 | 0.875 | 30.27 | 3582 | 3 | 2 |

Verdict accuracy by variant:

| System | blur | clean | dark_partial | foreign | low_overlap |
|---|---|---|---|---|---|
| agent_checks [openai/gpt-oss-120b] | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |
| agent_recon [openai/gpt-oss-120b] | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Confusion (true outcome -> predicted verdict):

- **agent_checks [openai/gpt-oss-120b]**: borderline->borderline: 3, failing->failing: 1, failing->good: 1, good->good: 3
- **agent_recon [openai/gpt-oss-120b]**: borderline->borderline: 3, failing->failing: 2, good->good: 3
