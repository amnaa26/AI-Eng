Same 20 sets for every system.

| System | n | Verdict acc. | 95% interval | Cause acc. | Over-warn | False alarm | Miss | Ran recon | Median s | Tokens/req |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 20 | 0.800 (16/20) | 0.58 - 0.92 | 1.000 (14/14) | 0.000 (0/6) | 0.000 (0/6) | 0.000 (0/10) | 0.000 (0/20) | 0.7 | 0 |
| rules_recon | 20 | 0.950 (19/20) | 0.76 - 0.99 | 1.000 (14/14) | 0.000 (0/6) | 0.000 (0/6) | 0.000 (0/10) | 1.000 (20/20) | 10.0 | 0 |
| agent_checks | 20 | 0.800 (16/20) | 0.58 - 0.92 | 1.000 (14/14) | 0.000 (0/6) | 0.000 (0/6) | 0.000 (0/10) | 0.000 (0/20) | 10.4 | 2330 |
| agent_recon | 20 | 0.950 (19/20) | 0.76 - 0.99 | 0.929 (13/14) | 0.000 (0/6) | 0.000 (0/6) | 0.000 (0/10) | 0.700 (14/20) | 20.5 | 3554 |

True outcomes: {'failing': 10, 'good': 6, 'borderline': 4}
Variants: {'blur': 3, 'blur_partial': 1, 'clean': 3, 'dark': 3, 'dark_partial': 4, 'duplicates': 2, 'foreign': 2, 'low_overlap': 2}
Scenes: {'church': 6, 'piazza_san_marco': 4, 'sacre_coeur': 4, 'st_peters_square': 6}

Right verdicts per scene:

| System | church | piazza_san_marco | sacre_coeur | st_peters_square |
|---|---|---|---|---|
| rules | 3/6 | 3/4 | 4/4 | 6/6 |
| rules_recon | 6/6 | 3/4 | 4/4 | 6/6 |
| agent_checks | 3/6 | 3/4 | 4/4 | 6/6 |
| agent_recon | 6/6 | 3/4 | 4/4 | 6/6 |
