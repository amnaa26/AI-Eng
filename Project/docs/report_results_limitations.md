# Results

## What was compared

Four systems looked at the same photo sets and each gave one verdict: **good** (the 3D model will work), **borderline** (it might work) or **failing** (it will not work).

| System | What it does |
|---|---|
| rules | Fixed cut-offs on quick photo checks (blur, darkness, overlap). No AI. |
| rules_recon | The same rules, but it always runs the real 3D reconstruction too. |
| agent_checks | The LLM agent. It can only use the quick photo checks. |
| agent_recon | The LLM agent. It can also choose to run the reconstruction. |

The "true" answer for each set is what the real reconstruction achieved, compared with the known camera positions. The LLM is `openai/gpt-oss-120b` on the Groq free tier.

All thresholds were tuned on the development (dev) scenes only. They were frozen before the held-out runs below.

## 1. The rules looked perfect on a small sample, but not on the full test split

In the first held-out run (v1, 20 sets chosen at random), both rule systems got every verdict right (20/20). That sample had no "too little overlap" sets, so it was an easy sample.

We then ran the rules on **all 30 held-out sets**:

| System | Right verdicts | Verdict accuracy | 95% range |
|---|---|---|---|
| rules | 22 / 30 | 0.733 | 0.56 – 0.86 |
| rules_recon | 27 / 30 | 0.900 | 0.74 – 0.97 |

The "95% range" shows how much the score could move by chance with this few sets (the Wilson interval).

Most rule mistakes came from one scene: 5 of the 8 mistakes are in the `church` scene. There, the quick checks said "borderline" when the reconstruction really failed. Running the real reconstruction fixed 4 of those 5. Also, the rules never called a good set "failing" (0 false alarms).

**Lesson:** a perfect score on 20 easy sets told us little. The larger set showed the real weak spot.

## 2. Agent v1 warned far too often

In v1, the agent warned about sets that were actually fine:

| System (v1, 20 sets) | Verdict accuracy | Over-warn | False alarm |
|---|---|---|---|
| agent_checks | 0.60 | 0.83 | 0.33 |
| agent_recon | 0.45 | 0.83 | 0.67 |

"Over-warn" is the share of good sets that the system did **not** call good. "False alarm" is the share of good sets it called "failing".

**Why it happened:** the v1 instructions told the agent which numbers it would get, but not what they mean. For example, it saw "5 near-duplicate pairs" and treated that as a danger sign. In fact, duplicates alone do not break a reconstruction.

There was a second problem. agent_recon never ran the reconstruction (ran recon = 0 of 20). Its instructions allowed this only when the quick checks were "not conclusive", and the model always decided they were conclusive. So agent_recon was really just agent_checks.

## 3. Agent v2 fixed the over-warning

We changed the instructions (v2) in two ways:
- **Calibration:** for each check, the agent is now told what is normal, risky or serious, using the same cut-offs as the rules. It is also told that duplicates alone are not a problem.
- **Reconstruction rule:** agent_recon must now run the reconstruction unless the quick checks show an obvious failure.

On 8 dev sets, agent_checks scored 0.875 and agent_recon 1.0. We then ran the held-out test again.

**Fair comparison.** The table below uses the 20 held-out sets of the v2 run. All four systems were scored on exactly these 20 sets, so the rows can be compared side by side.

| System | Verdict acc. | 95% range | Cause acc. | Over-warn | False alarm | Failing called good | Ran recon | Median time | Tokens per set |
|---|---|---|---|---|---|---|---|---|---|
| rules | 0.80 (16/20) | 0.58 – 0.92 | 14/14 | 0/6 | 0/6 | 0/10 | 0/20 | 0.7 s | 0 |
| rules_recon | 0.95 (19/20) | 0.76 – 0.99 | 14/14 | 0/6 | 0/6 | 0/10 | 20/20 | 10.0 s | 0 |
| agent_checks | 0.80 (16/20) | 0.58 – 0.92 | 14/14 | 0/6 | 0/6 | 0/10 | 0/20 | 10.4 s | 2,330 |
| agent_recon | 0.95 (19/20) | 0.76 – 0.99 | 13/14 | 0/6 | 0/6 | 0/10 | 14/20 | 20.5 s | 3,554 |

Failing sets called only "borderline": 4 for rules and agent_checks, 1 for the two recon systems.

Cause accuracy only counts sets where something really went wrong (14 of the 20).

What this shows:
- **Over-warning is gone.** The agent called all 6 good sets "good" (v1: 5 out of every 6 good sets got a warning).
- **The agent now uses the reconstruction.** agent_recon ran it on 14 of 20 sets. It skipped only the 6 sets that were obviously blurry or dark, and it called all 6 correctly "failing".
- **The agent now gives the same verdicts as the rules.** agent_checks gave the same verdict as rules on all 20 sets. agent_recon gave the same verdict as rules_recon on all 20. That includes the same mistakes: 3 in the `church` scene for agent_checks, and 1 in `piazza_san_marco` for both. Because v2 uses the rules' cut-offs, this is what we would expect. **So in v2 the agent adds no verdict accuracy over the rules.** The only difference is the cause: agent_recon named one partly dark set "low_overlap" instead of "dark".
- **Output quality:** every agent answer was well-formed. 19 of 20 answers (for each agent) were valid on the first try. 100% were "grounded": every number the agent quoted appears in a tool's output, and every photo it asked to retake really exists. Three replies were rebuilt from a provider error message rather than read normally; these are counted.
- **Cost:** agent_recon is about twice as slow as agent_checks (20.5 s against 10.4 s, middle value) and uses about 50% more tokens (3,554 against 2,330 per set). The rules take under 1 second and use no tokens.

**What the agent adds:** after v2, the agent matches the rules on the verdict, but it explains the problem in plain words. It also says which photos to retake, and every fact it quotes can be checked against the tools. We did not measure how useful that advice is (see Limitations).

# Limitations

1. **v2 is not a fresh test.** We first saw the over-warning problem in the held-out v1 results. The v2 instructions were then written to fix it, using the rules' cut-offs, which were tuned on dev. We only checked v2 on 8 dev sets before running it on held-out. So the held-out data shaped v2 indirectly, and v2's held-out scores may look better than they would on new scenes.
   We had also seen the untuned rule results on held-out once before tuning. The rules were then tuned on dev only.

2. **v1 and v2 used different photo sets.** v1 used 20 random sets that included the `british_museum` and `wall` scenes. v2 used sets from the `sacre_coeur`, `church`, `st_peters_square` and `piazza_san_marco` scenes. So v1 and v2 numbers cannot be compared set by set. The change from 0.60 to 0.80 (agent_checks) is partly a change of test sets, not only a better prompt. Only the 20-set table above compares systems fairly.

3. **Few sets, so wide ranges.** With 20 sets, a measured 0.80 could really be anywhere from about 0.58 to 0.92. Also, rules and agent_checks have exactly the same score. The 0 out of 6 over-warnings comes from only 6 good sets: with so few, the real rate could still be up to about 4 in 10. These numbers show a direction, not a proven difference.

4. **The v2 run needed two sittings.** Groq's free tier allows 200,000 tokens per day, and the run hit that limit at set 18 of 20. We finished it later with the same command, prompt and settings. Sets already done were kept, not run again.

5. **The agent does not beat the rules on the verdict.** In v2 it copies the rules' decisions. Where the rules are wrong (the `church` scene), agent_checks is wrong in the same way. Only running the reconstruction fixes these cases, whether a rule or the agent runs it.

6. **Agent_recon costs more.** It takes about 20 s per set against under 1 s for the rules. Each set also uses about 3,500 tokens, so the free daily limit covers only about 55 sets.

7. **Advice quality was not measured.** We check that the advice uses real numbers and real photo names (grounding). We did not score whether the advice is correct or useful, by hand or with an AI judge.

8. **The benchmark is artificial.** The damage (blur, darkness, missing views, duplicates, unrelated photos) was added by code to good photo sets from the Image Matching Challenge. Real users' photos can fail in other ways.

9. **One model, one run.** All agent results come from one model (`openai/gpt-oss-120b`) with temperature 0, run once. Other models, or the same model later, may behave differently.
