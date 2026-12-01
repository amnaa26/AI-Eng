# SFM-Triage: report

**An LLM agent that checks a photo set before 3D reconstruction, compared against a rule-based baseline.**
AI Engineering course project, Amna (solo).

## Summary

- We built four systems that say whether a photo set will reconstruct (`good` / `borderline` /
  `failing`), name the cause, and list the photos to retake: plain **rules**, **rules + 3D test**, and an
  **LLM agent** with one or two tools.
- We built a benchmark with known answers: good photo sets from the Image Matching Challenge 2025,
  damaged in code (blur, darkness, missing views, duplicates, unrelated photos), with the true outcome
  **measured** by running COLMAP and comparing camera poses with the ground truth.
- **Main result (held-out, the same 20 sets for every system):** rules 16/20, rules + 3D test 19/20,
  agent with quick checks 16/20, agent with 3D test 19/20.
- **The 3D test is what helps.** It raises recall on failing sets from 6/10 to 9/10, for the rules and
  for the agent alike.
- **The final agent gives the same verdict as the rules on all 20 sets.** Its added value is the
  explanation, the retake list, and the fact that every number it quotes is checked against the tools.
  It is slower (10–20 s against under 1 s) and uses 2,300–3,600 tokens per set.
- **The first agent prompt (v1) failed badly:** it warned about almost every good set (recall for "good"
  0.17) and never used its second tool. Telling the model what each number means fixed this.
- **Every agent answer was grounded,** and 19 of 20 were in the right format on the first try.
- **Biggest error sources:**
  - "photos placed" is not "photos placed correctly";
  - one scene (`church`) breaks far more easily than the quick checks can see;
  - the cheap overlap check misses real overlap problems.
- **We also tried Gaussian splatting** for three demo sets (gsplat on a Kaggle GPU, shown in the app with
  Spark). With only 14 training photos the result is poor, mostly floating blobs (held-out PSNR
  12.6–15.6 dB). It is documented as a prototype and not used in any result (F7).

---

## 1. The task and the systems

**Input:** 16 photos of one scene. **Output:** a verdict, a cause, evidence, advice, and photos to retake.

**Two tools** (plain code; the LLM can only ask for them by name):

| Tool | What it measures | Cost |
|---|---|---|
| `quality_report` (quick checks) | Share of blurry photos (sharpness below 60), share of dark photos (brightness below 50), near-duplicate pairs (8×8 image hash), and overlap: the best ORB feature-match count of each photo with any other photo. A photo is "isolated" below 15 matches. | about 1 s |
| `run_reconstruction` (3D test) | Real COLMAP run (pycolmap, SIFT with at most 2,000 features, exhaustive matching, incremental mapping, CPU). Returns photos placed ("registered"), 3D points and reprojection error. Cached by image content. | 4–25 s |

**Four systems:**

| System | Decision |
|---|---|
| rules | Fixed cut-offs. Blur or dark share: 0.2 = borderline, 0.5 = failing. Isolated share: 0.15 = borderline, 0.5 = failing. The worst problem decides. |
| rules_recon | The same, plus the 3D test always. Placed share: 0.8 or more = good, 0.4 or more = borderline, else failing. It can only make the verdict worse. |
| agent_checks | LLM agent (`openai/gpt-oss-120b`, Groq free tier, temperature 0) with tool 1 only. |
| agent_recon | The same agent, with both tools. |

**Agent safeguards** (each one measured):
- **Format check:** the answer must pass a fixed schema (Pydantic). If it fails, the model gets one repair attempt.
- **Grounding check:** every number in the evidence must appear in a tool output, and every photo name must exist. If not, one repair attempt.
- **Step limit:** at most 4 steps.
- **One LLM wrapper:** every call is cached and logged, and replies the provider rejected but returned in its error ("tool_use_failed") are recovered.
- **Fallback:** in the app, if the AI fails, it shows the rules' answer with a note.

## 2. Benchmark and labels

- **Data:** Image Matching Challenge 2025 training scenes, which come with ground-truth camera poses.
  - Each set has 16 photos, resized to at most 800 px.
  - The sets are split into **dev** (for tuning) and **held-out** (for final tests only) **by scene**, so no test scene is ever seen while tuning.
- **Eight variants per base set:**

  | Variant | Damage |
  |---|---|
  | clean | none |
  | blur | all photos blurred |
  | blur_partial | about 35% blurred |
  | dark | all photos darkened |
  | dark_partial | about 35% darkened |
  | low_overlap | photos picked far apart |
  | duplicates | half the photos repeated |
  | foreign | a third of the photos from another scene |

- **Two labels per set:**
  - **cause** = what we did to the photos (known by construction);
  - **outcome** = what COLMAP really achieved. A photo counts as correct when its estimated rotation is within 5° of the truth. 80% or more correct = good, 40–80% = borderline, under 40% = failing.

  The outcome is always measured, never assumed: some damaged sets still reconstruct.
- **Filter:** only base sets whose clean version reconstructs as "good" are used. Otherwise the damage cannot explain the result.
- **Size:** 48 dev sets and 30 held-out sets. The 30 held-out sets come from four scenes: `sacre_coeur`, `church`, `st_peters_square` and `piazza_san_marco`.

## 3. Measures

| Measure | Meaning |
|---|---|
| Accuracy | share of sets with the right verdict, with a **95% Wilson interval** (how far the true score could be, given so few sets) |
| Precision / recall per verdict | P: of the sets given this verdict, how many truly had it. R: of the sets that truly had it, how many were found. |
| Cause accuracy | right cause, counted only on sets that really had a problem |
| False alarm | good set called `failing` |
| Over-warn | good set called anything but `good` (equals 1 − recall of good) |
| Valid first try / grounded | right format without repair / every quoted fact real |
| Ran 3D test, median time, tokens per set | cost |

---

## 4. Runs and ablations, in the order they were made

### 4.1 Tuning the rules (dev, 48 sets)

| Setting | Verdict accuracy | Cause accuracy |
|---|---|---|
| Untuned rules | 0.729 | 0.972 |
| Tuned: overlap check loosened (`SFM_ISOLATED_MATCHES` 25 → 15), duplicate rule switched off (`rules.json`) | **0.812** | 0.833 |
| Tuned rules + 3D test | **0.854** | – |

- **Why the duplicate rule went:** on dev, duplicates alone never broke a reconstruction.
- **Trade-off:** loosening the overlap check raised verdict accuracy but **lowered cause accuracy**. Some real low-overlap sets are now called "good" (see failure F3).
- **Disclosure:** the untuned rules had been run once on the held-out split before tuning. Tuning itself used dev only.

### 4.2 Held-out v1 (20 random sets, prompt v1)

| System | Verdict acc. | Cause acc. | False alarm | Over-warn | Valid 1st try | Grounded | Tokens/set |
|---|---|---|---|---|---|---|---|
| rules | 1.00 | 1.00 | 0 | 0 | – | – | 0 |
| rules_recon | 1.00 | 1.00 | 0 | 0 | – | – | 0 |
| agent_checks | 0.60 | 0.71 | 0.33 | 0.83 | 0.50 | 1.00 | 2,636 |
| agent_recon | 0.45 | 0.79 | 0.67 | 0.83 | 0.45 | 1.00 | 2,750 |

- **Rules 20/20 is misleading:** the sample happened to contain no low-overlap sets (see 4.3). Even 20/20 only means a true accuracy of 0.84–1.00.
- **The v1 agent over-warned and never used its second tool** (see failure F4).

### 4.3 Rules on the full held-out split (30 sets)

| System | Right verdicts | Accuracy (95%) | Cause acc. | False alarm | Failing called good |
|---|---|---|---|---|---|
| rules | 22/30 | 0.733 (0.56–0.86) | 0.87 | 0 | 1/14 |
| rules_recon | 27/30 | 0.900 (0.74–0.97) | 0.87 | 0 | 0/14 |

Verdict accuracy by variant:

| System | blur | blur_partial | clean | dark | dark_partial | duplicates | foreign | low_overlap |
|---|---|---|---|---|---|---|---|---|
| rules | 1.0 | 0.75 | 1.0 | 1.0 | 0.5 | 0.67 | 0.33 | 0.5 |
| rules_recon | 1.0 | 1.0 | 1.0 | 1.0 | 0.75 | 0.67 | 1.0 | 0.75 |

- **The easy sample hid the weak spot:** the rules fall from 20/20 on the random sample to 22/30 on the full split.
- **The 3D test fixes most of it:** 5 more sets right, mainly the "unrelated photos" and partly-damaged sets.

### 4.4 Prompt v2, checked on dev (8 sets)

v2 tells the model what each number means, using the rules' cut-offs. For example:
- isolated share: 0.15 = risky, 0.5 = serious;
- duplicates alone are harmless;
- skip the 3D test only for an obvious failure (half or more of the photos blurry, dark or isolated), otherwise run it.

| System | Verdict acc. | Ran 3D test | Median time | Tokens/set |
|---|---|---|---|---|
| agent_checks | 7/8 | 0/8 | 9.5 s | 2,070 |
| agent_recon | 8/8 | 7/8 | 30.3 s | 3,582 |

### 4.5 Held-out v2: the fair comparison (the same 20 sets for all four systems)

20 sets: 6 truly good, 4 borderline, 10 failing.

| System | Accuracy (95%) | Cause acc. | False alarm | Failing called good | Ran 3D test | Median time | Tokens/set |
|---|---|---|---|---|---|---|---|
| rules | 16/20 (0.58–0.92) | 14/14 | 0/6 | 0/10 | 0/20 | 0.7 s | 0 |
| rules_recon | 19/20 (0.76–0.99) | 14/14 | 0/6 | 0/10 | 20/20 | 10.0 s | 0 |
| agent_checks | 16/20 (0.58–0.92) | 14/14 | 0/6 | 0/10 | 0/20 | 10.4 s | 2,330 |
| agent_recon | 19/20 (0.76–0.99) | 13/14 | 0/6 | 0/10 | 14/20 | 20.5 s | 3,554 |

Precision and recall per verdict:

| System | good P / R | borderline P / R | failing P / R |
|---|---|---|---|
| rules | 6/6, 6/6 | 4/8, 4/4 | 6/6, **6/10** |
| rules_recon | 6/6, 6/6 | 4/5, 4/4 | 9/9, **9/10** |
| agent_checks | 6/6, 6/6 | 4/8, 4/4 | 6/6, **6/10** |
| agent_recon | 6/6, 6/6 | 4/5, 4/4 | 9/9, **9/10** |

Confusion (true → predicted):
- **rules and agent_checks:** good→good 6, borderline→borderline 4, failing→failing 6, **failing→borderline 4**.
- **rules_recon and agent_recon:** good→good 6, borderline→borderline 4, failing→failing 9, **failing→borderline 1**.

Agent quality and cost:
- **Format and grounding:** valid on the first try 19/20 for each agent, grounded 20/20, 0 errors. 3 replies were recovered from a provider error.
- **Use of the 3D test:** agent_recon ran it on 14/20 sets. It skipped it only on the 6 obviously blurry or dark sets, and called all 6 correctly "failing".

### 4.6 What the ablation shows

| Comparison | Effect on these 20 sets |
|---|---|
| **+ 3D test** (rules → rules_recon) | +3 right verdicts; failing recall 6/10 → 9/10; time 0.7 s → 10 s |
| **+ LLM agent** (rules → agent_checks) | 0 change in verdicts (identical on 20/20); +10 s and 2,330 tokens per set; adds written advice and a retake list |
| **Agent + 3D test** (agent_checks → agent_recon) | +3 right verdicts, the same as adding the 3D test to the rules (identical to rules_recon on 20/20) |
| **Agent deciding when to skip the 3D test** | skipped 6 of 20 (all correct); still slower than always running it without an LLM (20.5 s against 10.0 s), because each LLM call costs time |
| **Prompt calibration** (v1 → v2) | recall for "good" 0.17 → 1.00; the agent starts using the 3D test (0% → 70% of sets). Not a paired comparison: v1 and v2 used different sets. |

---

## 5. Failure analysis

Every wrong verdict in the final comparison, and the lessons from earlier runs.

**F1. "Placed" is not "placed correctly".** The systems that use the 3D test judge by the share of
photos COLMAP *placed*. The truth counts only photos placed *within 5° of the real camera*.

| Set | What the system saw | Its verdict | Truth |
|---|---|---|---|
| piazza_san_marco / dark_partial | 11/16 placed (0.69), 31% dark | borderline (all four systems) | failing |
| church / duplicates (full split) | 9/16 placed | borderline (rules_recon) | failing |
| sacre_coeur / low_overlap (full split) | 16/16 placed | good (rules_recon) | borderline |

COLMAP can place a photo with a badly wrong pose, so the placed share over-states success. This is the
only mistake left for the agent with the 3D test. A better signal (pose consistency, reprojection error,
number of 3D points per photo) would be the next step.

**F2. One scene breaks much more easily (`church`).**
- **What happened:** for the partly damaged church sets (dark_partial, low_overlap, foreign), the quick checks saw only 25–31% of photos affected, which is the "borderline" zone. But COLMAP failed completely.
- **Why the quick checks miss it:** they describe the photos, not how hard the scene is (repeated structure, small overlap between views).
- **Fix:** the 3D test catches all three. Rules alone and agent_checks are wrong on them; both 3D-test systems are right.
- **Full split:** 5 of the rules' 8 mistakes are in this scene, and the 3D test fixes 4 of them.

**F3. The cheap overlap check is weak.** The overlap check counts ORB feature matches. Loosening it on
dev (25 → 15 matches) improved verdicts but hides real overlap problems:
- **sacre_coeur:** the low_overlap and foreign sets were called "good" by the rules, but the truth was borderline;
- **dev, grand_place_brussels / low_overlap:** agent_checks saw an isolated share of 0.12, under the 0.15 cut-off, and said "good", but the set failed;
- **cause accuracy:** on dev it fell from 0.97 to 0.83 with this setting.

**F4. Agent v1: no calibration, and over-cautious tool use.**
- **What the v1 prompt did:** it listed the numbers the agent would get but never said what they mean.
- **Over-warning:** the model treated "5 near-duplicate pairs" or small blur shares as dangerous, and warned about 5 of every 6 good sets (false alarms 0.33–0.67).
- **Never ran the 3D test:** it was allowed only "when the quick checks are not conclusive", and the model always judged them conclusive, so agent_recon behaved like agent_checks.
- **Fix (v2):** give the meaning of each number, state that duplicates alone are harmless, and give an explicit rule for when to run the 3D test.

**F5. Agent v2 copies the rules.** Because v2 uses the rules' own cut-offs, its verdicts match the
rules on all 20 sets, including the rules' mistakes. The one difference is a cause:
- **Set:** st_peters_square / dark_partial.
- **agent_recon's answer:** "low_overlap" (truth: "dark").
- **Why:** the darkened photos also match fewer features, so the isolated share (0.38) was higher than the dark share (0.31). One damage produced two symptoms, and the model picked the bigger number.

**F6. Practical problems.**
- **Free-tier daily limit:** Groq's free tier allows 200,000 tokens a day. It stopped a held-out run at set 18 of 20, which was finished the next day with the same settings.
- **Recovered replies:** the provider rejected some well-formed answers as bad tool calls ("tool_use_failed"). The wrapper recovers them from the error message (3 times in the final runs).
- **Compute:** a full-size 128-photo COLMAP run took about 3 hours on a CPU, so sets were kept to 16 photos at 800 px.

**F7. Optional Gaussian-splat preview (not evaluated).** We trained 3D Gaussian Splatting for three demo
sets (gsplat, about 6–12 minutes each on a Kaggle T4). With 14 training photos the splats are dominated
by floating blobs, mostly invented sky (held-out view PSNR 12.6 and 15.6 dB). It is kept only as a
visual prototype and is not part of any result above.

---

## 6. Against the proposal's targets

| Target | Result | Met? |
|---|---|---|
| Verdict accuracy ≥ 85% **and** beat the rules | agent_recon 95%, agent_checks 80%; both tie the matching rules system | partly |
| Cause accuracy ≥ 70% | 100% and 93% | yes |
| False alarms ≤ 10% | 0% | yes |
| Valid JSON first try ≥ 95% | 95% | yes |
| LLM-judge agreement (kappa ≥ 0.6) | not built; advice quality not scored | no |
| Fast path ≤ 5 s | 10.4 s median | no |
| Full path ≤ 60 s | 20.5 s median | yes |
| Router saves ≥ 30% tokens | not measured against a no-router agent | no |
| Cache: repeat ≥ 5× faster | caches built (3D tests and LLM calls), speed-up not measured | no |

Change from the proposal: the reconstruction tool is COLMAP (pycolmap, SIFT, CPU), not the
SuperPoint/LightGlue pipeline from the Computer Vision course project, because it runs on a free CPU and
returns placed cameras and poses directly.

## 7. Limitations

1. **v2 is not a fully fresh test.** The over-warning was first seen on held-out v1; v2 was then
   written using the dev-tuned rule cut-offs and checked on only 8 dev sets.
2. **v1 and v2 used different held-out sets and scenes.** v1 included `british_museum` and `wall`; the
   full held-out split now has `sacre_coeur`, `church`, `st_peters_square` and `piazza_san_marco`. The
   benchmark list appears to have been rebuilt between the runs, so v1 and v2 cannot be compared set
   by set.
3. **Small samples.** 20 sets give wide intervals (0.58–0.92 for 16/20); only 6 good sets were in the
   comparison.
4. **Synthetic damage.** Real users' photos fail in other ways (motion, reflections, moving people).
5. **One model, one run.** `openai/gpt-oss-120b`, temperature 0, free tier, run once.
6. **Advice quality was not measured.** Only its format and grounding were checked.
7. **The app's default thresholds differ** from the evaluated ones (see the README).

## 8. Reproducibility

- Code: `src/sfm_triage/`. Commands: README, "Reproduce the evaluation".
- Saved runs:
  - `eval/rows.jsonl`: the full held-out rules runs;
  - `eval/rows_v2.jsonl`: the agent v2 runs, dev and held-out;
  - `eval/v2/`: the summaries;
  - `eval/paired_held_out_v2.md`: the fair 20-set table;
  - `eval/*config*.json`: the thresholds used.
- The v1 agent rows were not kept. Their numbers (section 4.2) come from the summary recorded at the time.
- The v1 prompt is kept in `docs/agent_v1.py.txt`.
