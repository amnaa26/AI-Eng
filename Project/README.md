# SFM-Triage

**Check your photos before you try to build a 3D model from them.**

Turning ordinary photos into a 3D model (Structure-from-Motion, done here with COLMAP) often fails without
saying why: the photos were blurry, too dark, too far apart, or nearly identical. SFM-Triage looks at a
photo set first and answers three questions:

1. **Will it work?** `good`, `borderline` or `failing`
2. **Why not?** `blur`, `dark`, `low_overlap`, `duplicates` or `other`
3. **What should I do?** plain-language advice and the list of photos to retake

The diagnosis is made by an **LLM agent with two tools**, and is compared against a **rule-based
baseline** on a benchmark with known answers. Everything runs on a CPU; the LLM is a free-tier API
(Groq, `openai/gpt-oss-120b`).

Course project for *AI Engineering* (Chip Huyen's book). Full results, ablations and failure analysis:
**[docs/REPORT.md](docs/REPORT.md)**.

---

## How it works

```
photos ──► quick checks (tool 1, ~1 s) ──► decide ──► 3D test run (tool 2, COLMAP, 4–25 s) ──► diagnosis
           blur, darkness, duplicates,      obvious     how many photos COLMAP can place        verdict, cause,
           overlap between photos           failure?                                          advice, retakes
                                            skip tool 2
```

| System | What it is |
|---|---|
| **rules** (A) | Fixed cut-offs on the quick checks. No AI. The baseline every other system must beat. |
| **rules_recon** | The same rules, but always also runs the 3D test. |
| **agent_checks** (B) | LLM agent that may only use the quick checks. |
| **agent_recon** (C) | LLM agent that may also call the 3D test when the quick checks are not conclusive. |

Safeguards around the agent:
- the answer must match a fixed JSON schema;
- every number it quotes must appear in a tool output, and every photo it names must exist (grounding);
- at most 4 steps;
- every LLM call is cached and logged;
- if the AI fails (rate limit, network), the app shows the rules' answer with the note
  *"AI unavailable, showing rules only"*.

## Results in one table

Held-out test (scenes never used for tuning), the same 20 photo sets for every system:

| System | Right verdicts | 95% interval | Median time | Tokens per set |
|---|---|---|---|---|
| rules | 16 / 20 | 0.58 – 0.92 | 0.7 s | 0 |
| rules_recon | 19 / 20 | 0.76 – 0.99 | 10.0 s | 0 |
| agent_checks | 16 / 20 | 0.58 – 0.92 | 10.4 s | 2,330 |
| agent_recon | 19 / 20 | 0.76 – 0.99 | 20.5 s | 3,554 |

**Main finding:** after the prompt was fixed (v2), the agent gives the **same verdict as the rules on all
20 sets**. Running the real 3D test is what fixes the hard cases. The agent's added value is
plain-language advice, a retake list and checked facts, not a better verdict. Details, limits and every
earlier run: [docs/REPORT.md](docs/REPORT.md).

---

## Run it (Windows, PowerShell; the same commands work on Linux/macOS with `/` paths)

**Needs:** Python 3.11+ (tested on 3.13 and 3.14), Node.js 18+ (tested on 24), about 1 GB of disk.
No GPU.

### 1. Install
```powershell
git clone https://github.com/amnaa26/AI-Eng.git
cd AI-Eng/Project
python -m pip install -r requirements.txt
cd frontend; npm install; cd ..
```

### 2. Settings
- Copy `.env.example` to `.env` and fill in an LLM key (only needed for the two AI systems):
  ```
  LLM_PROVIDER=groq
  GROQ_API_KEY=<your key>
  LLM_MODEL=openai/gpt-oss-120b
  ```
- Copy `frontend/.env.example` to `frontend/.env` (`VITE_API_URL=http://localhost:8000`, `VITE_MOCK=0`).

Without a key the app still works: the AI systems fall back to the rules and say so.

### 3. Start the app (two terminals, both from the repo folder)
```powershell
$env:SFM_ISOLATED_MATCHES="15"    # the evaluated overlap setting; the saved demo AI answers need it
python -m uvicorn sfm_triage.api.main:app --app-dir src --port 8000
```
(On Linux/macOS: `SFM_ISOLATED_MATCHES=15 python -m uvicorn ...`.) Without that line the app still runs,
but the overlap check uses the code's default of 25, and the saved demo AI answers are not used: they
were made with 15, so the AI demo falls back to the rules with a note.
```powershell
cd frontend; npm run dev
```
Open **http://localhost:5173**. The home page shows a demo photo set with its 3D point cloud. Pick other
demo sets, or upload 3–40 of your own photos (JPG/PNG) and choose a system.

- **Demo AI answers without a live LLM call:** the demo sets replay saved agent answers from
  `demo/agent/`. To make them again (uses the LLM cache, so repeat runs cost no tokens):
  `$env:PYTHONPATH="src"; python -m sfm_triage.precompute_agent_demo`
- **No backend at all:** set `VITE_MOCK=1` in `frontend/.env` to run the frontend with simulated data.

### 4. Tests
```powershell
python -m pytest -q -m "not slow"     # fast tests, about 20 s
python -m pytest -q -m slow           # also runs COLMAP for real, about 1 minute
cd frontend; npm run build            # type-check + production build
```

### 5. Command line (one photo folder)
```powershell
$env:PYTHONPATH="src"
python -m sfm_triage.cli diagnose --images path\to\photos --show-quality      # rules only
python -m sfm_triage.cli diagnose --images path\to\photos --recon             # rules + 3D test
python -m sfm_triage.cli agent --images path\to\photos --mode agent_recon     # LLM agent (needs .env)
```

---

## Reproduce the evaluation

The benchmark is built from the **Image Matching Challenge 2025** training data (Kaggle), which has
known camera poses. It is not included here: download it on Kaggle (`DATA` = the folder with
`train_labels.csv` and `train/`). CPU is enough; building took about an hour on Kaggle.

```bash
export PYTHONPATH=src
python -m sfm_triage.benchmark check   --data DATA    # pose convention check
python -m sfm_triage.benchmark build   --data DATA    # benchmark/manifest.jsonl (dev / held_out split by scene)
python -m sfm_triage.benchmark run     --data DATA    # COLMAP on every set -> benchmark/results.jsonl
python -m sfm_triage.benchmark summary

# thresholds tuned on dev, frozen for held-out
export SFM_ISOLATED_MATCHES=15
python -m sfm_triage.evaluate run --data DATA --split held_out --systems rules,rules_recon --rules-file rules.json
python -m sfm_triage.evaluate run --data DATA --split held_out --systems agent_checks,agent_recon \
    --rules-file rules.json --provider groq --model openai/gpt-oss-120b --sample 20 \
    --rows eval/rows_v2.jsonl --report eval/v2/summary.md
python -m sfm_triage.paired --model openai/gpt-oss-120b --out eval/paired_held_out_v2.md
```
The saved rows, summaries and settings of every run are in `eval/`.

**Known difference:** the evaluation used the dev-tuned settings (`SFM_ISOLATED_MATCHES=15` and
`rules.json`, which switches the duplicate rule off). The web app reads `SFM_ISOLATED_MATCHES` from the
environment (set it to 15 as in step 3), but its rules system keeps the duplicate rule at its default,
so on duplicate-heavy sets the app's rules can warn where the evaluated rules did not.

---

## Repository layout

| Path | What it is |
|---|---|
| `src/sfm_triage/quality.py` | Tool 1: quick checks (blur, darkness, near-duplicates, ORB overlap) |
| `src/sfm_triage/recon.py` | Tool 2: 3D test run (pycolmap: SIFT, exhaustive matching, incremental mapping), disk cache, point-cloud export |
| `src/sfm_triage/baseline.py` | System A: the rules |
| `src/sfm_triage/agent.py` | Systems B and C: the agent, its prompt, format and grounding checks |
| `src/sfm_triage/llm.py` | One wrapper for every LLM call: provider switch, cache, retries, log |
| `src/sfm_triage/schemas.py` | Shared data shapes (QualityReport, ReconResult, Diagnosis) |
| `src/sfm_triage/benchmark.py` | Builds damaged photo sets and measures the real outcome |
| `src/sfm_triage/evaluate.py`, `metrics.py`, `paired.py` | Evaluation, metrics, paired comparison with Wilson intervals |
| `src/sfm_triage/api/` | FastAPI backend: jobs, demo sets, thumbnails, point clouds |
| `src/sfm_triage/cli.py`, `precompute_agent_demo.py` | Command line; saved agent answers for the demo |
| `frontend/` | React + TypeScript + Three.js app (Vite) |
| `tests/` | pytest tests (fake LLM, synthetic photo sets) |
| `eval/` | Saved evaluation rows, summaries and settings |
| `demo/` | Demo photo sets with their saved reconstructions, saved agent answers and Gaussian splats. This public copy includes only the 3 sets that have splats; the photos are Kaggle competition data. |
| `docs/REPORT.md` | Report: ablations, results, failure analysis, limitations |
| `rules.json` | Dev-tuned rule setting used in the evaluation |
| `API_CONTRACT.md` | The API the frontend uses |
| `splat/` | Gaussian splatting experiment for demo sets (prototype, not evaluated, see below) |

## We also tried: Gaussian splatting (prototype, not evaluated)
Besides the sparse point cloud, we tried to show each demo set as a **3D Gaussian Splatting** model, a
photo-realistic 3D view built from the same photos.

- **What we did:** `splat/train_splat.py` re-runs our COLMAP settings on the demo photos, trains a
  splat with **gsplat v1.5.3** on a Kaggle T4 GPU (7,500 steps, about 5–12 minutes per set), and saves it
  with gsplat's compressed `.ply` writer (about 16 bytes per gaussian). In the app, a **Splat preview**
  switch shows it, drawn with **Spark** (`@sparkjsdev/spark`), which is downloaded only when switched on.
  Steps: `splat/KAGGLE_CELLS.md`.
- **Trained:** Sacré-Cœur clean, St Paul's clean and Sacré-Cœur with some blurry photos.

  | Set | Gaussians | Compressed file | PSNR on held-out views |
  |---|---|---|---|
  | Sacré-Cœur, clean | 1,011,899 | 15.6 MB | 12.6 dB |
  | St Paul's, clean | 774,021 | 11.9 MB | 15.6 dB |
  | Sacré-Cœur, some blurry | 1,073,609 | 16.6 MB | not measured |

- **Result: poor.** With only 14 training photos per scene, the splats are dominated by floating blobs,
  mostly invented sky, around a recognisable building base. A good splat usually needs a PSNR of 25 dB
  or more and many more photos. The blurry set did not look clearly worse than the clean ones, so the
  splats do not illustrate the triage result.
- **Problems solved on the way:**
  - gsplat's old COLMAP reader needs a NumPy-2 fix on Python 3.13, and it can't read the files on Windows;
  - a name clash with Kaggle's preinstalled `datasets` package;
  - a crash in gsplat's preview video for sets with fewer than 12 placed photos;
  - Spark's renderer kept slowing the page after the preview was switched off.
- **Nothing in the evaluation uses it.** It is kept as a documented experiment.

## Data and credits
Photos come from the Kaggle **Image Matching Challenge 2025** training data. Only the three small demo
sets used for the Gaussian-splat demo (16 photos each, 800 px) are included here; the full benchmark data
must be downloaded from Kaggle.
3D reconstruction: COLMAP via pycolmap. 3D view: Three.js. LLM: Groq free tier.
