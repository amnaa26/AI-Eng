# Benchmark

Builds damaged variants of real IMC 2025 scenes, runs COLMAP on each, and measures the real outcome
against ground-truth poses. See the docstring in `src/sfm_triage/benchmark.py`.

Order on Kaggle (CPU is enough):
1. `check`   : verifies the pose convention on a few clean scenes (do this first)
2. `build`   : writes `benchmark/manifest.jsonl` (which images, which damage, dev / held_out split by scene)
3. `run`     : COLMAP on every set -> `benchmark/results.jsonl` (resumable, saved after every set)
4. `summary` : outcome table per variant

Rules: tune thresholds and prompts on `dev` only. Never change them after looking at `held_out`.
The images come from the Kaggle competition: do not redistribute them.
