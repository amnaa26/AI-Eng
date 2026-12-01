# Gaussian splat preview on Kaggle (prototype, not evaluated)

These cells run top to bottom with no manual steps, so run them as a **saved version**: Kaggle then keeps
the output files even if your browser session ends (an interactive session wipes `/kaggle/working`
when it stops). Expect about 45 minutes in total: installs and GPU-code compiling about 15, then roughly
13 + 6 + 6 minutes of training.

## Before you start (on your laptop)

```
D:\Softwares\python\python.exe splat/train_splat.py pack --only pt_sacrecoeur_trevi_tajmahal__sacre_coeur__b0__clean,pt_stpeters_stpauls__st_pauls_cathedral__b0__clean,pt_sacrecoeur_trevi_tajmahal__sacre_coeur__b0__blur_partial
```

This writes `splat_upload.zip` in the repo folder. On Kaggle, upload it as a **new version** of your
`sfm-triage-splat` dataset (Dataset page -> New Version), so the notebook gets the updated script.

Notebook settings: **Accelerator: GPU T4 x1** (or x2; only one is used), **Internet: on**, and the
`sfm-triage-splat` dataset added as input.

## Cells

**1. GPU and torch**
```python
!nvidia-smi --query-gpu=name,memory.total --format=csv
import sys, torch
print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "gpu ok:", torch.cuda.is_available())
```

**2. Copy the files and choose the sets**
```python
import glob, os, shutil
manifest = glob.glob("/kaggle/input/**/demo/manifest.json", recursive=True)[0]
shutil.copytree(os.path.dirname(os.path.dirname(manifest)), "/kaggle/working/repo", dirs_exist_ok=True)
os.chdir("/kaggle/working/repo")
SETS = ("pt_sacrecoeur_trevi_tajmahal__sacre_coeur__b0__clean,"
        "pt_stpeters_stpauls__st_pauls_cathedral__b0__clean,"
        "pt_sacrecoeur_trevi_tajmahal__sacre_coeur__b0__blur_partial")
!ls demo/sets
```

**3. COLMAP dataset per set (pycolmap 4.2.1, the version our recon.py was tested with)**
```python
!pip install -q pycolmap==4.2.1
!python splat/train_splat.py prepare --only {SETS} 2>&1 | grep -v -E "^[IW][0-9]{8}"
```
Expected: sacre_coeur clean 16/16, st_pauls clean 16/16, sacre_coeur blur_partial 11/16.

**4. Install gsplat v1.5.3 and its trainer's requirements.** This replaces pycolmap with the old reader
gsplat uses, which is why cell 3 comes first. Kaggle has Python 3.13, where `numpy<2` has no wheel, so
that pin is skipped and the old reader gets a one-line numpy-2 fix (`np.uint64(-1)` written as
`np.uint64(2**64 - 1)`, the same value). `fused-ssim` / `fused-bilagrid` import torch while building, so
they need `--no-build-isolation` (a few minutes each).
```python
!git clone --branch v1.5.3 --depth 1 https://github.com/nerfstudio-project/gsplat.git /kaggle/working/gsplat
!pip install -q ninja gsplat==1.5.3
!grep -v -E "^numpy|fused-ssim|fused-bilagrid" /kaggle/working/gsplat/examples/requirements.txt > /kaggle/working/req.txt
!pip install -q -r /kaggle/working/req.txt
!pip install -q --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5"
!pip install -q --no-build-isolation "git+https://github.com/harry7557558/fused-bilagrid@90f9788e57d3545e3a033c1038bb9986549632fe"
import importlib.util, pathlib
sm = pathlib.Path(importlib.util.find_spec("pycolmap").submodule_search_locations[0]) / "scene_manager.py"
sm.write_text(sm.read_text().replace("np.uint64(-1)", "np.uint64(2**64 - 1)"))
!python -c "import numpy, torch, gsplat, fused_ssim, fused_bilagrid, tyro, nerfview; from pycolmap import SceneManager; print('imports ok', 'numpy', numpy.__version__, 'torch', torch.__version__, 'gsplat', gsplat.__version__)"
```

**5. Train** (one GPU; the script also adds the empty `examples/datasets/__init__.py` that stops Kaggle's
Hugging Face `datasets` package from hiding gsplat's own `datasets` folder, and skips the evaluation
step for sets with fewer than 12 placed photos, where gsplat's preview-video step would crash)
```python
%env CUDA_VISIBLE_DEVICES=0
!python splat/train_splat.py train --gsplat-dir /kaggle/working/gsplat --check-only
!python splat/train_splat.py train --gsplat-dir /kaggle/working/gsplat --only {SETS}
```

**6. Compressed export and zip** (gsplat's own compressed `.ply`, which Spark reads; no extra library)
```python
!python splat/train_splat.py export --only {SETS}
```
It prints, per set: gaussians, raw MB, **base MB** (base colour only: the file the app loads and git
keeps) and full MB (with view-dependent colour, not committed), plus the held-out-view scores.

**7. Keep the saved output small** (the checkpoints are hundreds of MB and not needed)
```python
!rm -rf /kaggle/working/gsplat /kaggle/working/splat_work/*/result/ckpts /kaggle/working/splat_work/*/result/renders
!du -sh /kaggle/working/splats.zip /kaggle/working/splat_work
```

## Run it

Click **Save Version -> Save & Run All (Commit)**. When it finishes, open the version's **Output** tab
and download **`splats.zip`** (and, if you like, one preview video from
`splat_work/<set>/result/videos/`). Send me the printed output of cells 3, 5 and 6 (the version's Log
tab shows it).

On your laptop, unzip `splats.zip` into `D:\sfm-triage\demo\splats\`. Per set you get
`<set_id>.ply` (base colour, committed), `<set_id>.sh3.ply` (full colour, ignored by git) and
`<set_id>.json` (upright transform and training info, committed).

## If the result looks wrong

- Blurry areas, gaps and floating blobs are partly expected with 16 photos. Training uses world
  normalisation **off** so the upright transform stays valid; tell me before changing that.
- Splat upside down or tilted compared with the point cloud: tell me.
