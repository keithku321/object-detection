# Command reference

Copy-paste commands for this repository. Run everything from the repository root. The blocks use PowerShell (Windows); on Colab or Linux the same
`python -m ...` lines work in a shell, with `/` in paths. **Keep this file in step with the code: when a command line, flag or default changes, update it here.**

Contents: [Setup](#setup) · [Datasets](#datasets) · [Train](#train-locally) · [Results and plots](#results-and-plots) · [Evaluate and export](#evaluate-speed-and-export) · [Demo](#demo) · [Tests](#tests) · [Troubleshooting](#troubleshooting)

Conventions used below:
- `--project runs` puts all runs in `runs/` (git-ignored). A run folder is `runs/<task>/<run name>/`, with `weights/`, Ultralytics' own charts and `results.csv`. The
  **results plot is saved straight into the tracked folder `results/plots/<task>/`**, so it can go into a pull request (see [Results and plots](#results-and-plots)).
- Re-running the same training command **resumes** an unfinished run and **skips** a finished one. Use `--label` (Plans A) or a new `--seed` to start a separate run.
- Every finished run appends a row to `results/<task>.csv`. A short trial run goes into the same file, so give trials a `--label` or delete the row afterwards.
- Defaults: image size 640, batch 16, 2 dataloader workers on Windows, YOLO26 `n` scale. Add `--workers 0` if the dataloader hangs, `--batch 8` on out-of-memory.

## Setup

Create the virtual environment (Python 3.12 is the reference; 3.14 also works with the CUDA wheels):

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

Install for a PC with an NVIDIA GPU (CUDA build of PyTorch, about 2.7 GB). Colab uses `requirements.txt` instead:

```powershell
pip install -r requirements-local.txt
```

Switch an existing CPU-only environment to the CUDA build:

```powershell
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Check that PyTorch sees the GPU (should print `True` and the GPU name):

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
```

Print Python, PyTorch, Ultralytics and GPU details (for bug reports):

```powershell
python -c "from common.environment import printEnvironment; printEnvironment()"
```

GPU usage while training (second terminal):

```powershell
nvidia-smi -l 2
```

Python 3.14 only: install PySODMetrics for Plan D (see `requirements-local.txt`):

```powershell
pip install scikit-image scikit-learn scipy
pip install pysodmetrics==1.6.2 --no-deps
```

## Datasets

Datasets are never committed (Brackish excepted). Full terms and links: `datasets/README.md`.

Plan A, Brackish (0.7 GB download, clip-based split, writes `underwater/dataset/brackish/` with `dataset.yaml`):

```powershell
python -m underwater.prepareBrackish --output underwater/dataset
```

Same, but keep the Roboflow split (leaks video frames across splits; say so in any report):

```powershell
python -m underwater.prepareBrackish --output underwater/dataset --keep-original-split
```

Build `brackish.zip` for Google Drive as well:

```powershell
python -m underwater.prepareBrackish --output underwater/dataset --zip
```

Regenerate only `underwater/dataset/brackish/dataset.yaml` when the images are already there (the file is git-ignored and holds this machine's path):

```powershell
python -c "import json; from pathlib import Path; from common.datasets import writeDatasetYaml; names = next(e for e in json.loads(Path('datasets/manifest.json').read_text(encoding='utf-8'))['datasets'] if e['name'] == 'brackish')['classNames']; print(writeDatasetYaml(Path('underwater/dataset/brackish').resolve(), names, testSplit='images/test'))"
```

Plan B, DAWN (139 MB, downloads from Mendeley Data, verifies SHA-256, renumbers classes, writes the five folds):

```powershell
python -m weather.prepareDawn --download-to weather/dataset --output weather/dataset/dawn
```

DAWN from raw folders you already have:

```powershell
python -m weather.prepareDawn --source weather/dataset/dawn_raw --output weather/dataset/dawn
```

Plan C, VisDrone: Ultralytics downloads and converts it by itself on the first training run (1.8 GB, goes to its own datasets folder); nothing to prepare.

Plan D, COD10K and CAMO (about 1.7 GB): download by hand from the links in `datasets/README.md`, then pass the folder that contains `TrainDataset/` and `TestDataset/` as `--dataset` (examples below use `camoedge/dataset/camo`).

Plan D from the SINet Google Drive links with `gdown` (checked 2026-10-22: `TrainDataset.zip` holds 4,040 COD10K-Tr + CAMO-Tr pairs, `TestDataset.zip` holds COD10K 2,026, CAMO 250 and CHAMELEON 76; SHA-256 values in `localSetup.md`). `gdown` is only a download helper, so install it outside the project's `.venv` if you prefer:

```powershell
pip install gdown
```

```powershell
gdown 1D9bf1KeeCJsxxri6d2qAC7z6O1X_fxpt -O camoedge/dataset/TrainDataset.zip
```

```powershell
gdown 1QEGnP9O7HbN_2tH999O3HRIsErIVYalx -O camoedge/dataset/TestDataset.zip
```

```powershell
Get-FileHash camoedge/dataset/TrainDataset.zip, camoedge/dataset/TestDataset.zip -Algorithm SHA256
```

```powershell
Expand-Archive camoedge/dataset/TrainDataset.zip camoedge/dataset/camo
```

```powershell
Expand-Archive camoedge/dataset/TestDataset.zip camoedge/dataset/camo
```

## Train locally

### All plans one after the other (`scripts/trainAllPlans.py`)

Trains the Phase 1 baselines: A `baseline`, B `teacher` then `student` on fold 0, C `baseline`, D `E1`. Plan A's run and results row are named
`baseline-<epochs>ep`, because `results/underwater.csv` already holds the 20-epoch `baseline` row of seed 0. Each run is a separate process whose output is shown
live in the console and copied to its own log in `<project>/logs/`, next to a summary log `<date>_trainAllPlans.log`; a failed run does not stop the others, and the
PC is kept awake until the last run ends. Start it from the repository root with the `.venv` interpreter, because the runs use the interpreter that started them:

```powershell
.venv\Scripts\python.exe -m scripts.trainAllPlans --epochs 50 --project runs
```

One-epoch check of every plan. A trial needs its own `--project` and `--results-folder`: Plans A, B and C find an earlier results row by variant, seed and fold
or split (not by epochs), so a one-epoch row in `results/` would make the real run skip its evaluation:

```powershell
.venv\Scripts\python.exe -m scripts.trainAllPlans --epochs 1 --project runs/epoch1-check --results-folder runs/epoch1-check/results
```

Phase 2 quick wins (`plans/06-middle-stage-schedule.md`): A `cbam-a` and `enhance-baseline` on a grey-world + CLAHE copy of Brackish (written first, then
reused); B `teacher-<2 × epochs>ep` and `student-<2 × epochs>ep` on fold 0, then the `lambda0` check against the Phase 1 teacher; C `p2` and `baseline@960`; D `E2`:

```powershell
.venv\Scripts\python.exe -m scripts.trainAllPlans --phase 2 --epochs 50 --project runs
```

One-epoch check of Phase 2. Plan B's `lambda0` needs a fold-0 teacher in the trial project, so copy the Phase 1 one there first:

```powershell
Copy-Item -Recurse runs/weather/teacher-fold0-seed0 runs/epoch1-check-phase2/weather/teacher-fold0-seed0
.venv\Scripts\python.exe -m scripts.trainAllPlans --phase 2 --epochs 1 --project runs/epoch1-check-phase2 --results-folder runs/epoch1-check-phase2/results
```

Only some plans:

```powershell
.venv\Scripts\python.exe -m scripts.trainAllPlans --epochs 50 --project runs --plans B D
```

Follow a running log (second terminal):

```powershell
Get-ChildItem runs/logs/*.log | Sort-Object LastWriteTime | Select-Object -Last 1 | Get-Content -Wait -Tail 20
```

### Windows scheduled task (`scripts/registerTrainingTask.ps1`)

Registers the task `ObjectDetection-TrainAllPlans` and starts it at once: it runs the command above (50 epochs, `--project runs`) in a visible Windows PowerShell
window in the repository root, as the signed-in user and only while that user is signed in. The window stays open after the last run so the summary can be read:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\registerTrainingTask.ps1
```

Start at a set time instead, for example overnight:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\registerTrainingTask.ps1 -StartAt "2026-10-23 01:00"
```

State and last result of the task:

```powershell
Get-ScheduledTask -TaskName ObjectDetection-TrainAllPlans | Get-ScheduledTaskInfo
```

Start it again after a restart or sign-out (unfinished runs resume, finished ones are skipped):

```powershell
Start-ScheduledTask -TaskName ObjectDetection-TrainAllPlans
```

Stop the training: press Ctrl+C in its window or close the window (closing ends every process in it). Delete the task (runs, results and weights stay):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\registerTrainingTask.ps1 -Remove
```

### Results folder for trials

Any training command can write its results rows somewhere else through the environment variable `FYP_RESULTS_FOLDER` (`common/results.py`):

```powershell
$env:FYP_RESULTS_FOLDER = "runs/trial/results"; python -m smallobject.train --variant baseline --seed 0 --epochs 1 --project runs/trial; Remove-Item Env:FYP_RESULTS_FOLDER
```

### Plan A: underwater (`underwater/train.py`)

Variants: `baseline`, `yolo11`, `yolov8`, and `<block>-<placement>` with blocks `cbam`, `eca`, `simam`, `ca` and placements `a`, `b`, `c` (for example `eca-a`).

Baseline, 50 epochs, seed 0:

```powershell
python -m underwater.train --variant baseline --seed 0 --epochs 50 --data underwater/dataset/brackish/dataset.yaml --project runs
```

Enhanced copy of Brackish for U1 (grey-world white balance + CLAHE on every split; skipped when its `dataset.yaml` exists), then the baseline on it:

```powershell
python -m underwater.enhance --source underwater/dataset/brackish/dataset.yaml --output underwater/dataset/brackish-enhanced
python -m underwater.train --variant baseline --label enhance-baseline --seed 0 --epochs 50 --data underwater/dataset/brackish-enhanced/dataset.yaml --project runs
```

Attention variant:

```powershell
python -m underwater.train --variant eca-a --seed 0 --epochs 50 --data underwater/dataset/brackish/dataset.yaml --project runs
```

One-epoch check that everything works (separate run name, so it never blocks a real run):

```powershell
python -m underwater.train --variant baseline --seed 0 --epochs 1 --label epoch1-check --data underwater/dataset/brackish/dataset.yaml --project runs
```

Final multi-seed runs (seeds 0, 1, 2), one after the other:

```powershell
foreach ($seed in 0,1,2) { python -m underwater.train --variant baseline --seed $seed --epochs 50 --data underwater/dataset/brackish/dataset.yaml --project runs }
```

Evaluate on the test split instead of `val`:

```powershell
python -m underwater.train --variant baseline --seed 0 --epochs 50 --eval-split test --data underwater/dataset/brackish/dataset.yaml --project runs
```

Write the model YAML files of every attention variant and exit:

```powershell
python -m underwater.train --write-configs
```

### Plan B: weather distillation (`weather/train.py`)

Modes: `student` (W0), `teacher` (W1), `lambda0`, `feat`, `cls`, `box`, `full`, `full-fg`, `full-both-heads`. A distilled student needs the teacher of the same fold.
Reported numbers come from `last.pt`, not `best.pt`.

Teacher, then plain student, then the full distillation student, on fold 0:

```powershell
python -m weather.train --mode teacher --fold 0 --seed 0 --epochs 100 --dataset weather/dataset/dawn --project runs
```

```powershell
python -m weather.train --mode student --fold 0 --seed 0 --epochs 100 --dataset weather/dataset/dawn --project runs
```

```powershell
python -m weather.train --mode full --fold 0 --seed 0 --epochs 100 --dataset weather/dataset/dawn --project runs
```

Sweep point with changed distillation weights (`--label` keeps sweep points apart in the results):

```powershell
python -m weather.train --mode full --fold 0 --seed 0 --epochs 100 --lambda-feat 4 --lambda-cls 1 --lambda-box 2 --temperature 2 --label full-sweep1 --dataset weather/dataset/dawn --project runs
```

Larger teacher (`s`, `m`, `l` or `x`; default `m`). A scale other than `m` is logged and named `teacher-<scale>`, so it never replaces
`teacher-fold<k>-seed0`, which the distilled students load:

```powershell
python -m weather.train --mode teacher --teacher-scale l --fold 0 --seed 0 --epochs 50 --dataset weather/dataset/dawn --project runs
```

Distil from that larger teacher: the same flag with a distillation mode loads `teacher-<scale>-fold<k>-seed0` and is logged as `distill-<mode>-teacher-<scale>`.
It stops when the teacher is missing or its `last.pt` is still a mid-training checkpoint:

```powershell
python -m weather.train --mode full --teacher-scale l --fold 0 --seed 0 --epochs 50 --dataset weather/dataset/dawn --project runs
```

#### Plan B on Colab, synced back through Google Drive for Desktop

`weather/weather_colab.ipynb` section 6b trains the larger teacher on Colab and writes the run folder, the results rows and the plots to
`MyDrive/FYP/yoloProjectResults/` (everything of this project on Drive stays inside the folder `FYP`; it clones the branch set in `repositoryBranch`, so push the code there first). On this PC Drive for Desktop shows that folder
as `H:\My Drive\FYP\yoloProjectResults` (the folder may be called `我的雲端硬碟` instead of `My Drive`; Drive for Desktop must be running). After the run, merge
the rows into `results/weather.csv` (duplicates are dropped; the Drive copy gets the merged rows too):

```powershell
.venv\Scripts\python.exe -c "from common.results import syncResultFiles; print(syncResultFiles('weather', r'H:\My Drive\FYP\yoloProjectResults\results'), 'rows')"
```

Copy the plots (only new files matter; delete extra re-run plots before committing):

```powershell
Copy-Item "H:\My Drive\FYP\yoloProjectResults\results\plots\weather\*" results\plots\weather\
```

Copy the run folder next to the local runs, for later distillation. Plan B weights are never committed (D8):

```powershell
Copy-Item -Recurse "H:\My Drive\FYP\yoloProjectResults\weather\teacher-l-fold0-seed0" runs\weather\
```

All five folds of one mode (resumable; finished runs are skipped):

```powershell
foreach ($fold in 0..4) { python -m weather.train --mode student --fold $fold --seed 0 --epochs 100 --dataset weather/dataset/dawn --project runs }
```

### Plan C: small objects (`smallobject/train.py`)

A variant is features joined by `+`: `baseline`, `p2`, one of `cbam|eca|simam|ca`, `dysample`, `wfusion`, `nwd`. VisDrone is the default data.

Baseline:

```powershell
python -m smallobject.train --variant baseline --seed 0 --epochs 50 --project runs
```

P2 head:

```powershell
python -m smallobject.train --variant p2 --seed 0 --epochs 50 --project runs
```

Everything combined:

```powershell
python -m smallobject.train --variant p2+eca+dysample+wfusion+nwd --seed 0 --epochs 50 --project runs
```

NWD with an explicit constant (pixels) and weight, instead of the constant computed from the training labels:

```powershell
python -m smallobject.train --variant nwd --nwd-constant 12.8 --nwd-weight 0.5 --seed 0 --epochs 50 --project runs
```

Larger input size (the run is named `<variant>@<size>`):

```powershell
python -m smallobject.train --variant baseline --imgsz 960 --batch 8 --seed 0 --epochs 50 --project runs
```

Write the model YAML of a variant and exit:

```powershell
python -m smallobject.train --variant p2+eca --write-config
```

### Plan D: CamoEdge (`camoedge/train.py`, plain PyTorch)

Experiments `E1` to `E5` (the E6 and E7 sweeps use `--edge-weight`, `--gating` and `--encoder`). Trains, evaluates on the test sets, appends results rows and saves the plot. A checkpoint is written every epoch and the same command resumes.
Like Plans A to C, the final weights are copied to `<project>/weights/camoedge-<variant>-seed<k>.pt` (weights in half precision and settings, without the
optimiser state, about 50 MB), for example `runs/weights/camoedge-E1-seed0.pt`; the full checkpoint stays in `runs/camoedge/<variant>-seed<k>/last.pt`. A `--subset`
trial makes no copy.

Quick local trial on 100 images (in its own project folder: a trial in `runs` would leave a two-epoch `E5-seed0` run that the real run then resumes from):

```powershell
python -m camoedge.train --experiment E5 --subset 100 --epochs 2 --dataset camoedge/dataset/camo --project runs/trial
```

E1, 30 epochs:

```powershell
python -m camoedge.train --experiment E1 --epochs 30 --dataset camoedge/dataset/camo --project runs
```

Full model, then with concatenation gating, an explicit edge-loss weight, or the ResNet-50 encoder (E6 and E7 sweeps):

```powershell
python -m camoedge.train --experiment E5 --epochs 30 --dataset camoedge/dataset/camo --project runs
```

```powershell
python -m camoedge.train --experiment E5 --gating concat --epochs 30 --dataset camoedge/dataset/camo --project runs
```

```powershell
python -m camoedge.train --experiment E5 --edge-weight 0.5 --epochs 30 --dataset camoedge/dataset/camo --project runs
```

```powershell
python -m camoedge.train --experiment E5 --encoder resnet50 --epochs 30 --dataset camoedge/dataset/camo --project runs
```

Train only, evaluate later (the plot then shows the loss curves only):

```powershell
python -m camoedge.train --experiment E1 --epochs 30 --skip-evaluation --dataset camoedge/dataset/camo --project runs
```

## Results and plots

Every training command saves a detailed Matplotlib figure to `results/plots/<task>/<task>_<run>_<plot kind>_<YYYY-MM-DD_HH-MM-SS>.png`, for example
`results/plots/underwater/underwater_baseline-seed0_training-results_2026-10-18_01-55-03.png`. This folder is tracked by git (it is not ignored), so nothing has to be copied
by hand before a commit. For a detection run (Plans A, B and C) Ultralytics' normalised confusion matrix is copied next to it as `..._confusion-matrix-normalised_...png`.
The plot shows box, class and other losses (training solid, validation dashed), validation mAP with the best epoch marked, precision and recall, the learning rate, per-class
scores (or COCO AP by object size for Plan C), and a text summary of the run. Plan B also saves `..._by-weather_...png`; Plan D shows test-set scores, MAE and per-super-class
scores. A plotting problem prints a warning and never stops a run. Every re-run or redraw adds a new file with a new date and time: delete the older ones you do not want
to commit. On Colab the folder is inside the cloned repository, so copy `results/plots/` to Drive before the session ends, as for `results/*.csv`.

Redraw the plot of a finished detection run (training curves from its `results.csv`; per-class bars need the evaluation, which runs inside the training command):

```powershell
python -m common.plotResults --task underwater --run runs/underwater/baseline-seed0
```

Redraw the plot of a CamoEdge run:

```powershell
python -m common.plotResults --task camoedge --checkpoint runs/camoedge/E1-seed0/last.pt
```

Save the PNG somewhere else instead of `results/plots/<task>/`:

```powershell
python -m common.plotResults --task underwater --run runs/underwater/baseline-seed0 --output plots
```

Summary table of all results (mean ± std over seeds) as markdown:

```powershell
python -m common.summariseResults
```

```powershell
python -m common.summariseResults --folder results --out results/summary.md
```

Show a results file in the terminal:

```powershell
Get-Content results/underwater.csv
```

## Evaluate, speed and export

Speed protocol (the only source of speed numbers; NMS-free `end2end` mode by default):

```powershell
python -m common.benchmark --weights runs/weights/underwater-baseline-seed0.pt --mode end2end
```

```powershell
python -m common.benchmark --weights runs/weights/underwater-baseline-seed0.pt --mode nms --image sample.jpg
```

Plan B, accuracy per weather type on a held-out fold:

```powershell
python -m weather.evalByWeather --weights runs/weather/student-fold0-seed0/weights/last.pt --dataset weather/dataset/dawn --fold 0
```

Plan B, INT8 export (works) and pruning (does not finish yet, see the header of `weather/prune.py`):

```powershell
python -m weather.quantise --weights runs/weather/student-fold0-seed0/weights/last.pt --data weather/dataset/dawn/dawn-fold0.yaml
```

```powershell
python -m weather.prune --weights runs/weather/student-fold0-seed0/weights/last.pt --output pruned.pt --ratio 0.4
```

Plan C, COCO-style AP by object size, and the objects-per-image statistics of VisDrone:

```powershell
python -m smallobject.evalCoco --weights runs/smallobject/baseline-seed0/weights/best.pt --data VisDrone.yaml --split val
```

```powershell
python -m smallobject.evalCoco --weights runs/smallobject/baseline-seed0/weights/best.pt --data VisDrone.yaml --stats-only
```

Plan D, evaluate a checkpoint on the test sets (appends rows and saves the plot; `--no-log` only prints):

```powershell
python -m camoedge.evaluate --checkpoint runs/camoedge/E1-seed0/last.pt --dataset camoedge/dataset/camo
```

```powershell
python -m camoedge.evaluate --checkpoint runs/camoedge/E1-seed0/last.pt --dataset camoedge/dataset/camo --no-log
```

Validate any Ultralytics weights with the Ultralytics command line (accuracy on the same NMS-free head as the protocol):

```powershell
yolo val model=runs/underwater/baseline-seed0/weights/best.pt data=underwater/dataset/brackish/dataset.yaml imgsz=640 nms=False
```

## Demo

Gradio app with one tab per task (opens at http://127.0.0.1:7860):

```powershell
python -m demo.app
```

```powershell
python -m demo.app --port 7861
```

Temporary public link (shares the app: do not use this while the repository and datasets are private):

```powershell
python -m demo.app --share
```

Live webcam demo:

```powershell
python demo/webcam.py
```

## Tests

Fast tests (default, about a minute):

```powershell
python -m pytest -q
```

Slow tests: real one-epoch training on `coco8`, weight downloads (several minutes):

```powershell
python -m pytest -m slow -q
```

One file, or the plotting and results tests only:

```powershell
python -m pytest tests/test_plotResults.py tests/test_results.py -q
```

## Troubleshooting

Run folder of the last training and its files:

```powershell
Get-ChildItem runs/underwater | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | Get-ChildItem -Recurse -Depth 1
```

Delete one trial run so its name can be used again (check the path first; this cannot be undone):

```powershell
Remove-Item -Recurse -Force runs/underwater/epoch1-check-seed0
```

The log line "Transferred N/M items from pretrained weights" must not collapse after inserting a layer; read it at the start of every attention or P2 run.

Dataloader hangs or is slow on Windows:

```powershell
python -m underwater.train --variant baseline --seed 0 --epochs 1 --label trial --workers 0 --data underwater/dataset/brackish/dataset.yaml --project runs
```

CUDA out of memory:

```powershell
python -m underwater.train --variant baseline --seed 0 --epochs 1 --label trial --batch 8 --data underwater/dataset/brackish/dataset.yaml --project runs
```
