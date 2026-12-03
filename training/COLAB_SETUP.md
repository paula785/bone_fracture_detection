# BoneScan training in Google Colab

The recommended starting point is the self-contained
`BoneScan_Colab_Training_v2.ipynb` in this folder. Upload that single file
to https://colab.research.google.com/ using **File > Upload notebook**. A separate
ZIP upload and a VS Code connection are unnecessary.

## First run

1. Choose **Runtime > Change runtime type > GPU**, connect, and run the GPU diagnostic.
2. Run dependency setup and restore the embedded code. If installation requests
   a session restart, restart and rerun setup before proceeding.
3. Mount Google Drive through its authorization prompt. The notebook writes to
   `My Drive/BoneScan/runs/fracatlas_v2_run_02`. Keep the run ID unchanged to resume.
4. Run the interrupted smoke test and its resume cell. It trains on 32 training
   and 16 model-validation images, persists epoch 1, then continues to epoch 2.
5. After the smoke test passes, set `RUN_FULL_TRAINING = True` and run full training.
   Budget: seeds 42 and 43; 640 pixels; at most 30 epochs per seed; patience 8;
   batch 16 with one fresh retry at 8 after an out-of-memory error.
6. Download the final `training_result.zip`. Full-training results and checkpoints
   also remain in Drive. The smoke export is a workflow check only.

The notebook includes the shared preparation/training package and audited
manifest. It downloads source images and generic COCO pretrained YOLOv8s-seg
weights, verifies source hashes, and records versions and checkpoint hashes.
Training uses training/model-validation partitions only; calibration and test
results do not select the checkpoint.

## Resume after a disconnect

Reconnect to a GPU, rerun dependency/code setup, remount Drive, and keep the same
run ID. Rerun the smoke resume cell or the full-training cell. Completed seeds
are skipped; unfinished seeds resume from the persistent `last.pt` checkpoint.
Do not remove the Drive run directory. New configuration requires a new run ID.

Free Colab GPU allocation and session duration vary. This chat's local terminal
does not become the Colab terminal. Google authentication and allocation require
your interaction. Remote Colab GPU training and persistent Drive resume have
**not yet been verified for this project**. Local verification is recorded under
`training/local_checks/`; it must not be presented as a successful Colab run.

Version 2 saves persistent checkpoints from `on_model_save`. The original
`on_fit_epoch_end` callback also ran during final validation after optimizer
stripping, overwriting the persistent checkpoint and breaking resume. Do not
resume a damaged version-1 `last.pt`; the new default run ID preserves the old
folder and starts a separate run. The encoded setup is now collapsed into a
Colab form rather than shown as a huge block of text.

## Return a candidate to the local project

Run from the project root:

```powershell
.\venv\Scripts\python.exe -m training.import_result --archive "PATH_TO_TRAINING_RESULT.zip"
```

This checks the returned manifest, checkpoint fingerprint and model structure,
then stages the candidate under `backend/models/staging/`. It preserves existing
weights. Treat `.pt` files as executable model artifacts: import only the export
from your own run.

Substitute the printed staging directory below. Use fresh output directories
for each immutable evaluation/calibration result:

```powershell
.\venv\Scripts\python.exe -m training.evaluation --source datasets/FracAtlas/FracAtlas --weights backend/models/staging/candidate-HASH/weights --partition calibration --output evaluation/candidate_calibration
.\venv\Scripts\python.exe -m training.calibration fit --cache evaluation/candidate_calibration/predictions.json --output evaluation/candidate_frozen
.\venv\Scripts\python.exe -m training.evaluation --source datasets/FracAtlas/FracAtlas --bundle evaluation/candidate_frozen/bundle.json --partition test --allow-test --output evaluation/candidate_test
.\venv\Scripts\python.exe -m training.calibration promote --bundle evaluation/candidate_frozen/bundle.json --report evaluation/candidate_test/results.json
```

Freeze the candidate before opening the test partition. Promotion requires
complete matching evaluations, at least 90% sensitivity and 70% specificity,
and improved Brier score over the legacy fusion using the same components.
Failed targets leave the candidate experimental. The current legacy evaluation
does not qualify for promotion; patient identity and upstream model overlap
remain unverified.

## Optional: Microsoft VS Code

The installed official Google Colab extension can run this notebook on a remote
kernel after Google sign-in and GPU selection. Opening the notebook in VS Code
does not itself allocate a GPU. On this machine, use Microsoft VS Code explicitly
because the shell's `code` command resolves to Cursor:

```powershell
& "$env:LOCALAPPDATA\Programs\Microsoft VS Code\bin\code.cmd" --reuse-window ".\training\BoneScan_Colab_Training_v2.ipynb"
```

## Rebuild the notebook locally

```powershell
.\venv\Scripts\python.exe -m training.generate_notebook
```

This rebuilds the embedded package and its SHA256. Re-upload the rebuilt notebook
after any training-code changes; an already uploaded notebook retains its own
embedded version.
