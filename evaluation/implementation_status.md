# BoneScan implementation status - 2026-10-21

## Current decision

Retain the existing SigLIP, YOLO11 and FracAtlas YOLOv8s model weights. No training, calibration fitting or model activation was run after the user's request to stop training for today. Active bundle remains `legacy-uncalibrated`. Exact before/after weight hashes are recorded in `active_weights_locked.json` and match.

## Delivered local changes

- Completed the native HTML/CSS/JavaScript workstation: accessible sample selection, central viewer, individual model scores, visible evidence, local overlay filtering, native report/shortcut dialogs and collapsed experimental morphology.
- Retained samples on tablet and phone as a horizontal browser. Phone analysis follows the viewer without horizontal overflow.
- New/rejected studies clear preceding findings, masks, scores and reports. In-flight submission is disabled; asynchronous image/attention loads are checked against the active study generation.
- Required model errors return unavailable rather than normal findings. Model startup, inference and shutdown use one worker, with two additional queue slots.
- Standardized input, unsupported-format, busy, unavailable and timeout error responses. Added strict base64 header validation and spatial blank-image rejection.
- Kept raw neural predictions separate from merged display regions. Mask AP no longer borrows detector confidence scores. Evaluation records annotation exclusions and computes each pair's mask IoU once.
- Disabled inference-time automatic package installation and restricted classifier loading to local files. Upload decoding uses the original Pillow decoder so a model library's HEIF fallback cannot install packages on malformed input.
- Reports contain available evidence and clearly identify uncalibrated scores. Unvalidated geometry is excluded.
- Pinned verified local runtime/development dependencies, retained the Windows launcher and removed broad process-killing cleanup.
- Replaced the README's unsupported performance/compliance wording with measured exploratory results and known leakage limitations.

## Verification completed

| Check | Result |
|---|---|
| CPU launcher, API, failure, preprocessing, ownership, grouping and metric tests | 32 passed |
| Real GPU inference, shutdown and reload | 1 passed (existing weights, NVIDIA T1200) |
| Dependency consistency | `pip check`: no broken requirements |
| Real GPU request admission | 4 simultaneous requests: 3 successful, 1 HTTP 429 busy |
| Malformed and blank uploads on the real GPU API | Both HTTP 400 |
| Browser sample analysis | Passed with actual existing models |
| Overlay slider | Changes visible regions; assessment and request count unchanged |
| Invalid file after successful analysis | Old findings cleared; scores reset; report/export disabled |
| Viewing controls | Original/overlay/attention, brightness, inversion, contrast, fit, wheel zoom and drag pan exercised |
| Keyboard/dialogs | I/R viewer shortcuts, slider keyboard access, native dialog focus and Escape dismissal exercised |
| Report copying | Browser reported successful copy; clipboard API readback was not reliable in automation |
| PNG export | Downloaded PNG found and decoded successfully; 908 x 735 pixels |
| Responsive layout | 1440, 820 and 390 pixel viewport overrides checked; samples accessible, phone inspector stacked, no horizontal overflow |
| Browser console | No error entries during the verified flow |

`api_gpu_checks.json` records individual request timing separately from model, preprocessing, rendering and pipeline timings. Browser screenshots and exported PNG are under `ui_checks/`. The synthetic fixture server has been stopped; the real application uses port 8000.

## Remaining verification and deferred work

- Native system print-dialog output and a separate held-Space visual comparison capture remain manual verification items. They are not reported as passing.
- Remote Colab GPU execution, Google Drive persistence/resume, the two full training runs and return-bundle compatibility on an actual Colab runtime remain unverified and deferred.
- Grouped calibration comparison, frozen final-test evaluation and promotion remain deferred. No test partition inference was run during this continuation.
- The existing model configuration fails the 70% specificity target in its exploratory model-validation run. Its 91.7% sensitivity / 28.2% specificity are not an independent clinical result: prior segmentation training used old splits with confirmed leakage.
- Patient-level independence and upstream pretrained overlap remain unverified. Broader bone-disease classification is outside this fracture project.

No production/clinical release is claimed. The corrected data package and training notebook are prepared for later work, while the current workstation continues using the original model files.

## Launcher and cached-asset correction

A second launch previously loaded all GPU models before failing to bind port 8000. The launcher now reserves the socket before importing Uvicorn/models, reuses a matching running workspace, and refuses to reuse another application/workspace. Model startup receives the already-reserved socket, closing the competing-launch race.

The server now supplies content-versioned CSS/JavaScript links, a UI build header/meta tag, and no-store headers for UI/API responses. The launcher opens a versioned document URL to bypass HTML previously cached under the unversioned home page. Batch-file completion messages distinguish a reused instance from a stopped server.

32 targeted CPU tests passed, including real Windows duplicate-bind rejection and asset-cache regression checks. Live restart/reuse verification is recorded in `launcher_verification.json`. No weights or training settings changed.
