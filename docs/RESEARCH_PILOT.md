# BoneScan local research pilot

This delivery is for one operator on localhost. Neural weights are unchanged. The active calibrated candidate is experimental: historical segmentation-training overlap, unknown patient independence, and unknown upstream overlap prevent independent clinical validation claims.

## Start and diagnose

Double-click `START_BONESCAN.bat`. It checks Python, starts Docker Desktop in the background if needed, waits for its Linux engine, starts/reuses Orthanc, checks authenticated DICOMweb readiness, then starts/reuses BoneScan and opens http://127.0.0.1:8000. Docker Desktop must already be installed. Existing PACS credentials and data are preserved; missing configuration is generated only when neither configuration file exists. A Docker/PACS failure stops startup before GPU models are loaded. The delivered conda-forge Python 3.10 environment uses `.venv/python.exe`; a standard Python virtual environment uses `.venv/Scripts/python.exe`. Both layouts are supported.

The startup window shows progress and actionable failures. First use can take longer while Docker downloads the pinned Orthanc image. Ctrl+C stops a backend started by that window; Orthanc remains running. Closing a second launcher does not stop a reused backend. For a PACS-only diagnostic without GPU use, run `.venv/python.exe -s start_workstation.py --pacs-only`.

If Docker Desktop was manually paused, resume it in its dashboard or whale menu first. The launcher detects this state and explains it; it preserves a manual pause rather than silently restarting Docker.

For a new installation, install Python 3.10 and run `./setup_environment.ps1 -Device cuda` (or `cpu`). It installs the appropriate PyTorch wheels and the recorded Windows dependency lock. The original `venv` remains preserved. During this repair the replacement interpreter was downloaded, existing pinned dependencies were recovered from the original environment after a stalled large download, and new DICOM dependencies were installed separately. A completely clean network installation has not been exercised end to end.

Run `.venv/python.exe -s preflight.py` to inspect Python, packages, model fingerprints, CUDA providers, codecs, disk space, port use, and Docker. Run `.venv/python.exe -s -m pip check` for dependency consistency. Preflight Docker failures caused by restricted named-pipe access must be distinguished from an unavailable daemon.

## Local PACS

Run `.venv/python.exe -s setup_pacs.py` once, then `docker compose -f infra/compose.yaml up -d`. Docker Desktop must be running. Configuration is already generated on this workspace. Existing configuration is never silently overwritten. Generated credentials are in `.env` and `infra/orthanc.json`, excluded from source control and never sent to the browser.

Orthanc 1.12.6 exposes authenticated HTTP/DICOMweb at localhost:8042 and DICOM AET `BONESCAN` at localhost:4242. Its volume persists across restarts. `docker compose -f infra/compose.yaml stop` preserves it; do not remove the volume to stop the PACS.

The browser's PACS studies control navigates studies, series, and individual instances. Each instance receives its own assessment. Connections use server-side configuration only. DICOM SEG/SR export is an explicit action and also saves the local research record. Failed sends can be retried with the same derived SOP Instance UIDs. Successful storage is checked for per-instance acknowledgments.

SEG contains only genuine neural polygons in source-image coordinates. Missing geometry can make SEG unavailable; the response explains this and permits SR-only export. Detector boxes and attention maps never become segmentation. SR is unverified and references the original instance. Validate interoperability with each new source system before relying on its derived-object display.

## Viewing and records

The viewer's Center/Width controls process the original DICOM pixels with modality transforms and the source VOI function. They do not rerun inference or change the decision. Contrast preset remains a display adjustment. Original bytes are retained separately from model images and lossless PNG previews.

Only single-frame monochrome CR/DX images are accepted. CT/MR, color, and multiframe inputs are rejected. Codec availability is reported at preflight:

| Encoding | Verification |
|---|---|
| Uncompressed little endian | Synthetic DX render, window, SR and SEG tests |
| RLE | Synthetic compressed DX round trip |
| JPEG lossless | Bundled public pydicom RGB reference decoded; color input itself remains unsupported |
| JPEG 2000 lossless | Bundled public pydicom reference decoded |

These checks establish decoder functionality, not coverage of every scanner/vendor combination.

Unsaved uploads are temporary local records with a one-hour lifetime and a maximum of 20 recent records, cleaned on startup and subsequent record/list operations. Save research record makes the record persistent. SQLite schema version 1 stores metadata/results; sources and images live in opaque artifact directories. Deleting a local record leaves Orthanc untouched. Browser storage contains no images or findings. Back up the whole `runtime` directory together while the workstation is stopped to preserve record/artifact consistency.

## APIs and compatibility

Existing health/readiness, sample, multipart and base64 analysis routes remain. Responses add `record_id`, `score_meaning`, `assessment_confidence`, `segmentation_status`, decision/localization components, and queue timing. `fracture_probability` and `overall_confidence` remain compatibility fields; consumers must inspect calibration status and score meaning.

New routes are `/api/history`, `/api/records/{id}`, `/api/records/{id}/save`, `/api/records/{id}/preview?center=...&width=...`, `/api/records/{id}/export`, and DELETE `/api/records/{id}`. PACS status/search and study/series/instance routes live under `/api/pacs`. Sources and PACS credentials have no public download endpoint.

## Evaluation and rollback

Current evidence is in `evaluation/pilot_verified_model_val_20261112`, `pilot_verified_calibration_20261112`, `pilot_frozen_candidate_20261112`, and `pilot_frozen_test_20261112`. Earlier `pilot_model_val_20261112` and `pilot_calibration_20261112` runs had the optional segmenter unavailable because its settings directory was outside the workspace; they are retained as exploratory failure records.

Calibration selected segmenter-only decision scoring; other models still supply recorded localization and comparison outputs. The candidate was frozen before the single 602-case test evaluation. No test tuning was performed. The test is now consumed for this candidate; do not repeatedly use it to select new candidates.

`training.calibration promote` blocks independent promotion with unresolved provenance. `activate-experimental` is a separate explicit research command checking code and weight fingerprints. Never reinterpret experimental activation as clinical approval.

To restore the original baseline: stop BoneScan, move `backend/models/active_bundle.json` to an archival filename outside that active path, and restart. To restore the experimental candidate, move the archived JSON back and restart. No weights need replacement. The baseline selection and candidate restoration were tested; results are in `evaluation/pilot_rollback_check.json`.

For local checks, run `python -s -m pytest tests -q` using the environment interpreter. Set `BONESCAN_RUN_GPU_TESTS=1` and `BONESCAN_RUN_PACS_TESTS=1` to include actual-model and live-Orthanc checks. Notebook runner tests use mock training and do not retrain active models. Browser acceptance uses `node tests/browser_pilot.cjs` after installing Playwright into `runtime/browser` and starting the real server; it uses installed Edge. Full hospital interoperability, shared access, external validation, and clinical release remain outside this pilot.
