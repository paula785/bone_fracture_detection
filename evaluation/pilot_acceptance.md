# BoneScan research-pilot acceptance — 2026-11-12

## Delivered state

The local workstation and authenticated Orthanc are running at `http://127.0.0.1:8000` and `http://127.0.0.1:8042`. The active bundle is `candidate-98cd35453a8223ed1e4a`, explicitly `active_experimental`. All original neural weight fingerprints match `active_weights_locked.json`. No neural retraining was performed.

The implementation adds a replacement Python 3.10.22 environment, a portable Windows dependency lock, setup/preflight commands, model adapters and independent decision rules, validated bundle/assessment contracts, bounded uploads/rendering, request correlation and queue timing, source-pixel DICOM windowing, SQLite research history, PACS navigation, and explicit referenced SEG/SR exchange. Existing analysis interfaces remain available.

## Software verification

| Check | Observed result |
|---|---|
| Standard launcher/API/preprocessing/metrics/notebook/research contracts | 45 passed; live Orthanc test skipped by default |
| Opt-in actual-model and research/PACS tests | 9 passed, including GPU shutdown/reload and live Orthanc round trip |
| Dependency consistency | No broken requirements |
| Original neural weights | Every recorded SHA256 unchanged |
| CPU inference | Passed with the active calibrated candidate; 1.55 s inference on the checked sample |
| GPU readiness | SigLIP, YOLO11 and segmenter available on NVIDIA T1200; PyTorch and ONNX CUDA |
| Chunked upload limit | Rejected before downstream parser/application execution |
| DICOM | Uncompressed and RLE source rendering, real window changes, source references and geometry checks passed |
| Additional codecs | JPEG-lossless and JPEG 2000 reference pixel decoding passed |
| SEG | Independent pydicom readback matched expected 49 foreground pixels and source reference |
| SR | Independent readback verified source reference and UNVERIFIED status |
| Orthanc | Store/search/retrieve and derived-SR retrieve passed |
| Full live API workflow | PACS retrieval → actual inference → research export → retry passed; reused artifact identities |
| Browser | Sample analysis, save/reopen, PACS search, DICOM upload, unchanged assessment after windowing, rejected-upload clearing and 390-pixel layout passed; no JavaScript errors |
| Rollback | Legacy configuration selection and experimental restoration passed without replacing weights |
| Independent promotion | Correctly blocked by unresolved independence/overlap and segmentation provenance |

Browser screenshots are `pilot_desktop.png` and `pilot_mobile.png`. Machine-readable evidence includes `pilot_browser_checks.json`, `pilot_live_workflow.json`, `pilot_cpu_inference.json`, `pilot_preflight.json`, `pilot_rollback_check.json`, `pilot_promotion_check.json`, and `pilot_summary.json`.

## Model evaluation

The 4,017-image frozen manifest fingerprint matched and recorded duplicate groups did not cross partitions. Patient independence remains unknown. The corrected 402-case baseline run completed without failures and reproduced the earlier classification result: 66 TP, 93 TN, 237 FP, 6 FN; sensitivity 91.7%, specificity 28.2%, ROC-AUC 0.548, Brier 0.5157. Updated detection/mask AP, subgroup metrics, overlap, exclusions, failure coverage, grouped confidence intervals and component timings are in `pilot_verified_model_val_20261112`.

Grouped five-fold calibration used only the 602 calibration cases. Segmenter-only scoring won the fixed comparison: sensitivity 90.65%, specificity 70.10%, Brier 0.0738. The candidate's neural weights, calibration parameters, threshold, preprocessing ID and code fingerprint were frozen before test evaluation. Other models remain available for localization/comparison; they do not enter this candidate's decision formula.

The single frozen 602-case test run completed without failures:

| Metric | Result |
|---|---:|
| TP / TN / FP / FN | 105 / 355 / 140 / 2 |
| Sensitivity | 98.13% |
| Specificity | 71.72% |
| Precision | 42.86% |
| ROC-AUC | 0.9484 |
| Brier score | 0.0668 |
| Same-weight legacy ensemble Brier on these test cases | 0.5716 |
| Median model inference / p95 | 192.8 / 418.4 ms |
| Median CLI pipeline / p95 | 209.2 / 827.5 ms |
| Cold startup in that run | 5.89 s |

These CLI measurements exclude visualization and HTTP transport. The checked live API request separately recorded 1.34 s total latency, 1.23 s component inference, 12.8 ms rendering and 0.11 ms queue delay. Timing varies with image size and concurrent workloads; it is not a service-level guarantee.

The candidate meets the numeric research targets. **The test is not an independent validation:** existing segmentation weights can overlap the corrected test partition because they were trained on old splits. No clinical efficacy claim follows from these results. The frozen test was not used for threshold tuning and should not become a recurring model-selection benchmark.

## Limits and remaining external verification

- A completely clean network installation was not completed: the large fresh dependency download stalled. The replacement interpreter was downloaded, verified existing packages were recovered locally, new DICOM packages were installed, and the resulting environment passed consistency, CPU, GPU, integration and browser checks. The dependency lock has no machine-local file references.
- Native scanner/vendor DICOM compatibility and derived-object display outside local Orthanc remain unverified. Codec tests do not constitute a vendor conformance statement. The full live model fixture produced no mask and correctly exported SR only; SEG pixel correctness was verified separately with a synthetic neural-mask fixture.
- Full external IOD conformance certification, hospital PACS integration, independent patient-level data, clinical validation, shared-user security, and clinical deployment are outside this local research pilot.
- Experimental fracture morphology remains unvalidated and excluded from standard reports.
- Early `pilot_model_val_20261112` and `pilot_calibration_20261112` attempts lacked segmentation due to its external settings directory. They remain preserved failure/exploratory records and are superseded by the explicitly verified runs.

Setup, retention, API additions, PACS configuration, test commands and rollback are documented in `docs/RESEARCH_PILOT.md`.
