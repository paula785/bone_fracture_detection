# BoneScan research evaluation
Partition: model_val
Completed: 402 / 402
Failures: 0
Manifest: `8b9823505dab88bfd88d1c9958e86643e0da80fc83996d2cd4b3dacec6f2c1a7`

## Classification
- sensitivity: 0.7917
- specificity: 0.2818
- precision: 0.1939
- npv: 0.8611
- f1: 0.3115
- roc_auc: 0.5367
- average_precision: 0.2177
- brier_score: 0.5202
- ece_10bin: 0.5545

## Segmentation
{
  "annotated_completed_positives": 72,
  "mean_dice": 0.0,
  "mean_iou": 0.0,
  "missed_fractures_count_as_empty_masks": true,
  "normal_images_with_masks": 0,
  "normal_images": 330,
  "normal_false_mask_rate": 0.0
}

## Limitations
- Project holdout; upstream pretrained overlap and patient-level independence unverified.
- Classification metrics describe completed cases; failures are explicitly reported and block promotion.
- Legacy scores are uncalibrated unless the recorded model bundle contains a fitted calibrator.