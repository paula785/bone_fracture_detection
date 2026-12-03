# BoneScan research evaluation
Partition: calibration
Completed: 602 / 602
Failures: 0
Manifest: `8b9823505dab88bfd88d1c9958e86643e0da80fc83996d2cd4b3dacec6f2c1a7`

## Classification
- sensitivity: 0.8411
- specificity: 0.2101
- precision: 0.1871
- npv: 0.8595
- f1: 0.3061
- roc_auc: 0.5121
- average_precision: 0.1909
- brier_score: 0.5754
- ece_10bin: 0.6064

## Segmentation
{
  "annotated_completed_positives": 107,
  "mean_dice": 0.0,
  "mean_iou": 0.0,
  "missed_fractures_count_as_empty_masks": true,
  "normal_images_with_masks": 0,
  "normal_images": 495,
  "normal_false_mask_rate": 0.0
}

## Limitations
- Project holdout; upstream pretrained overlap and patient-level independence unverified.
- Classification metrics describe completed cases; failures are explicitly reported and block promotion.
- Legacy scores are uncalibrated unless the recorded model bundle contains a fitted calibrator.