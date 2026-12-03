# BoneScan research evaluation
Partition: calibration
Completed: 602 / 602
Failures: 0
Manifest: `8b9823505dab88bfd88d1c9958e86643e0da80fc83996d2cd4b3dacec6f2c1a7`

## Classification
- sensitivity: 0.8785
- specificity: 0.2061
- precision: 0.1930
- npv: 0.8870
- f1: 0.3165
- roc_auc: 0.5161
- average_precision: 0.1916
- brier_score: 0.5736
- ece_10bin: 0.6032

## Segmentation
{
  "annotated_completed_positives": 107,
  "mean_dice": 0.4792661169658542,
  "mean_iou": 0.37260968720774545,
  "missed_fractures_count_as_empty_masks": true,
  "normal_images_with_masks": 128,
  "normal_images": 495,
  "normal_false_mask_rate": 0.2585858585858586
}

## Limitations
- Project holdout; upstream pretrained overlap and patient-level independence unverified.
- Classification metrics describe completed cases; failures are explicitly reported and block promotion.
- Legacy scores are uncalibrated unless the recorded model bundle contains a fitted calibrator.