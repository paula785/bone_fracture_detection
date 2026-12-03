# BoneScan research evaluation
Partition: test
Completed: 602 / 602
Failures: 0
Manifest: `8b9823505dab88bfd88d1c9958e86643e0da80fc83996d2cd4b3dacec6f2c1a7`

## Classification
- sensitivity: 0.9813
- specificity: 0.7172
- precision: 0.4286
- npv: 0.9944
- f1: 0.5966
- roc_auc: 0.9484
- average_precision: 0.8338
- brier_score: 0.0668
- ece_10bin: 0.0352

## Segmentation
{
  "annotated_completed_positives": 107,
  "mean_dice": 0.5928593220407057,
  "mean_iou": 0.47191555552786546,
  "missed_fractures_count_as_empty_masks": true,
  "normal_images_with_masks": 115,
  "normal_images": 495,
  "normal_false_mask_rate": 0.23232323232323232
}

## Limitations
- Project holdout; upstream pretrained overlap and patient-level independence unverified.
- Classification metrics describe completed cases; failures are explicitly reported and block promotion.
- Legacy scores are uncalibrated unless the recorded model bundle contains a fitted calibrator.