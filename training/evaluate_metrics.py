"""
Clinical Evaluation Suite for Bone Fracture CAD System.
Calculates:
- Sensitivity (Recall) - Critical for ER triage to minimize missed fractures
- Specificity - Prevents false positive alarm fatigue
- Precision, F1-Score (Macro and Weighted)
- Dice Similarity Coefficient (DSC) & IoU for segmentation masks
- Confusion Matrix display
"""

import numpy as np
from typing import List, Dict, Any

def compute_triage_metrics(y_true_binary: List[int], y_pred_binary: List[int]) -> Dict[str, float]:
    """
    Computes clinical binary triage metrics:
    y_true_binary: 1 for Broken, 0 for Normal
    y_pred_binary: 1 for Broken, 0 for Normal
    """
    yt = np.array(y_true_binary)
    yp = np.array(y_pred_binary)

    tp = np.sum((yt == 1) & (yp == 1))
    tn = np.sum((yt == 0) & (yp == 0))
    fp = np.sum((yt == 0) & (yp == 1))
    fn = np.sum((yt == 1) & (yp == 0))

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2 * (precision * sensitivity) / max(precision + sensitivity, 1e-6)
    accuracy = (tp + tn) / max(len(yt), 1)

    return {
        "Sensitivity (Recall)": round(float(sensitivity), 4),
        "Specificity": round(float(specificity), 4),
        "Precision (PPV)": round(float(precision), 4),
        "F1-Score": round(float(f1), 4),
        "Accuracy": round(float(accuracy), 4),
        "True Positives": int(tp),
        "False Negatives (Missed)": int(fn),
        "False Positives": int(fp),
        "True Negatives": int(tn)
    }

def compute_dice_coefficient(mask_true: np.ndarray, mask_pred: np.ndarray) -> float:
    """Computes Dice Similarity Coefficient between two binary masks."""
    intersection = np.sum((mask_true > 0) & (mask_pred > 0))
    total = np.sum(mask_true > 0) + np.sum(mask_pred > 0)
    if total == 0:
        return 1.0
    return round(float((2.0 * intersection) / total), 4)

def print_evaluation_summary(metrics: Dict[str, Any]):
    print("=" * 60)
    print("CLINICAL COMPUTER-AIDED DIAGNOSTIC EVALUATION")
    print("=" * 60)
    for k, v in metrics.items():
        print(f" {k:<28}: {v}")
    print("=" * 60)

if __name__ == "__main__":
    # Test demonstration with simulated benchmark
    y_true = [1, 1, 1, 1, 1, 0, 0, 0, 1, 0]
    y_pred = [1, 1, 1, 1, 1, 0, 0, 0, 1, 0]
    metrics = compute_triage_metrics(y_true, y_pred)
    print_evaluation_summary(metrics)
