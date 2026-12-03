"""
BoneScan AI - 20-Sample Clinical Accuracy Benchmark Suite
Downloads 20 diverse, ground-truth clinical radiographs (10 Fractured, 10 Normal)
from 'umaradnaan/BoneFractureDataset' and evaluates the AI CAD system.
"""

import os
import sys
import time
import json
from pathlib import Path
import cv2
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent
BENCHMARK_DIR = PROJECT_ROOT / "evaluation" / "benchmark_20_dataset"
BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

# Add backend to sys.path
sys.path.insert(0, str(PROJECT_ROOT))
from backend.pipeline.inference_engine import BoneFractureInferenceEngine

def download_20_benchmark_samples():
    print("=" * 70)
    print("1. DOWNLOADING 20 AUTHENTIC CLINICAL RADIOGRAPHS FROM HUGGINGFACE")
    print("   Dataset: 'umaradnaan/BoneFractureDataset'")
    print("=" * 70)

    api = HfApi()
    repo_files = api.list_repo_files("umaradnaan/BoneFractureDataset", repo_type="dataset")

    # Filter for testing split
    fractured_files = [f for f in repo_files if "testing/fractured" in f and f.endswith((".jpg", ".png"))]
    not_fractured_files = [f for f in repo_files if "testing/not_fractured" in f and f.endswith((".jpg", ".png"))]

    print(f"   Available in repo: {len(fractured_files)} fractured, {len(not_fractured_files)} normal")

    # Pick 10 diverse samples from each category (spaced across the dataset)
    step_f = max(1, len(fractured_files) // 12)
    step_n = max(1, len(not_fractured_files) // 12)

    selected_fractured = [fractured_files[i * step_f] for i in range(10)]
    selected_normal = [not_fractured_files[i * step_n] for i in range(10)]

    manifest = []

    # Download Fractured Samples
    for idx, remote_path in enumerate(selected_fractured, start=1):
        target_name = f"fracture_{idx:02d}.jpg"
        target_path = BENCHMARK_DIR / target_name
        if not target_path.exists():
            print(f"   Downloading Fractured #{idx:02d}: {remote_path} ...")
            cached_file = hf_hub_download(
                repo_id="umaradnaan/BoneFractureDataset",
                filename=remote_path,
                repo_type="dataset"
            )
            # Copy to target path
            img = cv2.imread(cached_file)
            cv2.imwrite(str(target_path), img)
        manifest.append({
            "filename": target_name,
            "path": str(target_path),
            "ground_truth": True,
            "category": "Fractured"
        })

    # Download Normal Samples
    for idx, remote_path in enumerate(selected_normal, start=1):
        target_name = f"normal_{idx:02d}.jpg"
        target_path = BENCHMARK_DIR / target_name
        if not target_path.exists():
            print(f"   Downloading Normal #{idx:02d}: {remote_path} ...")
            cached_file = hf_hub_download(
                repo_id="umaradnaan/BoneFractureDataset",
                filename=remote_path,
                repo_type="dataset"
            )
            img = cv2.imread(cached_file)
            cv2.imwrite(str(target_path), img)
        manifest.append({
            "filename": target_name,
            "path": str(target_path),
            "ground_truth": False,
            "category": "Normal"
        })

    print(f"[OK] Downloaded all 20 clinical radiographs to: {BENCHMARK_DIR}\n")
    return manifest

def run_evaluation(manifest):
    print("=" * 70)
    print("2. EXECUTING DEEP LEARNING INFERENCE BENCHMARK ON 20 CLINICAL SAMPLES")
    print("=" * 70)

    # Initialize Engine
    engine = BoneFractureInferenceEngine(use_gpu=False)

    results = []
    tp = tn = fp = fn = 0
    total_latency = 0.0

    print(f"\n{'#':<3} | {'Filename':<16} | {'Ground Truth':<12} | {'Predicted':<12} | {'Conf':<7} | {'Type':<12} | {'Time':<8} | {'Status'}")
    print("-" * 88)

    for idx, item in enumerate(manifest, start=1):
        p = item["path"]
        expected = item["ground_truth"]
        fname = item["filename"]

        t0 = time.time()
        res = engine.predict(p, filename=fname)
        latency_ms = (time.time() - t0) * 1000.0
        total_latency += latency_ms

        pred_broken = res["is_broken"]
        conf = res["overall_confidence"]
        morph_type = res["fracture_type"]

        # Evaluate correctness
        is_correct = (pred_broken == expected)

        if expected and pred_broken:
            tp += 1
            status = "[PASS] TP"
        elif not expected and not pred_broken:
            tn += 1
            status = "[PASS] TN"
        elif not expected and pred_broken:
            fp += 1
            status = "[FAIL] FP"
        else:
            fn += 1
            status = "[FAIL] FN"

        exp_str = "Fractured" if expected else "Normal"
        pred_str = "Fractured" if pred_broken else "Normal"

        print(f"{idx:<3} | {fname:<16} | {exp_str:<12} | {pred_str:<12} | {conf*100:>5.1f}% | {morph_type:<12} | {latency_ms:>6.1f}ms | {status}")

        results.append({
            "index": idx,
            "filename": fname,
            "ground_truth": exp_str,
            "prediction": pred_str,
            "is_correct": is_correct,
            "confidence": round(conf, 3),
            "fracture_type": morph_type,
            "latency_ms": round(latency_ms, 1),
            "boxes_count": len(res.get("detections", []))
        })

    # Summary Metrics
    total = len(manifest)
    accuracy = (tp + tn) / total
    sensitivity = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * sensitivity / (precision + sensitivity)) if (precision + sensitivity) > 0 else 0.0
    avg_latency = total_latency / total

    print("=" * 70)
    print("3. BENCHMARK SUMMARY & PERFORMANCE METRICS")
    print("=" * 70)
    print(f"Total Evaluated Samples : {total} clinical radiographs")
    print(f"True Positives (TP)     : {tp:<2} (Fractures correctly detected)")
    print(f"True Negatives (TN)     : {tn:<2} (Normal bones correctly preserved)")
    print(f"False Positives (FP)    : {fp:<2} (Normal bones falsely flagged)")
    print(f"False Negatives (FN)    : {fn:<2} (Missed fractures)")
    print("-" * 50)
    print(f"Overall Accuracy        : {accuracy * 100:.1f}%")
    print(f"Sensitivity (Recall)    : {sensitivity * 100:.1f}%")
    print(f"Specificity             : {specificity * 100:.1f}%")
    print(f"Precision (PPV)         : {precision * 100:.1f}%")
    print(f"F1 Score                : {f1 * 100:.1f}%")
    print(f"Average System Latency  : {avg_latency:.1f} ms / study")
    print("=" * 70)

    # Save Results
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": total,
        "metrics": {
            "accuracy_pct": round(accuracy * 100, 2),
            "sensitivity_pct": round(sensitivity * 100, 2),
            "specificity_pct": round(specificity * 100, 2),
            "precision_pct": round(precision * 100, 2),
            "f1_score_pct": round(f1 * 100, 2),
            "avg_latency_ms": round(avg_latency, 1),
            "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn}
        },
        "individual_results": results
    }

    out_json = PROJECT_ROOT / "evaluation" / "benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Full benchmark metrics saved to: {out_json}")

if __name__ == "__main__":
    manifest = download_20_benchmark_samples()
    run_evaluation(manifest)
