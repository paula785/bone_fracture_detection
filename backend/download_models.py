"""
Automated Resilient Downloader for Bone Fracture AI Models:
1. Jesteban247/yolo11-fracture-onnx (best.onnx) -> ~10.6 MB
2. prithivMLmods/Bone-Fracture-Detection (SigLIP2 Triage) -> ~371.5 MB
3. Ultralytics YOLOv8s-seg (yolov8s-seg.pt) -> ~23.9 MB
"""

import sys
import time
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

def download_file_with_resume(url: str, dest_path: Path, desc: str, expected_min_bytes: int = 1000):
    if dest_path.exists() and dest_path.stat().st_size >= expected_min_bytes:
        size_mb = dest_path.stat().st_size / (1024 * 1024)
        print(f"[OK] {desc} already exists ({size_mb:.2f} MB): {dest_path.name}")
        return True

    temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    existing_size = temp_path.stat().st_size if temp_path.exists() else 0

    headers = {"User-Agent": "Mozilla/5.0"}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"
        print(f"[RESUME] Resuming {desc} from {existing_size / (1024*1024):.2f} MB...")
    else:
        print(f"[DOWNLOAD] Starting download of {desc}...")

    max_retries = 5
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=30, allow_redirects=True) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP Error {resp.status_code}")

                total_size = int(resp.headers.get("content-length", 0)) + existing_size
                mode = "ab" if existing_size > 0 and resp.status_code == 206 else "wb"
                if mode == "wb":
                    existing_size = 0

                downloaded = existing_size
                start_time = time.time()
                last_print = 0

                with open(temp_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            now = time.time()
                            if now - last_print > 0.5:
                                pct = (downloaded / total_size * 100) if total_size > 0 else 0
                                speed_mb = (downloaded - existing_size) / (1024 * 1024 * max(now - start_time, 0.001))
                                sys.stdout.write(f"\r  [{pct:5.1f}%] {downloaded/(1024*1024):6.2f} MB / {total_size/(1024*1024):6.2f} MB ({speed_mb:4.2f} MB/s)")
                                sys.stdout.flush()
                                last_print = now

                sys.stdout.write(f"\r  [100.0%] {downloaded/(1024*1024):6.2f} MB / {downloaded/(1024*1024):6.2f} MB (Complete)\n")
                sys.stdout.flush()

            temp_path.replace(dest_path)
            print(f"[SUCCESS] Saved to {dest_path.name}")
            return True

        except Exception as e:
            print(f"\n[RETRY] Attempt {attempt}/{max_retries} failed: {e}. Retrying in 3s...")
            time.sleep(3)
            if temp_path.exists():
                existing_size = temp_path.stat().st_size
                headers["Range"] = f"bytes={existing_size}-"

    print(f"[FAIL] Could not complete download of {desc}")
    return False

def download_all():
    print("=" * 65)
    print("DOWNLOAD OPEN-SOURCE BONE FRACTURE MODELS")
    print(f"Target directory: {WEIGHTS_DIR}")
    print("=" * 65)

    # 1. Jesteban247/yolo11-fracture-onnx
    print("\n1. Jesteban247/yolo11-fracture-onnx (Detection Model)")
    download_file_with_resume(
        "https://huggingface.co/Jesteban247/yolo11-fracture-onnx/resolve/main/best.onnx",
        WEIGHTS_DIR / "yolo11_fracture.onnx",
        "YOLO11 Fracture Detection ONNX",
        expected_min_bytes=10_000_000
    )

    # 2. Ultralytics YOLOv8s-seg
    print("\n2. Ultralytics YOLOv8s-seg (Segmentation Model)")
    download_file_with_resume(
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-seg.pt",
        WEIGHTS_DIR / "yolov8s-seg.pt",
        "YOLOv8s-seg Weights",
        expected_min_bytes=20_000_000
    )

    # 3. prithivMLmods/Bone-Fracture-Detection
    print("\n3. prithivMLmods/Bone-Fracture-Detection (Binary Triage)")
    siglip_dir = WEIGHTS_DIR / "siglip_fracture"
    siglip_dir.mkdir(parents=True, exist_ok=True)

    download_file_with_resume(
        "https://huggingface.co/prithivMLmods/Bone-Fracture-Detection/raw/main/config.json",
        siglip_dir / "config.json",
        "SigLIP config.json",
        expected_min_bytes=500
    )
    download_file_with_resume(
        "https://huggingface.co/prithivMLmods/Bone-Fracture-Detection/raw/main/preprocessor_config.json",
        siglip_dir / "preprocessor_config.json",
        "SigLIP preprocessor_config.json",
        expected_min_bytes=200
    )
    download_file_with_resume(
        "https://huggingface.co/prithivMLmods/Bone-Fracture-Detection/resolve/main/model.safetensors",
        siglip_dir / "model.safetensors",
        "SigLIP model.safetensors",
        expected_min_bytes=350_000_000
    )

    print("\n" + "=" * 65)
    print("ALL MODELS DOWNLOAD VERIFICATION:")
    for item in WEIGHTS_DIR.rglob("*"):
        if item.is_file() and not item.name.endswith(".tmp"):
            print(f" - {item.relative_to(WEIGHTS_DIR)}: {item.stat().st_size / (1024*1024):.2f} MB")
    print("=" * 65)

if __name__ == "__main__":
    download_all()
