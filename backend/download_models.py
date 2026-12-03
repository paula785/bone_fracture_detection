"""
Automated Resilient Downloader & SHA-256 Verifier for BoneScan AI Models:
1. Jesteban247/yolo11-fracture-onnx (yolo11_fracture.onnx) -> ~10.1 MB
2. Ultralytics YOLOv8s-seg base weights (yolov8s-seg.pt) -> ~22.8 MB
3. prithivMLmods/Bone-Fracture-Detection (SigLIP2 Triage) -> ~354.4 MB
4. BoneScan FracAtlas YOLOv8s-seg segmenter (fracatlas_yolov8s_seg.pt via Git LFS media URL) -> ~22.7 MB
"""

import hashlib
import sys
import time
from pathlib import Path
from typing import Optional
import requests

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def verify_sha256(file_path: Path, expected_sha256: Optional[str]) -> bool:
    if not expected_sha256:
        return True
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected_sha256:
        print(f"[FAIL] SHA-256 mismatch for {file_path.name}: expected {expected_sha256}, got {actual}")
        return False
    return True


def download_file_with_resume(
    url: str,
    dest_path: Path,
    desc: str,
    expected_min_bytes: int = 1000,
    expected_sha256: Optional[str] = None,
) -> bool:
    if dest_path.exists() and dest_path.stat().st_size >= expected_min_bytes:
        if verify_sha256(dest_path, expected_sha256):
            size_mb = dest_path.stat().st_size / (1024 * 1024)
            print(f"[OK] {desc} verified ({size_mb:.2f} MB): {dest_path.name}")
            return True
        print(f"[WARN] Re-downloading {dest_path.name} due to checksum mismatch...")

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
                                sys.stdout.write(
                                    f"\r  [{pct:5.1f}%] {downloaded/(1024*1024):6.2f} MB / {total_size/(1024*1024):6.2f} MB ({speed_mb:4.2f} MB/s)"
                                )
                                sys.stdout.flush()
                                last_print = now

                sys.stdout.write(f"\r  [100.0%] {downloaded/(1024*1024):6.2f} MB / {downloaded/(1024*1024):6.2f} MB (Complete)\n")
                sys.stdout.flush()

            if temp_path.stat().st_size < expected_min_bytes:
                raise RuntimeError(f"Downloaded file too small ({temp_path.stat().st_size} bytes)")
            if not verify_sha256(temp_path, expected_sha256):
                temp_path.unlink(missing_ok=True)
                raise RuntimeError("SHA-256 verification failed after download")

            temp_path.replace(dest_path)
            print(f"[SUCCESS] Verified & saved {dest_path.name}")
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
    print("DOWNLOAD & VERIFY BONESCAN AI MODEL WEIGHTS")
    print(f"Target directory: {WEIGHTS_DIR}")
    print("=" * 65)

    ok = True

    # 1. Jesteban247/yolo11-fracture-onnx
    print("\n1. Jesteban247/yolo11-fracture-onnx (Detection Model)")
    ok &= download_file_with_resume(
        "https://huggingface.co/Jesteban247/yolo11-fracture-onnx/resolve/main/best.onnx",
        WEIGHTS_DIR / "yolo11_fracture.onnx",
        "YOLO11 Fracture Detection ONNX",
        expected_min_bytes=10_000_000,
        expected_sha256="5f16fff48dc54a5ca2b4c625a8df4d55c2beaef18b202fc8dba6e1117a112686",
    )

    # 2. Ultralytics YOLOv8s-seg
    print("\n2. Ultralytics YOLOv8s-seg (COCO Pretrained Base)")
    ok &= download_file_with_resume(
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-seg.pt",
        WEIGHTS_DIR / "yolov8s-seg.pt",
        "YOLOv8s-seg Weights",
        expected_min_bytes=20_000_000,
        expected_sha256="0bac0770b55e5eb5b76a61bc535673288dcec36c2bc0cd25ee0d584c632f3413",
    )

    # 3. prithivMLmods/Bone-Fracture-Detection
    print("\n3. prithivMLmods/Bone-Fracture-Detection (SigLIP2 Binary Triage)")
    siglip_dir = WEIGHTS_DIR / "siglip_fracture"
    siglip_dir.mkdir(parents=True, exist_ok=True)

    ok &= download_file_with_resume(
        "https://huggingface.co/prithivMLmods/Bone-Fracture-Detection/raw/main/config.json",
        siglip_dir / "config.json",
        "SigLIP config.json",
        expected_min_bytes=500,
        expected_sha256="406321acff3758e856532fa40aa2224cd91da2dd37426d0e5b6fb914a6b815a9",
    )
    ok &= download_file_with_resume(
        "https://huggingface.co/prithivMLmods/Bone-Fracture-Detection/raw/main/preprocessor_config.json",
        siglip_dir / "preprocessor_config.json",
        "SigLIP preprocessor_config.json",
        expected_min_bytes=200,
        expected_sha256="9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc",
    )
    ok &= download_file_with_resume(
        "https://huggingface.co/prithivMLmods/Bone-Fracture-Detection/resolve/main/model.safetensors",
        siglip_dir / "model.safetensors",
        "SigLIP model.safetensors",
        expected_min_bytes=350_000_000,
        expected_sha256="1fe991a340c25c67413f22305e8a5f3e928a460eba863d5fd21f8f3ae80a89dd",
    )

    # 4. BoneScan FracAtlas YOLOv8s-seg Instance Segmenter (hosted via Git LFS)
    print("\n4. BoneScan FracAtlas YOLOv8s-seg (Neural Instance Segmenter)")
    ok &= download_file_with_resume(
        "https://media.githubusercontent.com/media/paula785/bone_fracture_detection/main/backend/models/weights/fracatlas_yolov8s_seg.pt",
        WEIGHTS_DIR / "fracatlas_yolov8s_seg.pt",
        "FracAtlas YOLOv8s-seg Weights",
        expected_min_bytes=20_000_000,
        expected_sha256="90b58aa1de7785a625d79e2023cad2e1ea36f1af17626c30aa8e270b548627d5",
    )

    print("\n" + "=" * 65)
    print("ALL MODELS DOWNLOAD & CHECKSUM VERIFICATION:")
    for item in WEIGHTS_DIR.rglob("*"):
        if item.is_file() and not item.name.endswith(".tmp"):
            print(f" - {item.relative_to(WEIGHTS_DIR)}: {item.stat().st_size / (1024*1024):.2f} MB")
    print("=" * 65)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    download_all()
