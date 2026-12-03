"""
Download Real Musculoskeletal Clinical Radiographs from Hugging Face & Open Medical Benchmarks.
Downloads authentic patient X-rays:
1. Real Normal Bone X-Ray (Healthy, no fracture)
2. Real Transverse Fracture X-Ray
3. Real Oblique Fracture X-Ray
4. Real Comminuted Multi-Fragment Fracture X-Ray
5. Real Spiral Fracture X-Ray
6. Real Clinical Bone Fracture (Validation Benchmark)
"""

import urllib.request
from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

REAL_XRAYS = {
    # Real Normal Bone (Healthy wrist/forearm from Roboflow/Mahadih534 - empty label class)
    "real_normal_bone.jpg": "https://huggingface.co/datasets/Mahadih534/x-ray_bone-fracture-Dataset/resolve/main/test/images/11_jpg.rf.8e1c22ba2779121f3ba0a8ae03a20407.jpg",
    
    # Real Clinical Fracture from Jesteban247 YOLO11 benchmark
    "real_clinical_fracture.png": "https://huggingface.co/Jesteban247/yolo11-fracture-onnx/resolve/main/Fracture.png",
    
    # Real Line / Transverse Fracture X-Ray
    "real_transverse_fracture.jpg": "https://huggingface.co/datasets/Mahadih534/x-ray_bone-fracture-Dataset/resolve/main/test/images/105_jpg.rf.3cde2fcd15a9bdf6a2d2d32aff48f33d.jpg",
    
    # Real Oblique / Angled Fracture X-Ray
    "real_oblique_fracture.jpg": "https://huggingface.co/datasets/Mahadih534/x-ray_bone-fracture-Dataset/resolve/main/test/images/118_jpg.rf.acee2a86eba65adc57f3b15d5acab93c.jpg",
    
    # Real Comminuted Multi-Fragment Fracture X-Ray
    "real_comminuted_fracture.jpg": "https://huggingface.co/datasets/Mahadih534/x-ray_bone-fracture-Dataset/resolve/main/test/images/164_jpg.rf.9a5230f67ddc2426d52597a70c6984f9.jpg",
    
    # Real Spiral / Angled Trauma X-Ray
    "real_spiral_fracture.jpg": "https://huggingface.co/datasets/Mahadih534/x-ray_bone-fracture-Dataset/resolve/main/test/images/201_jpg.rf.6c78e7e06349770df39f8f8a01a06908.jpg",
    
    # Additional Real Fracture X-Ray
    "real_fracture_wrist.jpg": "https://huggingface.co/datasets/Mahadih534/x-ray_bone-fracture-Dataset/resolve/main/test/images/145_jpg.rf.5a3d6fbf3dcb9d88626ba82182f29254.jpg"
}

def download_real_xrays():
    print("=" * 60)
    print("DOWNLOADING REAL CLINICAL X-RAYS FROM HUGGINGFACE BENCHMARKS")
    print("=" * 60)
    for filename, url in REAL_XRAYS.items():
        dest = SAMPLES_DIR / filename
        print(f"Downloading {filename}...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
                f.write(resp.read())
            print(f" -> [OK] Saved {filename} ({dest.stat().st_size / 1024:.1f} KB)")
        except Exception as e:
            print(f" -> [ERROR] Failed {filename}: {e}")
    print("=" * 60)
    print("Real clinical X-rays download complete!")

if __name__ == "__main__":
    download_real_xrays()
