"""
Unified AI Inference Engine for Bone Fracture Detection, Instance Segmentation, and Saliency Analysis.
Combines:
- SigLIP2 Fracture Triage + 12-Layer Vision Transformer Attention Rollout (14x14 patch saliency, CUDA)
- YOLOv8s-seg Trained on FracAtlas (Pixel-level neural instance segmentation masks + boxes, CUDA)
- YOLO11-fracture ONNX (Multi-scale spatial fracture detector + 80x80 objectness map, CUDAExecutionProvider)
- Local-Window (1.5x ROI) 2D Eigen-PCA Bone-Axis Morphological Analyzer (Experimental Heuristic)
- Evidence-Bound RadLex Report Generator
"""

import os
# Inference must never install packages in response to an uploaded file.
os.environ["YOLO_AUTOINSTALL"] = "False"
import json
import hashlib
import threading
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

# Register PyTorch bundled CUDA 12 / cuDNN 9 DLLs on Windows before importing onnxruntime
try:
    import torch

    _torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if _torch_lib.exists():
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_torch_lib))
        os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass

import onnxruntime as ort

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:
        pass

from .errors import ModelUnavailableError
from .preprocessor import RadiographPreprocessor
from .morphological_analyzer import MorphologicalAnalyzer
from .visualizer import RadiographVisualizer
from .report_generator import RadiologyReportGenerator
from ..decision import assess
from ..schemas import ModelBundle

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
os.environ.setdefault('YOLO_CONFIG_DIR', str(BASE_DIR.parent/'runtime/ultralytics'))


def _box_iou(box_a: List[int], box_b: List[int]) -> float:
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter) / float(area_a + area_b - inter)


from ..model_adapters import ModelAdapters

class BoneFractureInferenceEngine(ModelAdapters):
    def __init__(self, use_gpu: bool = True, weights_dir=None, bundle_path=None):
        self.use_gpu = use_gpu
        self.weights_dir = Path(weights_dir) if weights_dir else WEIGHTS_DIR
        self._lock = threading.RLock()
        self._attempted = False
        self.load_errors = {}
        self.bundle = None
        self.calibration = None
        self.bundle_id = "legacy-uncalibrated"
        config_path = Path(bundle_path) if bundle_path else BASE_DIR / "models" / "active_bundle.json"
        if config_path.exists():
            self.bundle = ModelBundle.model_validate_json(config_path.read_text(encoding="utf-8")).model_dump()
            self.bundle_id = self.bundle["bundle_id"]
            self.calibration = self.bundle.get("calibration")
            if weights_dir is None and self.bundle.get("weights_directory"):
                store=(BASE_DIR/"models").resolve()
                self.weights_dir=(store/self.bundle["weights_directory"]).resolve()
                if not self.weights_dir.is_relative_to(store): raise ValueError("Bundle weights must stay within the model store")
        self.required_models = set(self.bundle.get("required_models", [])) if self.bundle else {"siglip_classifier", "yolo11_detector"}
        if not self.required_models or not self.required_models <= {"siglip_classifier", "yolo11_detector", "yolov8s_seg_fracatlas"}:
            raise ValueError("Invalid model bundle requirements")
        self.preprocessor = RadiographPreprocessor(target_size=(640, 640))
        self.morph_analyzer = MorphologicalAnalyzer()
        self.visualizer = RadiographVisualizer()

        self.onnx_session: Optional[ort.InferenceSession] = None
        self.seg_model = None
        self.siglip_model = None
        self.siglip_processor = None
        self.device_info = "Initializing..."

    def model_status(self):
        return {"siglip_classifier": self.siglip_model is not None and self.siglip_processor is not None,
                "yolo11_detector": self.onnx_session is not None,
                "yolov8s_seg_fracatlas": self.seg_model is not None}

    @property
    def ready(self):
        return all(self.model_status().get(k,False) for k in self.required_models)

    def ensure_loaded(self):
        """Load once on an explicitly owned worker, never from a health probe."""
        with self._lock:
            if self._attempted: return
            self._attempted=True
            if not self.bundle and self.weights_dir.resolve()==WEIGHTS_DIR.resolve():
                locked=BASE_DIR.parent/'evaluation/active_weights_locked.json'
                fingerprints=json.loads(locked.read_text())['weights']
                for rel, expected in fingerprints.items():
                    path=self.weights_dir/rel
                    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                        raise ModelUnavailableError('Legacy model fingerprint mismatch: '+rel)
            if self.bundle:
                for rel,expected in self.bundle.get("weight_hashes",{}).items():
                    f=(self.weights_dir/rel).resolve()
                    if not f.is_relative_to(self.weights_dir.resolve()) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=expected:
                        raise ModelUnavailableError("Active bundle weight fingerprint mismatch: "+rel)
            for name,loader in [("yolo11_detector",self._load_yolo11_onnx),("yolov8s_seg_fracatlas",self._try_load_yolov8_seg),("siglip_classifier",self._try_load_siglip)]:
                try: loader()
                except Exception as e: self.load_errors[name]=str(e)
            self._update_device_info()

    def _update_device_info(self):
        import torch

        ort_cuda = (
            self.onnx_session is not None
            and "CUDAExecutionProvider" in self.onnx_session.get_providers()
        )
        torch_cuda = self.use_gpu and torch.cuda.is_available()
        if torch_cuda or ort_cuda:
            gpu_name = torch.cuda.get_device_name(0) if torch_cuda else "NVIDIA CUDA GPU"
            self.device_info = f"{gpu_name} (PyTorch {'CUDA' if torch_cuda else 'CPU'}; ONNX {'CUDA' if ort_cuda else 'CPU'})"
        else:
            self.device_info = "CPU Execution Engine (ONNX + PyTorch)"

    def shutdown(self):
        with self._lock:
            self._shutdown()

    def _shutdown(self):
        """Releases all model weights from CPU RAM and GPU VRAM immediately."""
        print("[SHUTDOWN] Releasing neural models from memory...")
        self._attempted=False
        self.onnx_session = None
        self.seg_model = None
        self.siglip_model = None
        self.siglip_processor = None
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
        print("[OK] Neural models and GPU/CPU memory completely released.")

    def extract_fracture_segmentation_polygon(self, image, box):
        """Legacy API: no neural mask means no segmentation polygon."""
        return []

    def predict(self, image_input, conf_threshold=0.25, mask_alpha=0.45, filename="study.png",
                return_visualizations=True, include_composite_base64=True):
        with self._lock:
            return self._predict(image_input, conf_threshold, mask_alpha, filename,
                                 return_visualizations, include_composite_base64)

    def _predict(self, image_input, conf_threshold, mask_alpha, filename, return_visualizations, include_composite_base64):
        started=time.perf_counter()
        self.ensure_loaded()
        if not self.ready: raise ModelUnavailableError("Required fracture models are unavailable.")
        img,dicom_meta=self.preprocessor.load_image_with_meta(image_input,filename=filename)
        h,w=img.shape[:2];preprocess_ms=(time.perf_counter()-started)*1000
        infer_start=time.perf_counter();warnings=[];component_times={}
        components={"siglip_probability":None,"yolo_max_confidence":None,"seg_max_confidence":None}
        vit_saliency=yolo_spatial=None;raw=[]
        calls=[("siglip_classifier",self.siglip_model is not None), ("yolo11_detector",self.onnx_session is not None), ("yolov8s_seg_fracatlas",self.seg_model is not None)]
        for name,available in calls:
            if not available:
                warnings.append(name+" unavailable")
                continue
            key={"siglip_classifier":"siglip_probability","yolo11_detector":"yolo_max_confidence","yolov8s_seg_fracatlas":"seg_max_confidence"}[name]
            try:
                component_started=time.perf_counter()
                if name=="siglip_classifier":
                    _,prob,vit_saliency=self.predict_siglip_with_rollout(img)
                    components["siglip_probability"]=float(prob)
                elif name=="yolo11_detector":
                    boxes,confs,yolo_spatial=self.run_detection(img,conf_threshold=.01)
                    components["yolo_max_confidence"]=float(np.max(yolo_spatial)) if yolo_spatial is not None else max(confs,default=0.)
                    raw.extend({"box":b,"confidence":float(c),"source":"yolo11_detector","polygon":[],"segmentation_source":"none"} for b,c in zip(boxes,confs))
                else:
                    seg=self.run_neural_segmentation(img,conf_threshold=.01)
                    components["seg_max_confidence"]=max((d["confidence"] for d in seg),default=0.)
                    raw.extend({**d,"segmentation_source":"yolov8s_seg_neural" if len(d.get("polygon",[]))>=3 else "none"} for d in seg)
                if not np.isfinite(components[key]) or not 0<=components[key]<=1:
                    raise RuntimeError("Invalid model score")
                component_times[name]=round((time.perf_counter()-component_started)*1000,2)
            except Exception as e:
                if name in self.required_models: raise ModelUnavailableError(name+" failed during inference.") from e
                components[key]=None
                raw=[d for d in raw if d["source"]!=name]
                warnings.append(name+" failed during inference")
        infer_ms=(time.perf_counter()-infer_start)*1000
        try:
            probability,is_broken,threshold,calibration_status=assess(components,self.calibration)
        except ValueError as exc:
            raise ModelUnavailableError(str(exc)) from exc
        if not self.calibration:
            warnings.append("Legacy ensemble score is not a fitted clinical probability.")
        # Cross-model deduplication preserves the origin of each real prediction.
        candidates=[]
        for d in sorted(raw,key=lambda x:x["confidence"],reverse=True):
            if any(_box_iou(d["box"],e["box"])>=.45 for e in candidates): continue
            d=dict(d)
            if not d.get("polygon"):
                match=next((p for p in raw if p.get("polygon") and _box_iou(p["box"],d["box"])>=.15),None)
                if match: d["polygon"]=match["polygon"];d["segmentation_source"]="yolov8s_seg_neural"
            d["tier"]="higher_score" if d["confidence"]>=.5 else "lower_score"
            d["area_pixels"]=int(max(0,d["box"][2]-d["box"][0])*max(0,d["box"][3]-d["box"][1]))
            candidates.append(d)
        # Fixed retrieval floor. Deprecated conf_threshold only affects the optional composite export.
        detections=[d for d in candidates if d["confidence"]>=.10] if is_broken else []
        primary=max(detections,key=lambda d:d["confidence"],default=None)
        try: morph=self.morph_analyzer.analyze_fracture(img,primary["box"] if primary else None,is_fracture_detected=is_broken)
        except Exception:
            morph=self.morph_analyzer.unknown("Geometry could not be measured")
            warnings.append("Experimental geometry unavailable")
        metrics={k:morph.get(k) for k in ("angle_degrees","bone_axis_degrees","fragment_count","is_complete")}
        metrics.update({"detected_regions":len(detections),"image_resolution":f"{w}x{h}"})
        vis_start=time.perf_counter();visualizations={}
        if return_visualizations:
            shown=[d for d in detections if d["confidence"]>=conf_threshold]
            overlays=self.visualizer.draw_overlays(img,is_broken,"Unknown",[d["box"] for d in shown],[d["confidence"] for d in shown],polygons=[d["polygon"] for d in shown if d.get("polygon")],mask_alpha=mask_alpha,include_composite_base64=include_composite_base64)
            visualizations={"original_base64":self.visualizer.to_base64(img,format_ext=".png"),"composite_base64":overlays["base64_composite"],"mask_only_base64":overlays["base64_mask"],"heatmap_base64":self.visualizer.generate_attention_heatmap(img,[],vit_saliency_map=vit_saliency,yolo_spatial_map=yolo_spatial)}
        render_ms=(time.perf_counter()-vis_start)*1000
        confidence=probability if is_broken else 1-probability
        research={"fracture_type":morph.get("primary_type"),"type_confidence":morph.get("confidence"),"probabilities":morph.get("probabilities",{}),"metrics":metrics,"validation_status":self.morph_analyzer.VALIDATION_STATUS,"reason":morph.get("reason")}
        res={"status":"success","schema_version":"2.0","model_bundle_id":self.bundle_id,"model_availability":self.model_status(),"calibration_status":calibration_status,"decision_threshold":threshold,"warnings":warnings,
             "is_broken":is_broken,"overall_confidence":float(confidence),"fracture_probability":probability,"siglip_probability":components["siglip_probability"],"component_scores":components,
             "localization_status":"detected" if detections else "not_localized","detections":detections,"raw_detections":raw,"candidate_detections":candidates,"metrics":metrics,"research":research,
             "fracture_type":morph.get("primary_type"),"type_confidence":morph.get("confidence"),"type_description":morph.get("description"),"probabilities":morph.get("probabilities",{}),"morphology_validation_status":self.morph_analyzer.VALIDATION_STATUS,
             "score_meaning":"calibrated_research_probability" if self.calibration else "uncalibrated_model_score",
             "assessment_confidence":float(probability if is_broken else 1-probability) if self.calibration else None,
             "segmentation_status":"available" if components["seg_max_confidence"] is not None else "unavailable",
             "decision_components":sorted(self.required_models),
             "localization_components":[n for n in ("yolo11_detector","yolov8s_seg_fracatlas") if self.model_status().get(n)],
             "visualizations":visualizations,"dicom_metadata":dicom_meta,"triage":{"badge":"AI FRACTURE ALERT" if is_broken else "NO AI FRACTURE ALERT","color":"danger" if is_broken else "success","priority":"RESEARCH REVIEW"},
             "hardware":{"device":self.device_info,"component_time_ms":component_times,"inference_time_ms":round(infer_ms,1),"preprocessing_time_ms":round(preprocess_ms,1),"rendering_time_ms":round(render_ms,1),"pipeline_time_ms":round((time.perf_counter()-started)*1000,1)}}
        res["report"]=RadiologyReportGenerator.generate_report(res,filename=filename,dicom_meta=dicom_meta)
        return res
