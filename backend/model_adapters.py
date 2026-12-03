"""Model loading and prediction adapters; no HTTP or decision rules."""
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import cv2
import numpy as np
import onnxruntime as ort
from .pipeline.errors import ModelUnavailableError

class ModelAdapters:
    def _load_yolo11_onnx(self):
        onnx_path = self.weights_dir / "yolo11_fracture.onnx"
        if not onnx_path.exists():
            print(f"[WARN] YOLO11 ONNX model not found at {onnx_path}")
            return

        available = ort.get_available_providers()
        if self.use_gpu and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        try:
            self.onnx_session = ort.InferenceSession(str(onnx_path), providers=providers)
            active_providers = self.onnx_session.get_providers()
            print(f"[OK] YOLO11 ONNX loaded with providers: {active_providers}")
        except Exception as e:
            print(f"[WARN] Falling back to CPUExecutionProvider ({e})")
            self.onnx_session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
        shape=self.onnx_session.get_inputs()[0].shape
        if len(shape)!=4 or shape[1:]!=[3,640,640]:
            self.onnx_session=None
            raise ModelUnavailableError('Unexpected detector input shape')

    def _try_load_yolov8_seg(self):
        seg_path = self.weights_dir / "fracatlas_yolov8s_seg.pt"
        if not seg_path.exists():
            print(f"[INFO] FracAtlas YOLOv8s-seg weights not found at {seg_path}")
            return
        try:
            from ultralytics import YOLO

            self.seg_model = YOLO(str(seg_path))
            print(f"[OK] FracAtlas YOLOv8s-seg instance segmentation model loaded from {seg_path.name}")
        except Exception as e:
            print(f"[WARN] Could not load FracAtlas YOLOv8s-seg model: {e}")

    def _try_load_siglip(self):
        siglip_dir = self.weights_dir / "siglip_fracture"
        model_file = siglip_dir / "model.safetensors"
        if model_file.exists() and model_file.stat().st_size > 300_000_000:
            try:
                import torch
                from transformers import AutoImageProcessor, AutoModelForImageClassification

                self.siglip_processor = AutoImageProcessor.from_pretrained(str(siglip_dir),local_files_only=True)
                self.siglip_model = AutoModelForImageClassification.from_pretrained(
                    str(siglip_dir), attn_implementation="eager",local_files_only=True
                )
                if self.use_gpu and torch.cuda.is_available():
                    self.siglip_model = self.siglip_model.cuda()
                self.siglip_model.eval()
                labels = self.siglip_model.config.id2label
                if str(labels.get(0, labels.get('0', ''))).lower() != 'fractured':
                    self.siglip_model = None
                    raise ModelUnavailableError('Classifier label zero must be Fractured')
                print("[OK] SigLIP2 binary fracture model loaded with Eager Attention Rollout!")
            except Exception as e:
                print(f"[INFO] SigLIP deferred or not yet loaded: {e}")

    def predict_siglip_with_rollout(
        self, image: np.ndarray
    ) -> Tuple[bool, float, Optional[np.ndarray]]:
        """
        Runs SigLIP2 Vision Transformer for binary triage and computes 12-layer
        Attention Rollout spatial saliency map of shape (14, 14).
        """
        if self.siglip_model is None or self.siglip_processor is None:
            raise ModelUnavailableError("SigLIP classification is unavailable.")
        try:
            import torch
            from PIL import Image

            pil_img = Image.fromarray(image)
            inputs = self.siglip_processor(images=pil_img, return_tensors="pt")
            if self.use_gpu and torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.siglip_model(**inputs, output_attentions=True)
                probs = torch.softmax(outputs.logits[0], dim=-1)
                fracture_prob = float(probs[0].cpu())
                is_fractured = fracture_prob > 0.50

                saliency_grid = None
                if outputs.attentions is not None and len(outputs.attentions) > 0:
                    num_tokens = outputs.attentions[0].shape[-1]  # 196 (14x14)
                    device = outputs.attentions[0].device
                    rollout = torch.eye(num_tokens, device=device, dtype=torch.float32)
                    identity = torch.eye(num_tokens, device=device, dtype=torch.float32)

                    for attn_layer in outputs.attentions:
                        attn_heads_mean = attn_layer[0].mean(dim=0)
                        a_hat = 0.5 * identity + 0.5 * attn_heads_mean
                        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                        rollout = torch.matmul(a_hat, rollout)

                    token_importance = rollout.mean(dim=0).cpu().numpy()
                    grid_size = int(round(num_tokens ** 0.5))
                    if grid_size * grid_size == num_tokens:
                        saliency_grid = token_importance.reshape(grid_size, grid_size)
                        border_mask = np.ones_like(saliency_grid)
                        border_mask[0, :] *= 0.4
                        border_mask[-1, :] *= 0.4
                        border_mask[:, 0] *= 0.4
                        border_mask[:, -1] *= 0.4
                        saliency_grid = saliency_grid * border_mask
                        s_min, s_max = float(np.min(saliency_grid)), float(np.max(saliency_grid))
                        if s_max > s_min:
                            saliency_grid = (saliency_grid - s_min) / (s_max - s_min)

                return is_fractured, fracture_prob, saliency_grid
        except Exception as e:
            print(f"[WARN] SigLIP inference: {e}")
            raise ModelUnavailableError("SigLIP classification is unavailable.")

    def run_neural_segmentation(
        self, image: np.ndarray, conf_threshold: float = 0.20
    ) -> List[Dict[str, Any]]:
        """
        Runs the FracAtlas-trained YOLOv8s-seg model on GPU to extract learned instance
        segmentation polygons and bounding boxes directly from the neural mask head.
        """
        if self.seg_model is None:
            return []
        try:
            import torch

            device = 0 if (self.use_gpu and torch.cuda.is_available()) else "cpu"
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if len(image.shape) == 3 else image
            results = self.seg_model.predict(
                source=bgr,
                conf=max(0.01, conf_threshold),
                iou=0.45,
                imgsz=640,
                device=device,
                verbose=False,
            )
            if not results:
                return []
            res = results[0]
            if res.boxes is None or len(res.boxes) == 0:
                return []

            out_list: List[Dict[str, Any]] = []
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            masks_xy = res.masks.xy if res.masks is not None else []

            for idx in range(len(boxes_xyxy)):
                bx = [int(round(v)) for v in boxes_xyxy[idx]]
                conf = float(confs[idx])
                poly: List[List[int]] = []
                if idx < len(masks_xy) and len(masks_xy[idx]) >= 3:
                    poly = [[int(round(pt[0])), int(round(pt[1]))] for pt in masks_xy[idx]]
                out_list.append(
                    {
                        "box": bx,
                        "confidence": conf,
                        "polygon": poly,
                        "source": "yolov8s_seg_fracatlas",
                    }
                )
            return out_list
        except Exception as e:
            raise ModelUnavailableError("Segmentation inference failed.") from e

    def run_detection(
        self,
        image: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> Tuple[List[List[int]], List[float], Optional[np.ndarray]]:
        """
        Runs YOLO11 ONNX forward pass, extracts NMS bounding boxes in original image coordinates,
        and reconstructs the 80x80 spatial objectness heatmap from the 8400 anchor cells.
        """
        if self.onnx_session is None:
            raise ModelUnavailableError("YOLO detection is unavailable.")

        blob, meta = self.preprocessor.preprocess_for_onnx(image)
        input_name = self.onnx_session.get_inputs()[0].name
        outputs = self.onnx_session.run(None, {input_name: blob})

        if len(outputs[0].shape)!=3 or outputs[0].shape[1]!=5:
            raise ModelUnavailableError('Unexpected single-class detector output shape')
        preds = outputs[0][0].T
        confs_all = preds[:, 4]

        yolo_spatial_map = None
        if len(confs_all) == 8400:
            s80 = confs_all[:6400].reshape(80, 80)
            s40 = cv2.resize(confs_all[6400:8000].reshape(40, 40), (80, 80), interpolation=cv2.INTER_LINEAR)
            s20 = cv2.resize(confs_all[8000:8400].reshape(20, 20), (80, 80), interpolation=cv2.INTER_LINEAR)
            combined_grid = np.maximum.reduce([s80, s40, s20])
            pad_w, pad_h = meta["padding"]
            g_x1 = int(round((pad_w / 640.0) * 80))
            g_y1 = int(round((pad_h / 640.0) * 80))
            g_x2 = max(g_x1 + 1, 80 - g_x1)
            g_y2 = max(g_y1 + 1, 80 - g_y1)
            yolo_spatial_map = combined_grid[g_y1:g_y2, g_x1:g_x2]

        orig_h, orig_w = meta["orig_shape"]
        ratio = meta["ratio"]
        pad_w, pad_h = meta["padding"]

        boxes: List[List[int]] = []
        confidences: List[float] = []

        valid_mask = confs_all >= conf_threshold
        for row in preds[valid_mask]:
            conf = float(row[4])
            cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])

            x1 = int(round((cx - w / 2.0 - pad_w) / ratio))
            y1 = int(round((cy - h / 2.0 - pad_h) / ratio))
            x2 = int(round((cx + w / 2.0 - pad_w) / ratio))
            y2 = int(round((cy + h / 2.0 - pad_h) / ratio))

            x1 = max(0, min(orig_w - 1, x1))
            y1 = max(0, min(orig_h - 1, y1))
            x2 = max(0, min(orig_w - 1, x2))
            y2 = max(0, min(orig_h - 1, y2))

            if (x2 - x1) > 8 and (y2 - y1) > 8:
                boxes.append([x1, y1, x2, y2])
                confidences.append(conf)

        if not boxes:
            return [], [], yolo_spatial_map

        indices = cv2.dnn.NMSBoxes(
            bboxes=[[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes],
            scores=confidences,
            score_threshold=conf_threshold,
            nms_threshold=iou_threshold,
        )

        filtered_boxes: List[List[int]] = []
        filtered_confs: List[float] = []
        if len(indices) > 0:
            for i in indices.flatten():
                filtered_boxes.append(boxes[i])
                filtered_confs.append(confidences[i])

        return filtered_boxes, filtered_confs, yolo_spatial_map

