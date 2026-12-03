"""
Clinical Visualization & Diagnostic Overlay Engine for Musculoskeletal Radiography.
Generates:
- High-fidelity polygon masks color-coded by fracture morphology
- Pure Neural Vision Transformer (SigLIP Attention Rollout) + YOLO spatial activation heatmaps
  (Zero synthetic additive Gaussian fabrication)
- Base64 encoding for API and Web UI presentation
"""

import base64
from typing import List, Dict, Any, Optional

import cv2
import numpy as np


class RadiographVisualizer:
    TYPE_COLORS = {
        "Normal": (76, 175, 80),
        "Transverse": (244, 67, 54),
        "Oblique": (33, 150, 243),
        "Spiral": (156, 39, 176),
        "Comminuted": (255, 87, 34),
        "Greenstick": (0, 188, 212),
        "Hairline": (255, 193, 7),
        "Avulsion": (233, 30, 99),
    }

    def __init__(self):
        pass

    def to_base64(self, image: np.ndarray, format_ext: str = ".jpg") -> str:
        """Converts RGB image numpy array to base64 data URI string."""
        bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA if image.shape[2] == 4 else cv2.COLOR_RGB2BGR) if len(image.shape) == 3 else image
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 92] if format_ext == ".jpg" else []
        success, buffer = cv2.imencode(format_ext, bgr, params)
        if not success:
            return ""
        b64_str = base64.b64encode(buffer).decode("utf-8")
        mime = "image/png" if format_ext == ".png" else "image/jpeg"
        return f"data:{mime};base64,{b64_str}"

    def draw_overlays(
        self,
        original_image: np.ndarray,
        is_broken: bool,
        fracture_type: str,
        boxes: List[List[int]],
        confidences: List[float],
        polygons: Optional[List[List[List[int]]]] = None,
        mask_alpha: float = 0.45,
        include_composite_base64: bool = True,
    ) -> Dict[str, Any]:
        """
        Creates diagnostic polygon mask layer and optional composite image.
        """
        h, w = original_image.shape[:2]
        mask_layer = np.zeros((h, w, 4), dtype=np.uint8)
        color = self.TYPE_COLORS.get(fracture_type, (244, 67, 54))

        if not is_broken or not boxes:
            composite = original_image.copy() if include_composite_base64 else original_image
            return {
                "composite": composite,
                "mask_layer": mask_layer,
                "base64_composite": self.to_base64(composite) if include_composite_base64 else "",
                "base64_mask": self.to_base64(mask_layer, ".png"),
            }

        if polygons:
            for poly in polygons:
                if len(poly) >= 3:
                    pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(mask_layer, [pts], (*color, 255))

        composite = original_image.copy()
        if include_composite_base64:
            if polygons:
                for poly in polygons:
                    if len(poly) >= 3:
                        pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(
                            composite,
                            [pts],
                            isClosed=True,
                            color=(255, 255, 255),
                            thickness=2,
                            lineType=cv2.LINE_AA,
                        )
            mask_indices = np.any(mask_layer > 0, axis=-1)
            composite[mask_indices] = (
                (1.0 - mask_alpha) * composite[mask_indices]
                + mask_alpha * mask_layer[:, :, :3][mask_indices]
            ).astype(np.uint8)

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = [int(v) for v in box]
                conf = confidences[i] if i < len(confidences) else 0.0
                cv2.rectangle(composite, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                label = f"{fracture_type} ({conf * 100:.1f}%)"
                font = cv2.FONT_HERSHEY_SIMPLEX
                (text_w, text_h), _ = cv2.getTextSize(label, font, 0.55, 1)
                tag_y1 = max(0, y1 - text_h - 10)
                tag_x2 = min(w, x1 + text_w + 14)
                cv2.rectangle(composite, (x1, tag_y1), (tag_x2, y1), (20, 24, 33), -1)
                cv2.rectangle(composite, (x1, tag_y1), (tag_x2, y1), color, 1)
                cv2.putText(
                    composite,
                    label,
                    (x1 + 7, y1 - 5),
                    font,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return {
            "composite": composite,
            "mask_layer": mask_layer,
            "base64_composite": self.to_base64(composite) if include_composite_base64 else "",
            "base64_mask": self.to_base64(mask_layer, ".png"),
        }

    def compute_saliency_field(
        self,
        h: int,
        w: int,
        vit_saliency_map: Optional[np.ndarray] = None,
        yolo_spatial_map: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Computes the pure normalized [0, 1] neural saliency map strictly from
        SigLIP 12-layer Attention Rollout and YOLO multi-scale objectness maps.
        """
        combined_saliency = np.zeros((h, w), dtype=np.float32)

        if vit_saliency_map is not None and vit_saliency_map.size > 0:
            vit_resized = cv2.resize(
                vit_saliency_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC
            )
            vit_resized = np.clip(vit_resized, 0.0, None)
            vmax = float(np.max(vit_resized))
            if vmax > 1e-6:
                vit_resized /= vmax
            combined_saliency += 0.55 * vit_resized

        if yolo_spatial_map is not None and yolo_spatial_map.size > 0:
            yolo_resized = cv2.resize(
                yolo_spatial_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC
            )
            yolo_resized = np.clip(yolo_resized, 0.0, None)
            ymax = float(np.max(yolo_resized))
            if ymax > 1e-6:
                yolo_resized /= ymax
            combined_saliency += 0.45 * yolo_resized

        max_val = float(np.max(combined_saliency))
        if max_val > 1e-6:
            combined_saliency = np.clip(combined_saliency / max_val, 0.0, 1.0)
        return combined_saliency

    def generate_attention_heatmap(
        self,
        image: np.ndarray,
        boxes: List[List[int]],
        vit_saliency_map: Optional[np.ndarray] = None,
        yolo_spatial_map: Optional[np.ndarray] = None,
    ) -> str:
        """
        Generates a 100% genuine neural saliency heatmap by fusing:
        1. SigLIP2 Vision Transformer Attention Rollout (14x14 patch token saliency upsampled to HxW)
        2. YOLO11 spatial objectness activation map (80x80 / 40x40 / 20x20 feature pyramid)
        Never fabricates synthetic Gaussian hotspots when neural activation is zero.
        """
        h, w = image.shape[:2]
        combined_saliency = self.compute_saliency_field(
            h, w, vit_saliency_map=vit_saliency_map, yolo_spatial_map=yolo_spatial_map
        )

        max_val = float(np.max(combined_saliency))
        if max_val <= 1e-6:
            return ""

        heatmap_u8 = (combined_saliency * 255.0).astype(np.uint8)
        colored_heatmap = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

        # Suppress low-activation background noise so bone anatomy stays clear
        alpha_map = np.clip((combined_saliency - 0.15) / 0.85, 0.0, 1.0)[..., None] * 0.55
        blended = (
            image.astype(np.float32) * (1.0 - alpha_map)
            + colored_heatmap.astype(np.float32) * alpha_map
        ).astype(np.uint8)
        return self.to_base64(blended)
