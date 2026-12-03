"""
Morphological Fracture Type Classifier & Local-Context Bone-Axis Geometric Analyzer.
Uses:
- Local 1.5x Padded Context Window 2D Eigen-PCA Bone Shaft Longitudinal Axis Estimation
- Black-Hat Radiolucent Cortical Fissure Isolation
- Bone-Relative Fracture Trajectory Angle (0 to 90 degrees relative to bone shaft)
- Explicit Validation Labeling: Experimental — Geometric Heuristic (Unvalidated)
"""

import math
from typing import Dict, Any, List, Tuple, Optional

import cv2
import numpy as np


class MorphologicalAnalyzer:
    VALIDATION_STATUS = "Experimental — Geometric Heuristic (Unvalidated)"

    FRACTURE_TYPES = [
        "Normal",
        "Transverse",
        "Oblique",
        "Spiral",
        "Comminuted",
        "Greenstick",
        "Hairline",
        "Avulsion",
    ]

    TYPE_DESCRIPTIONS = {
        "Normal": "Intact cortical bone margins. Continuous trabecular patterns without disruption.",
        "Transverse": "Fracture line traversing approximately perpendicular (70°–90°) to the longitudinal bone shaft axis.",
        "Oblique": "Linear diagonal fracture plane traversing the bone cortex at an acute/oblique angle (25°–69°) to the shaft axis.",
        "Spiral": "Helical or curved torsional fracture trajectory twisting along the bone cortex.",
        "Comminuted": "High-energy multi-fragmentary cortical disruption with 3 or more separated osseous segments.",
        "Greenstick": "Incomplete unicortical disruption with intact opposing cortex, characteristic of immature bone.",
        "Hairline": "Fine non-displaced radiolucent cortical stress fissure without gross cortical step-off.",
        "Avulsion": "Focal juxta-articular or cortical margin fragment detached at a ligamentous/tendinous insertion.",
    }

    def __init__(self):
        pass

    def analyze_fracture(
        self,
        image: np.ndarray,
        box: Optional[List[int]],
        mask: Optional[np.ndarray] = None,
        is_fracture_detected: bool = True,
        normal_confidence: float = 0.95,
    ) -> Dict[str, Any]:
        if not is_fracture_detected:
            return self.unknown("No fracture alert; subtype is not assessed")
        h,w=image.shape[:2]
        if box is None or len(box)!=4:
            return self.unknown("No detector localization")
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if (x2 - x1) < 8 or (y2 - y1) < 8:
            return self.unknown("Region is too small to measure")

        gray_full = (
            cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            if len(image.shape) == 3
            else image
        )
        gray_roi = gray_full[y1:y2, x1:x2]

        if np.std(gray_roi) < 1:
            return self.unknown("No measurable image structure")

        # 1. Estimate Bone Shaft Longitudinal Axis via 2D Eigen-PCA on a 1.5x padded local context window
        bone_axis_deg, bone_mask_roi = self._estimate_bone_axis_local(
            gray_full, gray_roi, (x1, y1, x2, y2)
        )

        if bone_axis_deg is None:
            return self.unknown("Bone axis could not be estimated")

        # 2. Isolate Radiolucent Fracture Fissures (Black-Hat valley detection inside bone cortex)
        (
            rel_angle_deg,
            curvature_ratio,
            fissure_span_ratio,
            fissure_width_px,
            fissure_count,
            fragment_count,
        ) = self._extract_fissure_features(gray_roi, bone_mask_roi, bone_axis_deg)

        if rel_angle_deg is None:
            return self.unknown("No measurable fissure contour")

        # 3. Score each fracture morphology using bone-relative biomechanics
        bw, bh = x2 - x1, y2 - y1
        box_area_ratio = float(bw * bh) / max(float(h * w), 1.0)
        scores = self._score_types(
            rel_angle_deg=rel_angle_deg,
            curvature_ratio=curvature_ratio,
            fissure_span_ratio=fissure_span_ratio,
            fissure_width_px=fissure_width_px,
            fissure_count=fissure_count,
            fragment_count=fragment_count,
            box_area_ratio=box_area_ratio,
        )

        max_s = max(scores.values())
        exp_scores = {k: math.exp(v - max_s) for k, v in scores.items()}
        total_exp = sum(exp_scores.values())
        probabilities = {k: round(v / total_exp, 4) for k, v in exp_scores.items()}

        primary_type = max(probabilities, key=probabilities.get)
        confidence = probabilities[primary_type]
        is_complete = primary_type not in ("Greenstick", "Hairline", "Avulsion")

        return {
            "primary_type": primary_type,
            "confidence": round(float(confidence), 4),
            "description": self.TYPE_DESCRIPTIONS.get(primary_type, ""),
            "validation_status": self.VALIDATION_STATUS,
            "probabilities": probabilities,
            "angle_degrees": round(float(rel_angle_deg), 1),
            "bone_axis_degrees": round(float(bone_axis_deg), 1),
            "fragment_count": int(fragment_count),
            "is_complete": bool(is_complete),
        }

    def _estimate_bone_axis_local(
        self,
        gray_full: np.ndarray,
        gray_roi: np.ndarray,
        inner_rect: Tuple[int, int, int, int],
    ) -> Tuple[float, np.ndarray]:
        """
        Computes the principal longitudinal axis of the fractured bone in [0, 180) degrees
        using 2D PCA on a 1.5x padded local context window around the detection box,
        avoiding multi-bone interference from distant skeletal structures.
        """
        h, w = gray_full.shape[:2]
        ix1, iy1, ix2, iy2 = inner_rect
        bw, bh = ix2 - ix1, iy2 - iy1
        pad_x = max(24, int(bw * 0.50))
        pad_y = max(24, int(bh * 0.50))

        cx1 = max(0, ix1 - pad_x)
        cy1 = max(0, iy1 - pad_y)
        cx2 = min(w, ix2 + pad_x)
        cy2 = min(h, iy2 + pad_y)

        local_ctx = gray_full[cy1:cy2, cx1:cx2]
        blurred = cv2.GaussianBlur(local_ctx, (5, 5), 0)
        _, bone_mask_ctx = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bone_mask_ctx = cv2.morphologyEx(bone_mask_ctx, cv2.MORPH_CLOSE, kernel)

        # Keep the connected bone component overlapping the fracture ROI center if multiple bones exist
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bone_mask_ctx)
        if num_labels > 2:
            roi_cx = (ix1 + ix2) // 2 - cx1
            roi_cy = (iy1 + iy2) // 2 - cy1
            roi_cx = max(0, min(bone_mask_ctx.shape[1] - 1, roi_cx))
            roi_cy = max(0, min(bone_mask_ctx.shape[0] - 1, roi_cy))
            center_label = int(labels[roi_cy, roi_cx])
            if center_label > 0 and stats[center_label, cv2.CC_STAT_AREA] >= 30:
                bone_mask_ctx = np.where(labels == center_label, 255, 0).astype(np.uint8)

        ys, xs = np.nonzero(bone_mask_ctx)
        if len(xs) >= 20:
            coords = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
            mean = np.mean(coords, axis=0)
            centered = coords - mean
            cov = np.cov(centered, rowvar=False)
            _, eigvecs = np.linalg.eigh(cov)
            principal_vec = eigvecs[:, -1]
            bone_angle = math.degrees(math.atan2(principal_vec[1], principal_vec[0])) % 180.0
        else:
            return None, np.zeros_like(gray_roi)

        rel_x1, rel_y1 = ix1 - cx1, iy1 - cy1
        rel_x2, rel_y2 = rel_x1 + bw, rel_y1 + bh
        bone_mask_roi = bone_mask_ctx[rel_y1:rel_y2, rel_x1:rel_x2]
        if bone_mask_roi.shape != gray_roi.shape or np.count_nonzero(bone_mask_roi) < 15:
            bone_mask_roi = np.ones_like(gray_roi, dtype=np.uint8) * 255

        return bone_angle, bone_mask_roi

    def _extract_fissure_features(
        self, gray_roi: np.ndarray, bone_mask_roi: np.ndarray, bone_axis_deg: float
    ) -> Tuple[float, float, float, float, int, int]:
        h_roi, w_roi = gray_roi.shape[:2]
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray_roi)

        k_size = max(5, min(h_roi, w_roi) // 8)
        if k_size % 2 == 0:
            k_size += 1
        bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, bh_kernel)

        edges = cv2.Canny(enhanced, 35, 110)
        fissure_response = cv2.addWeighted(blackhat, 0.7, edges, 0.3, 0)
        fissure_response = cv2.bitwise_and(fissure_response, bone_mask_roi)

        thresh_val = max(25.0, float(np.percentile(fissure_response, 82)))
        _, fissure_bin = cv2.threshold(fissure_response, thresh_val, 255, cv2.THRESH_BINARY)
        fissure_bin = cv2.morphologyEx(
            fissure_bin,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )

        raw_contours, _ = cv2.findContours(
            fissure_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        min_area = max(8.0, 0.003 * h_roi * w_roi)
        contours = [
            c for c in raw_contours if cv2.contourArea(c) >= min_area or cv2.arcLength(c, False) >= 12
        ]
        if not contours and raw_contours:
            contours = [max(raw_contours, key=lambda c: cv2.arcLength(c, False))]

        if not contours:
            return (None,)*6

        contours = sorted(contours, key=lambda c: cv2.arcLength(c, False), reverse=True)
        primary = contours[0]

        if len(primary) >= 5:
            [vx, vy, x0, y0] = cv2.fitLine(primary, cv2.DIST_L2, 0, 0.01, 0.01)
            vx_f = float(vx[0]) if np.ndim(vx) > 0 else float(vx)
            vy_f = float(vy[0]) if np.ndim(vy) > 0 else float(vy)
            fissure_angle = math.degrees(math.atan2(vy_f, vx_f)) % 180.0
        else:
            return (None,)*6

        diff = abs(fissure_angle - bone_axis_deg) % 180.0
        rel_angle_deg = 180.0 - diff if diff > 90.0 else diff

        pts = cv2.convexHull(primary).reshape(-1, 2).astype(np.float32)
        if len(pts)>256: pts=pts[np.linspace(0,len(pts)-1,256,dtype=int)]
        if len(pts) >= 2:
            diffs = pts[:, None, :] - pts[None, :, :]
            max_chord = float(np.sqrt(np.max(np.sum(diffs * diffs, axis=-1))))
        else:
            max_chord = 1.0
        arc_len = float(cv2.arcLength(primary, False)) / 2.0
        curvature_ratio = max(1.0, arc_len / max(max_chord, 1.0))

        fissure_span_ratio = float(np.clip(max_chord / max(min(w_roi, h_roi), 1.0), 0.05, 1.5))

        c_area = max(1.0, float(cv2.contourArea(primary)))
        fissure_width_px = c_area / max(max_chord, 1.0)

        significant_fissures = sum(
            1 for c in contours if cv2.arcLength(c, False) >= 0.35 * cv2.arcLength(primary, False)
        )
        if significant_fissures >= 4 and fissure_span_ratio > 0.45:
            fragment_count = min(5, significant_fissures)
        elif fissure_span_ratio < 0.35 and fissure_width_px < 2.2:
            fragment_count = 1
        else:
            fragment_count = 2

        return (
            rel_angle_deg,
            curvature_ratio,
            fissure_span_ratio,
            fissure_width_px,
            significant_fissures,
            fragment_count,
        )

    def _score_types(
        self,
        rel_angle_deg: float,
        curvature_ratio: float,
        fissure_span_ratio: float,
        fissure_width_px: float,
        fissure_count: int,
        fragment_count: int,
        box_area_ratio: float,
    ) -> Dict[str, float]:
        scores = {t: 0.0 for t in self.FRACTURE_TYPES}
        scores["Normal"] = -8.0

        is_straight = curvature_ratio < 1.24
        is_helical = curvature_ratio >= 1.24

        if rel_angle_deg >= 68.0:
            scores["Transverse"] += 3.4 + (rel_angle_deg - 68.0) * 0.05
            if is_straight:
                scores["Transverse"] += 0.8

        if 25.0 <= rel_angle_deg < 68.0:
            scores["Oblique"] += 3.3
            if is_straight:
                scores["Oblique"] += 0.9
            else:
                scores["Spiral"] += 1.1

        if is_helical and 15.0 <= rel_angle_deg <= 68.0:
            scores["Spiral"] += 3.5 + min((curvature_ratio - 1.24) * 2.5, 1.5)

        if fragment_count >= 3 and fissure_count >= 4:
            scores["Comminuted"] += 3.8 + 0.4 * (fragment_count - 3)

        if fissure_width_px < 2.3 and fissure_count <= 2:
            scores["Hairline"] += 2.6
            if rel_angle_deg < 25.0:
                scores["Hairline"] += 1.2

        if 0.20 <= fissure_span_ratio <= 0.45 and fragment_count <= 2 and not is_straight:
            scores["Greenstick"] += 2.7

        if box_area_ratio < 0.025 and fissure_span_ratio < 0.40:
            scores["Avulsion"] += 3.2

        return scores

    @classmethod
    def unknown(cls, reason):
        return {"primary_type":None,"confidence":None,"description":None,"validation_status":cls.VALIDATION_STATUS,
                "probabilities":{},"angle_degrees":None,"bone_axis_degrees":None,"fragment_count":None,"is_complete":None,"reason":reason}
