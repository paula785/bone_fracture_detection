"""Validated research wire contracts and frozen bundle parameters."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
import math

FEATURE_MODELS = {'siglip_probability': 'siglip_classifier', 'yolo_max_confidence': 'yolo11_detector', 'seg_max_confidence': 'yolov8s_seg_fracatlas'}

class Calibration(BaseModel):
    features: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    threshold: float = Field(ge=0, le=1)

    @model_validator(mode='after')
    def valid_vectors(self):
        n = len(self.features)
        if not n or len(set(self.features)) != n or not set(self.features) <= FEATURE_MODELS.keys():
            raise ValueError('Unknown or duplicate calibration features')
        if any(len(v) != n for v in (self.mean, self.scale, self.coef)):
            raise ValueError('Calibration vector length mismatch')
        if not all(math.isfinite(x) for v in (self.mean, self.scale, self.coef, [self.intercept]) for x in v) or any(x <= 0 for x in self.scale):
            raise ValueError('Calibration parameters must be finite, with positive scales')
        return self

class ModelBundle(BaseModel):
    model_config = ConfigDict(extra='allow')
    bundle_id: str
    required_models: list[str]
    calibration: Calibration | None = None
    weight_hashes: dict[str, str]
    weights_directory: str = 'weights'

    @model_validator(mode='after')
    def validate_models(self):
        if not self.required_models or not set(self.required_models) <= set(FEATURE_MODELS.values()):
            raise ValueError('Unknown required models')
        if self.calibration and not {FEATURE_MODELS[f] for f in self.calibration.features} <= set(self.required_models):
            raise ValueError('Calibration requirements do not match required models')
        if not self.weight_hashes or any(len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in self.weight_hashes.values()):
            raise ValueError('Missing or invalid weight fingerprints')
        return self

class Assessment(BaseModel):
    model_config = ConfigDict(extra='allow')
    status: Literal['success']
    schema_version: str
    is_broken: bool
    fracture_probability: float = Field(ge=0, le=1)
    calibration_status: Literal['fitted', 'uncalibrated']
    model_bundle_id: str
    detections: list[dict]

