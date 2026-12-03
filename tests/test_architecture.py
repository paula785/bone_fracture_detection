"""Opt-in real model checks, separated from the CPU contract suite."""
import os
import pytest
pytestmark=pytest.mark.skipif(os.getenv("BONESCAN_RUN_GPU_TESTS")!="1",reason="Set BONESCAN_RUN_GPU_TESTS=1 for real model integration")

def test_real_models_reload_and_prediction():
    from pathlib import Path
    from backend.pipeline.inference_engine import BoneFractureInferenceEngine
    engine=BoneFractureInferenceEngine(use_gpu=True)
    assert not engine.ready
    engine.ensure_loaded()
    assert engine.ready
    try:
        sample=next((Path(__file__).parents[1]/"samples").glob("*.jpg"))
        result=engine.predict(sample,filename=sample.name,return_visualizations=False)
        assert isinstance(result["is_broken"],bool)
        assert result["schema_version"]=="2.0"
        assert result["model_availability"]["siglip_classifier"]
        assert all(d["segmentation_source"] in ("none","yolov8s_seg_neural") for d in result["detections"])
    finally: engine.shutdown()
    assert not engine.ready
    engine.ensure_loaded()
    assert engine.ready
    engine.shutdown()
