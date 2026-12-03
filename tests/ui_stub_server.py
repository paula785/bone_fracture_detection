"""Local-only browser fixture server. Never use its synthetic responses for evaluation."""
import argparse
import base64
import json
import time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = {"scenario": "positive", "delay": 0, "requests": 0}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "frontend"), **kwargs)

    def send_json(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/health":
            return self.send_json({"ready": True, "device": "CPU browser test fixture", "models": {"yolo11_detector": True, "siglip_classifier": True}})
        if self.path == "/api/samples":
            return self.send_json([{"filename": p.name, "url": "/samples/" + p.name} for p in sorted((ROOT / "samples").glob("*.jpg"))])
        if self.path == "/__test/state":
            return self.send_json(STATE)
        if self.path.startswith("/samples/"):
            p = (ROOT / self.path.lstrip("/")).resolve()
            if p.parent != (ROOT / "samples").resolve() or not p.is_file():
                return self.send_error(404)
            data = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        return super().do_GET()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path == "/__test/state":
            STATE.update(json.loads(raw))
            return self.send_json(STATE)
        if not self.path.startswith("/api/analyze"):
            return self.send_error(404)
        STATE["requests"] += 1
        time.sleep(STATE["delay"])
        if STATE["scenario"] == "failure":
            return self.send_json({"detail": "Test fixture: required model failed."}, 503)
        positive = STATE["scenario"] != "negative"
        image = next((ROOT / "samples").glob("*.jpg")).read_bytes()
        det = {"box": [200, 400, 450, 650], "confidence": .65, "source": "yolo11_detector", "polygon": [[200, 400], [450, 400], [450, 650]], "segmentation_source": "yolov8s_seg_neural"}
        return self.send_json({"status": "success", "is_broken": positive, "overall_confidence": .82, "fracture_type": None,
            "detections": [det] if positive else [], "metrics": {}, "hardware": {"inference_time_ms": 210},
            "visualizations": {"original_base64": "data:image/jpeg;base64," + base64.b64encode(image).decode()},
            "report": {"markdown": "# Browser test fixture\nSynthetic AI response for UI verification only."}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
