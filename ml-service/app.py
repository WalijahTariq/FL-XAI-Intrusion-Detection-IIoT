"""Python ML inference service for the FL-XAI attack detector.

Internal microservice: the PHP backend (backend-php/) calls it over the
Docker network; it is not published to the internet.

Endpoints
  GET  /                -> welcome message and list of endpoints
  GET  /api/health      -> {"status": "ok", ...} when the model is loaded (503 otherwise)
  GET  /api/model       -> models, classes, thresholds and test scores
  GET  /api/samples     -> real example records from the test set (id, label, name, values)
  POST /api/detect      -> classify traffic records

POST /api/detect body (JSON):
  {"record": {"tcp.flags": 24, "mqtt.protoname": "0", ...}, "model": "main"}
  or {"records": [{...}, {...}], "model": "zero_day_demo"}
Each answer: kind ("normal" / "attack" / "unknown"), label, predicted_class,
confidence, threshold, ranking.

The model file is detector.json, made by `python scripts/run_pipeline.py`.
Set DETECTOR_PATH to use another location (Docker Compose mounts it).

Run without Docker (from the repository root):
    python ml-service/app.py
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from detector_core import Detector

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DETECTOR = ROOT / "artifacts" / "detector.json"
DEFAULT_ORIGINS = "http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173,http://127.0.0.1:5173"
MAX_RECORDS = 5000


def create_app(detector_path: str | Path | None = None) -> Flask:
    app = Flask(__name__)
    origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]
    # Only the frontend's own address may call this API from a browser.
    CORS(app, origins=origins)

    path = Path(detector_path or os.environ.get("DETECTOR_PATH") or DEFAULT_DETECTOR)
    state: dict = {"detector": None, "error": None, "path": str(path)}
    try:
        state["detector"] = Detector.from_file(path)
    except FileNotFoundError:
        state["error"] = (f"Model file not found: {path}. "
                          "Run 'python scripts/run_pipeline.py' first.")
    except (ValueError, KeyError) as exc:  # bad JSON or wrong format
        state["error"] = f"Could not read model file {path}: {exc}"

    def error(message: str, status: int):
        return jsonify({"status": "error", "error": message}), status

    @app.get("/")
    def home():
        return jsonify({
            "message": "FL-XAI intrusion detection API",
            "endpoints": {
                "GET /api/health": "is the model loaded?",
                "GET /api/model": "models, classes, thresholds, test scores",
                "GET /api/samples": "example records from the test set",
                "POST /api/detect": 'classify records: {"record": {...}} or {"records": [...]}, optional "model"',
            },
        })

    @app.get("/api/health")
    def health():
        det = state["detector"]
        if det is None:
            return jsonify({"status": "error", "error": state["error"]}), 503
        return jsonify({
            "status": "ok",
            "models": list(det.models),
            "n_features": len(det.features),
        })

    @app.get("/api/model")
    def model_info():
        if state["detector"] is None:
            return error(state["error"], 503)
        return jsonify(state["detector"].info())

    @app.get("/api/samples")
    def samples():
        det = state["detector"]
        if det is None:
            return error(state["error"], 503)
        rows = [{"id": i, "label": s["label"], "name": s["name"], "values": s["values"]}
                for i, s in enumerate(det.export.get("samples", []))]
        return jsonify({"status": "ok", "count": len(rows), "samples": rows})

    @app.post("/api/detect")
    def detect():
        det: Detector | None = state["detector"]
        if det is None:
            return error(state["error"], 503)
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return error('Send JSON like {"record": {...}} or {"records": [...]}', 400)
        model_key = body.get("model", "main")
        if model_key not in det.models:
            return error(f"Unknown model '{model_key}'. Choose from: {', '.join(det.models)}", 400)
        if "records" in body:
            records = body["records"]
        elif "record" in body:
            records = [body["record"]]
        else:
            return error('Missing "record" or "records"', 400)
        if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
            return error('"records" must be a list of objects (column name -> value)', 400)
        if not records:
            return error("No records sent", 400)
        if len(records) > MAX_RECORDS:
            return error(f"At most {MAX_RECORDS} records per request", 413)

        start = time.perf_counter()
        results = [det.classify(r, model_key) for r in records]
        return jsonify({
            "status": "ok",
            "model": model_key,
            "count": len(results),
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
            "results": results,
        })

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
